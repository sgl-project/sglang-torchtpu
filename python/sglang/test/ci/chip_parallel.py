"""Run TPU test files several at a time, each pinned to one chip.

A tpu7x host has 4 chips, and a test that needs only one of them still holds
all four for its whole run today. Pinning lets four such files run at once on
the slice the job already owns, so this buys wall time without asking the
cluster for anything.

Only `chips=1` registrations are pinned; everything else keeps the whole node
to itself and runs through the usual sequential path. The two groups never
overlap, so a whole-node test never shares a host.

Pinning sets both `TPU_VISIBLE_DEVICES` (honoured by torch_tpu 0.3.0+, which
overwrites `TPU_VISIBLE_CHIPS`) and `TPU_VISIBLE_CHIPS` (honoured directly by
libtpu/JAX); without a pin every process opens every chip and they collide on
/dev/vfio and /tmp/libtpu_lockfile. Each worker also gets private TMPDIR and
compilation-cache roots, since the shared ones would race. A persistent tier-3
root is shared instead: torch_tpu renames each entry into place.

With `batch_short_files`, short files run several to a preloaded batch_runner
process, a fork per file, so the torch import is paid once per batch; a file
that fails there is rerun alone before it counts.
"""

import json
import logging
import os
import queue
import select
import shutil
import subprocess
import tempfile
import threading
import time
from typing import List, Optional, Tuple

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.skip_guard import command_for_test_file

logger = logging.getLogger(__name__)

# Two TPU backend initialisations that start at the same moment collide: one
# wins and the others block ~30s inside get_c_api_client before succeeding.
# Workers running equal-length files stay in lockstep and would collide at
# every file boundary, so launches are spaced by at least this much. Measured
# at 3s: 20/20 processes clean, against 8/20 stalling unspaced.
_LAUNCH_SPACING_SECONDS = 3.0

# PCI vendor/device IDs for multi-device-per-chip TPUs;
# v7x (0x0076) and v8i (0x0083) expose 2 TensorNodes per physical chip.
_GOOGLE_PCI_VENDOR_ID = "0x1ae0"
_TWO_DEVICE_PER_CHIP_PCI_IDS = frozenset({"0x0076", "0x0083"})
_PCI_DEVICES_DIR = "/sys/bus/pci/devices"


# Read from sysfs without importing torch_tpu so the parent never initializes libtpu.
def _devices_per_chip(pci_devices_dir: str = _PCI_DEVICES_DIR) -> int:
    try:
        entries = os.listdir(pci_devices_dir)
    except OSError:
        return 1
    for entry in entries:
        base = os.path.join(pci_devices_dir, entry)
        try:
            with open(os.path.join(base, "vendor")) as f:
                if f.read().strip() != _GOOGLE_PCI_VENDOR_ID:
                    continue
            with open(os.path.join(base, "device")) as f:
                if f.read().strip() in _TWO_DEVICE_PER_CHIP_PCI_IDS:
                    return 2
        except OSError:
            continue
    return 1


def _single_device_bounds(devices_per_chip: int) -> str:
    return "1,1,1,1" if devices_per_chip > 1 else "1,1,1"

# Per-worker cache dirs wiped between files; see _reset_worker_caches.
_RESET_DIRS = ("tier3", "inductor")

_BATCH_RUNNER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "batch_runner.py"
)
# Files registered at or under this share a batch; their wall time is mostly
# the per-process import and TPU init. Arbitrary cut.
_BATCH_MAX_EST_SECONDS = 60.0
# Arbitrary; bounds the work one bad preload can send back for reruns.
_BATCH_MAX_FILES = 8
# Lines of a batched failure's output kept next to its rerun.
_BATCH_TAIL_LINES = 40


def _plan_units(pinned: List, batch_short_files: bool) -> List[List]:
    """What each worker runs per process: one file, or a batch of short ones.

    Largest unit first, so a long one does not start last and run alone at the end.
    """
    by_est = sorted(pinned, key=lambda test: -test.est_time)
    cut = _BATCH_MAX_EST_SECONDS if batch_short_files else -1.0
    short = [t for t in by_est if t.est_time <= cut]
    units = [[t] for t in by_est if t.est_time > cut]
    units += [
        short[i : i + _BATCH_MAX_FILES] for i in range(0, len(short), _BATCH_MAX_FILES)
    ]
    return sorted(units, key=lambda unit: -sum(t.est_time for t in unit))


def default_root_dir() -> str:
    """Where the per-worker scratch lives.

    /dev/shm when it exists: torch_tpu's tier-3 cache otherwise defaults under
    $HOME, which on a CI pod is the ephemeral overlay, and filling that gets the
    pod evicted. jobset-tpu.yaml mounts /dev/shm for exactly this reason.
    SGLANG_CHIP_WORKER_ROOT overrides, for a host where neither is right.
    """
    override = os.environ.get("SGLANG_CHIP_WORKER_ROOT")
    if override:
        return override
    shm = "/dev/shm"
    if os.path.isdir(shm) and os.access(shm, os.W_OK):
        return os.path.join(shm, "sglang-chip-workers")
    return os.path.join(tempfile.gettempdir(), "sglang-chip-workers")


def _persistent_tier3_root() -> Optional[str]:
    """The run's tier-3 root when it is the launchers' persistent one, which
    ci_utils._clear_compilation_caches() leaves in place."""
    root = os.environ.get("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT")
    return root if root and root == os.environ.get("TORCH_TPU_TIER3_ROOT") else None


def _worker_env(
    chip: int,
    workdir: str,
    *,
    devices_per_chip: Optional[int] = None,
) -> dict:
    if devices_per_chip is None:
        devices_per_chip = _devices_per_chip()
    device_id = str(chip * devices_per_chip)
    bounds = _single_device_bounds(devices_per_chip)
    env = dict(os.environ)
    env["TPU_HOST_BOUNDS"] = bounds
    env["TPU_CHIPS_PER_HOST_BOUNDS"] = bounds
    env["TPU_PROCESS_BOUNDS"] = bounds
    env["TPU_CHIPS_PER_PROCESS_BOUNDS"] = bounds
    env["TPU_PROCESS_ADDRESSES"] = "local"
    env["ALLOW_MULTIPLE_LIBTPU_LOAD"] = "1"
    env["TPU_VISIBLE_CHIPS"] = device_id
    env["TPU_VISIBLE_DEVICES"] = device_id
    env["TMPDIR"] = workdir
    env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] = (
        _persistent_tier3_root() or os.path.join(workdir, "tier3")
    )
    env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(workdir, "inductor")
    return env


def _reset_worker_caches(workdir: str) -> None:
    """The per-file cache wipe, scoped to one worker.

    ci_utils._clear_compilation_caches() removes shared paths, which several
    workers would race on; each worker owns these instead.
    """
    for name in _RESET_DIRS:
        shutil.rmtree(os.path.join(workdir, name), ignore_errors=True)


def _run_one(
    filename: str,
    chip: int,
    workdir: str,
    timeout: float,
    fail_on_all_skipped: bool = False,
    *,
    devices_per_chip: Optional[int] = None,
) -> Tuple[int, float, str]:
    """One file on one chip. Returns (returncode, elapsed, captured output).

    Output is captured rather than streamed: four workers interleaved on one
    stream is unreadable, so the caller replays a file's output only if it
    failed.
    """
    log_path = os.path.join(workdir, os.path.basename(filename) + ".log")
    tic = time.perf_counter()
    with open(log_path, "w") as log:
        process = subprocess.Popen(
            command_for_test_file(filename, fail_on_all_skipped),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=_worker_env(chip, workdir, devices_per_chip=devices_per_chip),
        )
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_process_tree(process.pid)
            returncode = 124
            log.write(f"\n[chip {chip}] killed after {timeout:.0f}s\n")
    _reset_worker_caches(workdir)
    with open(log_path, errors="ignore") as log:
        return returncode, time.perf_counter() - tic, log.read()


class _BatchRunner:
    """A batch_runner.py process on one chip, serving files one at a time."""

    def __init__(
        self,
        chip: int,
        workdir: str,
        log,
        guard: bool,
        *,
        devices_per_chip: Optional[int] = None,
    ) -> None:
        read_fd, write_fd = os.pipe()
        command = ["python3", _BATCH_RUNNER_PATH, "--result-fd", str(write_fd)]
        if guard:
            command.append("--guard")
        for name in _RESET_DIRS:
            command += ["--reset-dir", os.path.join(workdir, name)]
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=_worker_env(chip, workdir, devices_per_chip=devices_per_chip),
            text=True,
            pass_fds=(write_fd,),
        )
        os.close(write_fd)
        self._results = os.fdopen(read_fd)
        self.served = 0

    def run(self, filename: str, timeout: float) -> Optional[Tuple[int, float]]:
        """(returncode, elapsed) of one file, or None if the runner is gone.

        A timeout kills the runner with the file, as _run_one does.
        """
        tic = time.perf_counter()
        try:
            self._process.stdin.write(json.dumps({"filename": filename}) + "\n")
            self._process.stdin.flush()
        except OSError:
            return None
        ready, _, _ = select.select([self._results], [], [], timeout)
        if not ready:
            kill_process_tree(self._process.pid)
            return 124, time.perf_counter() - tic
        line = self._results.readline()
        if not line:
            return None
        self.served += 1
        result = json.loads(line)
        return int(result["returncode"]), float(result["elapsed"])

    def close(self) -> None:
        try:
            if self._process.poll() is None:
                self._process.stdin.write(json.dumps({"command": "stop"}) + "\n")
            self._process.stdin.close()
            self._process.wait(timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            kill_process_tree(self._process.pid)
        self._process.wait()
        self._results.close()


def _batch_tail(log_path: str, filename: str) -> str:
    """The end of one file's section of a batch log."""
    with open(log_path, errors="ignore") as log:
        section = log.read().split(f"[batch] >>> {filename}")[-1]
    section = section.split("[batch] >>> ")[0]
    return "\n".join(section.splitlines()[-_BATCH_TAIL_LINES:])


def _flush_metrics(filename: str, passed: bool, elapsed: float) -> None:
    """Append this file's verdict to SGLANG_TEST_METRICS_FILE.

    Same per-file flush run_unittest_files does, for the same reason: a
    SIGKILL mid-suite still leaves the finished files recorded. Appends are
    whole lines, so concurrent workers do not interleave.
    """
    metrics_path = os.environ.get("SGLANG_TEST_METRICS_FILE")
    if not metrics_path:
        return
    try:
        with open(metrics_path, "a") as handle:
            handle.write(
                json.dumps(
                    {
                        "kind": "file",
                        "test_file": os.path.basename(filename),
                        "status": "pass" if passed else "fail",
                        "duration": round(elapsed, 2),
                    }
                )
                + "\n"
            )
    except OSError:
        pass


def run_files_chip_parallel(
    files: List,
    *,
    workers: int,
    root_dir: Optional[str] = None,
    timeout_per_file: Optional[float] = None,
    derive_timeout,
    continue_on_error: bool = False,
    fail_on_all_skipped: bool = False,
    batch_short_files: bool = False,
) -> Tuple[bool, List[str], List[Tuple[str, str]], dict]:
    """Run every `chips=1` file across `workers` chip-pinned processes.

    Returns (ok, passed, failed, elapsed_by_file). Files that are not
    `chips=1` are not run here -- the caller runs those sequentially.
    `fail_on_all_skipped` runs each file through skip_guard, as
    run_unittest_files does. A batched file's elapsed excludes the preload.
    """
    pinned = [f for f in files if getattr(f, "chips", 0) == 1]
    if not pinned:
        return True, [], [], {}
    root_dir = root_dir or default_root_dir()
    devices_per_chip = _devices_per_chip()

    launch_lock = threading.Lock()
    last_launch = [0.0]

    def space_launches() -> None:
        """Block until this process may start its TPU backend init."""
        with launch_lock:
            wait = _LAUNCH_SPACING_SECONDS - (time.monotonic() - last_launch[0])
            if wait > 0:
                time.sleep(wait)
            last_launch[0] = time.monotonic()

    def file_timeout(test) -> float:
        if timeout_per_file is not None:
            return timeout_per_file
        return derive_timeout(test.est_time)

    work: queue.Queue = queue.Queue()
    for unit in _plan_units(pinned, batch_short_files):
        work.put(unit)

    passed: List[str] = []
    failed: List[Tuple[str, str]] = []
    elapsed_by_file: dict = {}
    results_lock = threading.Lock()
    stop = threading.Event()

    def record(chip: int, test, returncode: int, elapsed: float, output: str) -> None:
        _flush_metrics(test.filename, returncode == 0, elapsed)
        with results_lock:
            elapsed_by_file[test.filename] = elapsed
            if returncode == 0:
                passed.append(test.filename)
                logger.info(f"✓ chip {chip}: {test.filename} ({elapsed:.0f}s)")
                return
            failed.append((test.filename, f"exit code {returncode}"))
            # Only a failure gets its output replayed, which is what
            # keeps four concurrent workers readable.
            logger.info(
                f"\n✗ chip {chip}: {test.filename} "
                f"exit {returncode} after {elapsed:.0f}s\n"
                f"{'-' * 70}\n{output}{'-' * 70}\n"
            )
            if not continue_on_error:
                stop.set()

    def run_single(chip: int, workdir: str, test) -> None:
        space_launches()
        returncode, elapsed, output = _run_one(
            test.filename,
            chip,
            workdir,
            file_timeout(test),
            fail_on_all_skipped,
            devices_per_chip=devices_per_chip,
        )
        record(chip, test, returncode, elapsed, output)

    def run_batch(chip: int, workdir: str, tests: List) -> None:
        """Passes count at once; every failure is rerun alone and that run counts."""
        stem = os.path.basename(tests[0].filename)
        log_path = os.path.join(workdir, f"batch-{stem}.log")
        rerun: List = []
        with open(log_path, "w") as log:
            runner = None
            for index, test in enumerate(tests):
                if stop.is_set():
                    break
                if runner is None:
                    runner = _BatchRunner(
                        chip,
                        workdir,
                        log,
                        fail_on_all_skipped,
                        devices_per_chip=devices_per_chip,
                    )
                space_launches()
                result = runner.run(test.filename, file_timeout(test))
                if result is None and runner.served == 0:
                    # The preload failed or leaked; nothing here can be batched.
                    rerun.extend(tests[index:])
                    break
                if result is not None and result[0] == 0:
                    record(chip, test, 0, result[1], "")
                    continue
                rerun.append(test)
                if result is None or result[0] == 124:
                    runner.close()
                    runner = None
            if runner is not None:
                runner.close()
        for test in rerun:
            if stop.is_set():
                break
            logger.info(
                f"~ chip {chip}: {test.filename} failed in a batch; rerunning alone"
                f"\n{'-' * 70}\n{_batch_tail(log_path, test.filename)}\n{'-' * 70}"
            )
            run_single(chip, workdir, test)

    def worker(chip: int) -> None:
        workdir = os.path.join(root_dir, f"chip{chip}")
        shutil.rmtree(workdir, ignore_errors=True)
        os.makedirs(workdir, exist_ok=True)
        while not stop.is_set():
            try:
                unit = work.get_nowait()
            except queue.Empty:
                return
            if len(unit) == 1:
                run_single(chip, workdir, unit[0])
            else:
                run_batch(chip, workdir, unit)

    threads = [
        threading.Thread(target=worker, args=(chip,), daemon=True)
        for chip in range(workers)
    ]
    tic = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    logger.info(
        f"\n[chip-parallel] {len(passed)}/{len(pinned)} passed on {workers} chips "
        f"in {time.perf_counter() - tic:.0f}s\n"
    )
    return not failed, passed, failed, elapsed_by_file
