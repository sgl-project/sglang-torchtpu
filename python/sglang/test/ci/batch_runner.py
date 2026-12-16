"""Serve test files from one preloaded interpreter, a fork per file.

The parent imports the expensive common stack once, then reads one JSON
command per line on stdin (``{"filename": ...}`` or ``{"command": "stop"}``),
forks a child per file and writes ``{"filename", "returncode", "elapsed"}`` to
``--result-fd``. The child runs the file as ``__main__`` with ``-f`` the way
``python3 <file> -f`` would (through ``skip_guard.run_test_file`` with
``--guard``) and exits, so nothing a file does to the process (env vars, jax
config, a chosen JAX backend) reaches the next one. Each ``--reset-dir`` is
removed after every file, the cache wipe chip_parallel does between files.

The preload must neither import jax, which reads JAX_PLATFORMS when imported
and test files set it at import, nor open a TPU device, since the runtime does
not survive a fork. If it does either, the runner exits before serving a file
and the caller runs the files alone.

Standard library only: the runner launches this module by path.
"""

import argparse
import importlib
import json
import os
import runpy
import shutil
import signal
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skip_guard import _exit_code, run_test_file  # noqa: E402

_FILE_ARGS = ("-f",)
_PRELOAD = ("numpy", "torch", "sglang.srt.environ", "sglang.test.ci.ci_register")
_DEVICE_PATHS = ("/dev/vfio", "/dev/accel")
# Exit code when the preload left state a forked file must not inherit.
_PRELOAD_LEAK_EXIT_CODE = 3


def _preload() -> str:
    timings = []
    for name in _PRELOAD:
        tic = time.perf_counter()
        importlib.import_module(name)
        timings.append(f"{name}={time.perf_counter() - tic:.1f}s")
    return " ".join(timings)


def _preload_leaks() -> list:
    leaks = ["jax imported"] if "jax" in sys.modules else []
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if target.startswith(_DEVICE_PATHS):
            leaks.append(f"{target} open")
    return leaks


def _run_plain(path: str) -> int:
    path = os.path.abspath(path)
    sys.argv = [path, *_FILE_ARGS]
    sys.path[0] = os.path.dirname(path)
    try:
        runpy.run_path(path, run_name="__main__")
        return 0
    except SystemExit as exc:
        return _exit_code(exc.code)


def _wait_status_to_returncode(status: int) -> int:
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return 128 + os.WTERMSIG(status)
    return 1


def _run_in_fork(path: str, guard: bool) -> int:
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        # stdin carries the runner's commands; a file must not read them.
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        try:
            code = run_test_file(path, _FILE_ARGS) if guard else _run_plain(path)
        except BaseException:
            traceback.print_exc()
            code = 1
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(max(0, min(code, 255)))
    _, status = os.waitpid(pid, 0)
    return _wait_status_to_returncode(status)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-fd", type=int, required=True)
    parser.add_argument("--guard", action="store_true")
    parser.add_argument("--reset-dir", action="append", default=[])
    args = parser.parse_args()
    os.set_inheritable(args.result_fd, False)

    print(f"[batch] preloaded {_preload()}", flush=True)
    leaks = _preload_leaks()
    if leaks:
        print(f"[batch] preload leaked {leaks}; not serving", flush=True)
        return _PRELOAD_LEAK_EXIT_CODE

    with os.fdopen(args.result_fd, "w", buffering=1) as results:
        for line in sys.stdin:
            command = json.loads(line)
            if command.get("command") == "stop":
                break
            path = command["filename"]
            print(f"\n[batch] >>> {path}", flush=True)
            tic = time.perf_counter()
            code = _run_in_fork(path, args.guard)
            elapsed = time.perf_counter() - tic
            for directory in args.reset_dir:
                shutil.rmtree(directory, ignore_errors=True)
            print(f"[batch] <<< {path} exit {code} after {elapsed:.0f}s", flush=True)
            results.write(
                json.dumps({"filename": path, "returncode": code, "elapsed": elapsed})
                + "\n"
            )
    return 0


if __name__ == "__main__":
    # The preloader ignores Ctrl-C; the active child keeps the default handler.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise SystemExit(main())
