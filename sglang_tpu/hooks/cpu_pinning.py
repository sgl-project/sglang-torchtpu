# SPDX-License-Identifier: Apache-2.0
"""Give each scheduler's main thread a physical core of its own (opt-in).

Why: TP ranks step in lockstep, so the slowest rank's host paces every chip. The
     scheduler's other threads float over the rank's CPUs; one landing on the main
     thread's core or its SMT sibling slows that rank's launches for the whole run.
How: BEFORE Scheduler.run_event_loop (init and warmup done, threads started); pin
     the main thread to one CPU of the rank's set and move the process's other
     threads off that physical core. SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING gates it;
     it needs the per-rank CPU set of SGLANG_SET_CPU_AFFINITY.
Upstream PR or issue: none.
Remove when: core pins the scheduler main thread itself.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading

logger = logging.getLogger(__name__)

# The CPUs the pinned main thread leaves to the scheduler's other threads; None
# until pinning runs.
_other_cpus: set[int] | None = None


def _core_of(cpu: int) -> set[int]:
    path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    try:
        text = open(path).read().strip()
    except OSError:
        return {cpu}
    cpus: set[int] = set()
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def _numa_node_of_cpu(cpu: int) -> int | None:
    """Return the Linux NUMA node id owning ``cpu``, or None if unavailable."""
    cpu_dir = f"/sys/devices/system/cpu/cpu{cpu}"
    try:
        for entry in os.listdir(cpu_dir):
            if entry.startswith("node") and entry[4:].isdigit():
                return int(entry[4:])
    except OSError:
        return None
    return None


def _active_vfio_irq_cpus() -> set[int]:
    """CPUs targeted by active vfio-msix interrupt vectors (Linux /proc)."""
    out: set[int] = set()
    try:
        lines = open("/proc/interrupts").read().splitlines()
    except OSError:
        return out
    if not lines:
        return out
    n_cpus = len(lines[0].split())
    for line in lines[1:]:
        if "vfio-msix" not in line:
            continue
        parts = line.split()
        if not parts:
            continue
        cnt = 0
        for tok in parts[1 : 1 + n_cpus]:
            if not tok.isdigit():
                break
            cnt += int(tok)
        if cnt <= 0:
            continue
        irq = parts[0].rstrip(":")
        try:
            eff = open(f"/proc/irq/{irq}/effective_affinity_list").read().strip()
        except OSError:
            continue
        cpus: set[int] = set()
        for seg in eff.split(","):
            if seg:
                lo, _, hi = seg.partition("-")
                cpus.update(range(int(lo), int(hi or lo) + 1))
        if len(cpus) == 1:
            out.update(cpus)
    return out


def _apply_rank_threads_and_numa(allowed: set[int], local_rank: int) -> None:
    """Under SGLANG_TPU_DSV41_HOST3_FAST=1:
    1) Propagate the rank's disjoint CPU set to every existing thread in
       ``/proc/self/task`` (set_gpu_proc_affinity runs after torch_tpu init
       and psutil only sets the calling thread, leaving ~10-17 early threads
       on all 224 CPUs across sockets).
    2) Set local NUMA preferred memory policy (``libnuma.numa_set_preferred``)
       matching this rank's assigned CPU set BEFORE Scheduler/SpecWorker init,
       so Socket 1 ranks (TP4..TP7) allocate Python/NumPy/tcmalloc/TreeCore
       working sets on local NUMA node 1 DRAM instead of remote Socket 0.

    Preserves the main thread's full disjoint rank CPU mask (so external
    main-isolate pinners continue to observe valid per-rank core blocks).
    """
    moved = 0
    if hasattr(os, "sched_setaffinity"):
        main_tid = threading.get_native_id()
        try:
            tids = os.listdir("/proc/self/task")
        except OSError:
            tids = ()
        for tid_str in tids:
            if not tid_str.isdigit():
                continue
            tid = int(tid_str)
            if tid == main_tid:
                continue
            try:
                os.sched_setaffinity(tid, allowed)
                moved += 1
            except OSError:
                pass

    node = _numa_node_of_cpu(min(allowed)) if allowed else None
    numa_applied = False
    if node is not None:
        try:
            from sglang.srt.utils.numa_utils import _can_set_mempolicy, get_libnuma

            libnuma = get_libnuma()
            if (
                libnuma is not None
                and libnuma.numa_available() >= 0
                and _can_set_mempolicy()
            ):
                libnuma.numa_set_preferred(ctypes.c_int(node))
                numa_applied = True
        except Exception:
            numa_applied = False

    logger.info(
        "[dsv41] site=host3_rank_affinity rank=%d threads_aligned=%d "
        "numa_node=%s numa_preferred=%s",
        local_rank,
        moved,
        node,
        numa_applied,
    )


def bind_rank_cpu_set(original_fn, gpu_id: int):
    """Why: TPU ranks bind one chip at index 0; all pass gpu_id 0 and share one CPU set.
    How: AROUND set_gpu_proc_affinity; pass tp_rank modulo the TP ranks per host.
    Upstream PR or issue: none.
    Remove when: core keys SGLANG_SET_CPU_AFFINITY's set on the host-local rank.
    """
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.envs import host3_fast_enabled

    parallel = get_parallel()
    tp_size_per_node = parallel.tp_size // max(parallel.nnodes // parallel.pp_size, 1)
    local_rank = parallel.tp_rank % tp_size_per_node
    result = original_fn(local_rank)
    if host3_fast_enabled() and hasattr(os, "sched_getaffinity"):
        try:
            allowed = set(os.sched_getaffinity(0))
        except OSError:
            allowed = set()
        if allowed and len(allowed) < (os.cpu_count() or 0):
            _apply_rank_threads_and_numa(allowed, local_rank)
    return result


def keep_off_main_core() -> None:
    """Move the calling thread to the other threads' CPUs. A thread started after
    pinning inherits its creator's mask, which is the main thread's core."""
    if _other_cpus is not None:
        try:
            os.sched_setaffinity(0, _other_cpus)
        except OSError:
            pass


def pin_scheduler_main_thread(scheduler, *args, **kwargs) -> None:
    global _other_cpus
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.envs import host3_fast_enabled

    if not tpu_envs.SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING.get() or not hasattr(
        os, "sched_getaffinity"
    ):
        return None
    allowed = os.sched_getaffinity(0)
    if len(allowed) >= (os.cpu_count() or 0):
        return None
    if host3_fast_enabled():
        irq_cpus = _active_vfio_irq_cpus()
        phys = sorted(c for c in allowed if c == min(_core_of(c)))
        irq_free = [c for c in phys if not (_core_of(c) & irq_cpus)]
        main_cpu = irq_free[0] if irq_free else min(allowed)
    else:
        main_cpu = min(allowed)
    rest = allowed - _core_of(main_cpu)
    if not rest:
        return None
    main_tid = threading.get_native_id()
    for tid in os.listdir("/proc/self/task"):
        if int(tid) != main_tid:
            try:
                os.sched_setaffinity(int(tid), rest)
            except OSError:
                pass
    _other_cpus = rest
    os.sched_setaffinity(0, {main_cpu})
    logger.info(
        "Scheduler main thread pinned to CPU %d; other threads on %d CPUs",
        main_cpu,
        len(rest),
    )
    return None
