# SPDX-License-Identifier: Apache-2.0
"""Give each scheduler's main thread (and result-copy thread) a physical core (opt-in).

Why: TP ranks step in lockstep, so the slowest rank's host paces every chip. The
     scheduler's other threads float over the rank's CPUs; one landing on the main
     thread's core or its SMT sibling slows that rank's launches for the whole run,
     and background Raiden/ZMQ/PJRT workers preempting the ``result-copy`` thread
     stall TPU D2H completion waits.
How: BEFORE Scheduler.run_event_loop (init and warmup done, threads started); pin
     the main thread to one CPU of the rank's set, reserve a second physical core
     for ``result-copy`` when at least 3 physical cores are available (falling back
     to the shared non-main set on 2-core ranks), and move the process's other
     threads off both cores. SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING gates it;
     it needs the per-rank CPU set of SGLANG_SET_CPU_AFFINITY.
Upstream PR or issue: none.
Remove when: core pins the scheduler main and result-copy threads itself.
"""

from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger(__name__)

# The CPUs the pinned main thread leaves to the scheduler's other threads; None
# until pinning runs. When at least 3 physical cores are available, a dedicated
# physical core is reserved for the latency-critical ``result-copy`` thread so
# background Raiden/ZMQ/PJRT workers cannot preempt TPU D2H completion waits.
_other_cpus: set[int] | None = None
_result_copy_cpus: set[int] | None = None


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


def bind_rank_cpu_set(original_fn, gpu_id: int):
    """Why: TPU ranks bind one chip at index 0; all pass gpu_id 0 and share one CPU set.
    How: AROUND set_gpu_proc_affinity; pass tp_rank modulo the TP ranks per host.
    Upstream PR or issue: none.
    Remove when: core keys SGLANG_SET_CPU_AFFINITY's set on the host-local rank.
    """
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    tp_size_per_node = parallel.tp_size // max(parallel.nnodes // parallel.pp_size, 1)
    return original_fn(parallel.tp_rank % tp_size_per_node)


def keep_off_main_core() -> None:
    """Move the calling thread to the other threads' CPUs. A thread started after
    pinning inherits its creator's mask, which is the main thread's core."""
    if _other_cpus is not None:
        try:
            os.sched_setaffinity(0, _other_cpus)
        except OSError:
            pass


def pin_result_copy_thread() -> None:
    """Pin the ``result-copy`` worker thread to its dedicated physical core
    (falling back to ``_other_cpus`` when fewer than 3 physical cores exist)."""
    target = _result_copy_cpus if _result_copy_cpus is not None else _other_cpus
    if target is not None:
        try:
            os.sched_setaffinity(0, target)
        except OSError:
            pass


def _is_result_copy_thread(tid: str) -> bool:
    try:
        with open(f"/proc/self/task/{tid}/comm") as f:
            return f.read().strip().startswith("result-copy")
    except OSError:
        return False


def pin_scheduler_main_thread(scheduler, *args, **kwargs) -> None:
    global _other_cpus, _result_copy_cpus
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING.get() or not hasattr(
        os, "sched_getaffinity"
    ):
        return None
    allowed = os.sched_getaffinity(0)
    if len(allowed) >= (os.cpu_count() or 0):
        return None
    main_cpu = min(allowed)
    after_main = allowed - _core_of(main_cpu)
    if not after_main:
        return None
    copy_cpu = min(after_main)
    other = after_main - _core_of(copy_cpu)
    if other:
        copy_cpus, rest = {copy_cpu}, other
    else:
        copy_cpus, rest = after_main, after_main
    main_tid = threading.get_native_id()
    for tid in os.listdir("/proc/self/task"):
        if int(tid) != main_tid:
            target = copy_cpus if _is_result_copy_thread(tid) else rest
            try:
                os.sched_setaffinity(int(tid), target)
            except OSError:
                pass
    _result_copy_cpus = copy_cpus
    _other_cpus = rest
    os.sched_setaffinity(0, {main_cpu})
    logger.info(
        "Scheduler main thread pinned to CPU %d; result-copy on %s; other threads on %d CPUs",
        main_cpu,
        sorted(copy_cpus),
        len(rest),
    )
    return None
