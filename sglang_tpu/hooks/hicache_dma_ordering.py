# SPDX-License-Identifier: Apache-2.0
"""Order TPU HiCache H2D reloads ahead of deferred write-through D2H backups
and attach the tree cache to the DMA controller for deterministic pre-eviction.

Why: In the scheduler loop (both PP and non-PP), ``_pp_kv_fence_poll`` and
     ``_process_hicache_events`` run immediately before
     ``get_new_batch_prefill``. Under ``tpu-sync``, write-through D2H backups
     enqueued during those steps enter the single DMA worker FIFO ahead of
     latency-critical H2D ``load_back`` transfers queued milliseconds later by
     ``get_new_batch_prefill``, head-of-line blocking the batch's forward. In
     addition, ``TpuDMAHybridCacheController.load`` needs a weak reference to
     ``UnifiedRadixCache`` so it can deterministically pre-evict unheld LRU
     pages whenever ``KVFreeFence`` potentially holds pages that would
     otherwise trigger a blocking device sync.
How: AFTER ``UnifiedRadixCache.init_hicache`` binds the tree cache weakref onto
     ``TpuDMAHybridCacheController``.
     BEFORE ``Scheduler._pp_kv_fence_poll`` sets the PP logical flight window
     on ``pp_kv_free_fence`` and enables callback deferral.
     BEFORE ``Scheduler._process_hicache_events`` enables D2H deferral on any
     attached ``KVFreeFence`` or unfenced ``TpuDMAHybridCacheController``.
     AROUND ``Scheduler.get_new_batch_prefill`` flushes deferred D2H writes in
     a ``finally`` block after prefill admission so H2D enters the DMA FIFO
     first and D2H overlaps the subsequent forward.
     AFTER ``Scheduler._pp_begin_iteration`` and
     ``Scheduler.get_next_batch_to_run`` act as idempotent safety-net flushes
     when prefill admission is skipped (paused or decode-only iterations).
Upstream PR or issue: none yet (TPU-specific DMA FIFO ordering and
     ``KVFreeFence`` pre-eviction).
Remove when: core provides a pre-prefill/post-prefill HiCache transfer ordering
     seam and an unheld-capacity pre-eviction callback on the cache controller.
"""

from __future__ import annotations

from sglang_tpu.kv_free_fence import KVFreeFence
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController


def _controller(scheduler) -> TpuDMAHybridCacheController | None:
    tree_cache = getattr(scheduler, "tree_cache", None)
    controller = getattr(tree_cache, "cache_controller", None)
    if isinstance(controller, TpuDMAHybridCacheController):
        return controller
    return None


def _fences(scheduler) -> tuple[KVFreeFence, ...]:
    found: list[KVFreeFence] = []
    for attr in ("kv_free_fence", "pp_kv_free_fence"):
        fence = getattr(scheduler, attr, None)
        if isinstance(fence, KVFreeFence) and fence not in found:
            found.append(fence)
    return tuple(found)


def attach_tree_cache_to_controller(result, cache, *args, **kwargs):
    del result, args, kwargs
    controller = getattr(cache, "cache_controller", None)
    if isinstance(controller, TpuDMAHybridCacheController):
        controller.attach_tree_cache(cache)


def defer_d2h_before_pp_fence_poll(scheduler, *args, **kwargs):
    del args, kwargs
    fence = getattr(scheduler, "pp_kv_free_fence", None)
    if not isinstance(fence, KVFreeFence):
        return
    if not getattr(fence, "_pp_logical_window_configured", False):
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        # Cover concurrent in-flight PP microbatches deterministically across
        # every stage without consulting hardware ``copy_done.query()`` state.
        window = max(2, parallel.pp_async_batch_depth + 2)
        fence.set_logical_flight_window(window)
        # Stage 0 executes each forward ``pp_size - 1`` wave steps ahead of the
        # last stage; hold stage 0's write-through ready reports by that lead
        # while newer forwards remain in flight so downstream stages do not
        # block inside ``writing_check`` before executing the backed-up forward.
        if getattr(parallel, "pp_size", 1) > 1 and getattr(parallel, "pp_rank", 0) == 0:
            fence.set_pp_write_ack_lead(parallel.pp_size - 1)
        fence._pp_logical_window_configured = True
    fence.set_defer_after_callbacks(True)


def defer_d2h_before_hicache_events(scheduler, *args, **kwargs):
    del args, kwargs
    for fence in _fences(scheduler):
        fence.set_defer_after_callbacks(True)
    controller = _controller(scheduler)
    if controller is not None and controller.kv_free_fence is None:
        controller.set_defer_writes(True)


def flush_deferred_d2h(scheduler) -> None:
    """Release deferral and enqueue ready write-through D2H backups behind H2D."""
    for fence in _fences(scheduler):
        fence.set_defer_after_callbacks(False)
    controller = _controller(scheduler)
    if controller is not None:
        controller.set_defer_writes(False)


def flush_d2h_after_prefill_build(original, scheduler, *args, **kwargs):
    try:
        return original(scheduler, *args, **kwargs)
    finally:
        flush_deferred_d2h(scheduler)


def flush_d2h_safety_net(result, scheduler, *args, **kwargs):
    del result, args, kwargs
    flush_deferred_d2h(scheduler)


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.init_hicache",
            attach_tree_cache_to_controller,
            HookType.AFTER,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._pp_kv_fence_poll",
            defer_d2h_before_pp_fence_poll,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._process_hicache_events",
            defer_d2h_before_hicache_events,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.get_new_batch_prefill",
            flush_d2h_after_prefill_build,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._pp_begin_iteration",
            flush_d2h_safety_net,
            HookType.AFTER,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.get_next_batch_to_run",
            flush_d2h_safety_net,
            HookType.AFTER,
        ),
    ]
