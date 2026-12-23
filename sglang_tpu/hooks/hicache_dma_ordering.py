# SPDX-License-Identifier: Apache-2.0
"""Order TPU HiCache H2D reloads ahead of deferred write-through D2H backups,
preserve radix ``write_horizon`` across read-only / post-completion unlocks,
and attach the tree cache to the DMA controller for deterministic pre-eviction.

Why: 1) In the scheduler loop (both PP and non-PP), ``_pp_kv_fence_poll`` and
     ``_process_hicache_events`` run immediately before
     ``get_new_batch_prefill``. Under ``tpu-sync``, write-through D2H backups
     enqueued during those steps enter the single DMA worker FIFO ahead of
     latency-critical H2D ``load_back`` transfers queued milliseconds later by
     ``get_new_batch_prefill``, head-of-line blocking the batch's forward.
     2) ``UnifiedTreeCore.dec_lock_ref`` stamps ``node.write_horizon = now`` on
     the entire root path for every unlock, including read-only D2H write-through
     acks, completed H2D load-back unlocks, and PD prefill transfer releases
     whose final forward already synchronized seconds earlier. Those false
     stamps defeat ``KVFreeFence``'s write-horizon fast path and hold old
     evicted pages behind in-flight forwards, triggering blocking
     ``wait_for_seq()`` stalls.
     3) ``TpuDMAHybridCacheController.load`` needs a weak reference to
     ``UnifiedRadixCache`` and a PP-accurate logical flight window on
     ``KVFreeFence`` so it can deterministically pre-evict unheld LRU pages.
How: AFTER ``UnifiedRadixCache.init_hicache`` binds the tree cache weakref onto
     ``TpuDMAHybridCacheController``.
     BEFORE ``Scheduler._pp_kv_fence_poll`` sets the PP logical flight window
     (``pp_size + pp_async_batch_depth`` under PP > 1) on ``pp_kv_free_fence``
     and enables callback deferral.
     BEFORE ``Scheduler._process_hicache_events`` enables D2H deferral on any
     attached ``KVFreeFence`` or unfenced ``TpuDMAHybridCacheController``.
     AROUND ``Scheduler.get_new_batch_prefill`` flushes deferred D2H writes in
     a ``finally`` block after prefill admission so H2D enters the DMA FIFO
     first and D2H overlaps the subsequent forward.
     AFTER ``Scheduler._pp_begin_iteration`` and
     ``Scheduler.get_next_batch_to_run`` act as idempotent safety-net flushes
     when prefill admission is skipped (paused or decode-only iterations).
     AROUND ``UnifiedRadixCache._finish_write_through_ack``,
     ``UnifiedRadixCache._load_back_transfers``, and
     ``UnifiedRadixCache.loading_check`` save and restore root-path
     ``node.write_horizon`` across unlocks that perform no TPU forward write.
     AFTER ``Scheduler.checkpoint_disagg_prefill`` stamps each prefill-finished
     request's post-forward ``_tpu_prefill_done_horizon`` and AROUND
     ``Scheduler.process_disagg_prefill_transfer_queue`` bounds released
     root-path ``write_horizon`` values by each node's prior horizon and the
     request's prefill-completion horizon (preserving any newer live-child
     horizon across node splits).
Upstream PR or issue: none yet (TPU-specific DMA FIFO ordering, read-only
     ``write_horizon`` hygiene, and ``KVFreeFence`` pre-eviction).
Remove when: core provides a pre-prefill/post-prefill HiCache transfer ordering
     seam, read-only unlock options that skip ``_stamp_write_horizon``, and an
     unheld-capacity pre-eviction callback on the cache controller.
"""

from __future__ import annotations

from sglang.srt.managers.req_types import FINISH_ABORT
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


def _node_by_id(tree_cache, node_id):
    tree_core = getattr(tree_cache, "tree_core", None)
    lookup = getattr(tree_core, "node_by_id", None)
    if lookup is None or node_id is None:
        return None
    try:
        return lookup(node_id)
    except Exception:
        return None


def _save_root_path_horizons(
    tree_cache, node_id, saved: dict[object, float]
) -> list[object]:
    """Snapshot ``node.write_horizon`` from ``node_id`` up to root into ``saved``.

    Returns the walked node list (empty when ``tree_core`` does not expose
    Python tree nodes with ``write_horizon``).
    """
    node = _node_by_id(tree_cache, node_id)
    path: list[object] = []
    while node is not None:
        horizon = getattr(node, "write_horizon", None)
        if horizon is None:
            break
        path.append(node)
        if node not in saved:
            saved[node] = horizon
        node = getattr(node, "parent", None)
    return path


def _restore_horizons(saved: dict[object, float]) -> None:
    for node, horizon in saved.items():
        node.write_horizon = horizon


def preserve_write_horizon_on_write_through_ack(original, cache, ack_id):
    """Preserve root-path ``write_horizon`` across D2H write-through unlocks.

    D2H backups only read device HBM; stamping ``now`` on unlock falsely holds
    old prefixes behind in-flight forwards when evicted later.
    """
    if getattr(cache, "buffer_pipeline", None) is not None:
        return original(cache, ack_id)
    saved: dict[object, float] = {}
    ongoing = getattr(cache, "ongoing_write_through", None)
    entry = ongoing.get(ack_id) if isinstance(ongoing, dict) else None
    if entry is not None:
        lock_node_id = getattr(entry, "lock_node_id", entry[0])
        _save_root_path_horizons(cache, lock_node_id, saved)
    result = original(cache, ack_id)
    _restore_horizons(saved)
    return result


def preserve_write_horizon_on_load_back_transfers(original, cache, *args, **kwargs):
    """Preserve root-path ``write_horizon`` across H2D ``load_back`` unlocks.

    H2D loads allocate unheld pages via DMA (never a TPU forward write) and
    immediately pin the loaded nodes in ``ongoing_load_back`` until completion.
    """
    node_id = (
        kwargs.get("node_id") if "node_id" in kwargs else (args[0] if args else None)
    )
    saved: dict[object, float] = {}
    _save_root_path_horizons(cache, node_id, saved)
    result = original(cache, *args, **kwargs)
    _restore_horizons(saved)
    return result


def preserve_write_horizon_on_loading_check(original, cache, *args, **kwargs):
    """Preserve root-path ``write_horizon`` across completed H2D ack unlocks.

    ``loading_check`` only synchronizes landed H2D DMA events and releases
    their locks; it never runs a forward or inserts new device writes.
    """
    if getattr(cache, "buffer_pipeline", None) is not None:
        return original(cache, *args, **kwargs)
    controller = getattr(cache, "cache_controller", None)
    ack_queue = getattr(controller, "ack_load_queue", None)
    ongoing = getattr(cache, "ongoing_load_back", None)
    saved: dict[object, float] = {}
    if ack_queue and isinstance(ongoing, dict):
        for ack in ack_queue:
            for ack_id in getattr(ack, "node_ids", ()):
                entry = ongoing.get(ack_id)
                if entry is None:
                    continue
                receipts = entry if isinstance(entry, list) else (entry,)
                for receipt in receipts:
                    receipt_node_id = getattr(receipt, "node_id", receipt[0])
                    _save_root_path_horizons(cache, receipt_node_id, saved)
    result = original(cache, *args, **kwargs)
    _restore_horizons(saved)
    return result


def stamp_prefill_done_horizon(result, scheduler, req, *args, **kwargs):
    """Record the radix time counter after a prefill request's synchronized
    forward checkpoint, before it enters ``disagg_prefill_transfer_queue``."""
    del result, scheduler, args, kwargs
    if req is None:
        return
    from sglang.srt.mem_cache.unified_cache.components.base import (
        get_and_increase_time_counter,
    )

    req._tpu_prefill_done_horizon = get_and_increase_time_counter()


def preserve_write_horizon_on_prefill_transfer_release(
    original, scheduler, *args, **kwargs
):
    """Avoid stamping ``now`` onto shared prefixes when a completed PD prefill
    transfer releases seconds after its final forward already synchronized.

    Every request in ``disagg_prefill_transfer_queue`` had its final prefill
    forward synchronized via ``copy_done.synchronize()`` before entering the
    queue (stamping ``_tpu_prefill_done_horizon``). Releasing its lock or
    finalizing its checkpoint during ``process_disagg_prefill_transfer_queue``
    therefore cannot reflect any forward formed after that horizon:
    - Existing nodes keep ``max(prior_horizon, done_horizon)`` on checkpointed
      release (preserving any newer live write on shared ancestors and covering
      SWA window re-attachment) or ``prior_horizon`` on aborted release.
    - Newly created leaves receive ``min(node.write_horizon, done_horizon)``;
      newly split internal nodes also include the max prior horizon of their
      pre-existing children so a split of a live child never lowers its horizon.
    """
    tree_cache = getattr(scheduler, "tree_cache", None)
    queue = getattr(scheduler, "disagg_prefill_transfer_queue", None)
    if tree_cache is None or not queue:
        return original(scheduler, *args, **kwargs)

    saved: dict[object, float] = {}
    req_pre_paths: dict[int, list[object]] = {}
    for req in queue:
        if getattr(req, "pending_bootstrap", False):
            continue
        last_node = getattr(req, "last_node", None)
        if last_node is not None:
            req_pre_paths[id(req)] = _save_root_path_horizons(
                tree_cache, last_node, saved
            )

    done_reqs = original(scheduler, *args, **kwargs)
    if not done_reqs:
        return done_reqs

    # Aggregate target horizons across all released requests in this call so
    # multiple requests sharing an ancestor are order-independent.
    target_horizons: dict[object, float] = {}
    for req in done_reqs:
        is_aborted = isinstance(getattr(req, "finished_reason", None), FINISH_ABORT)
        done_horizon = getattr(req, "_tpu_prefill_done_horizon", None)
        if not is_aborted and done_horizon is None:
            # Fail-safe when entry horizon was not stamped (e.g. synthetic test).
            continue

        touched: list[object] = list(req_pre_paths.get(id(req), ()))
        post_node = _node_by_id(tree_cache, getattr(req, "last_node", None))
        while post_node is not None:
            if getattr(post_node, "write_horizon", None) is None:
                break
            touched.append(post_node)
            post_node = getattr(post_node, "parent", None)

        seen_req_nodes: set[object] = set()
        for node in touched:
            if node in seen_req_nodes:
                continue
            seen_req_nodes.add(node)
            if node in saved:
                candidate = (
                    saved[node] if is_aborted else max(saved[node], done_horizon)
                )
            else:
                if is_aborted or done_horizon is None:
                    continue
                children = getattr(node, "children", None)
                if children:
                    # ``_stamp_write_horizon`` walks upward from the inserted
                    # target node and never stamps children, so any split child
                    # keeps either its ``saved`` horizon or its untouched
                    # ``write_horizon``.
                    child_horizons = [
                        saved[c] if c in saved else getattr(c, "write_horizon", None)
                        for c in children.values()
                    ]
                    if any(h is None for h in child_horizons):
                        continue
                    candidate = max(done_horizon, *child_horizons)
                else:
                    candidate = done_horizon
                candidate = min(node.write_horizon, candidate)

            prev = target_horizons.get(node)
            if prev is None or candidate > prev:
                target_horizons[node] = candidate

    for node, horizon in target_horizons.items():
        node.write_horizon = horizon
    return done_reqs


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
        pp_size = int(getattr(parallel, "pp_size", 1) or 1)
        pp_async_depth = int(getattr(parallel, "pp_async_batch_depth", 0) or 0)
        # Cover concurrent in-flight PP microbatches deterministically across
        # every stage without consulting hardware ``copy_done.query()`` state.
        # Under PP > 1, up to ``pp_size + pp_async_batch_depth`` (pp_loop_size)
        # microbatches overlap in flight across stages.
        window = (
            max(2, pp_size + pp_async_depth)
            if pp_size > 1
            else max(2, pp_async_depth + 2)
        )
        fence.set_logical_flight_window(window)
        # Stage 0 executes each forward ``pp_size - 1`` wave steps ahead of the
        # last stage; hold stage 0's write-through ready reports by that lead
        # while newer forwards remain in flight so downstream stages do not
        # block inside ``writing_check`` before executing the backed-up forward.
        if pp_size > 1 and getattr(parallel, "pp_rank", 0) == 0:
            fence.set_pp_write_ack_lead(pp_size - 1)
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
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache._finish_write_through_ack",
            preserve_write_horizon_on_write_through_ack,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache._load_back_transfers",
            preserve_write_horizon_on_load_back_transfers,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.loading_check",
            preserve_write_horizon_on_loading_check,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.checkpoint_disagg_prefill",
            stamp_prefill_done_horizon,
            HookType.AFTER,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.process_disagg_prefill_transfer_queue",
            preserve_write_horizon_on_prefill_transfer_release,
            HookType.AROUND,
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
