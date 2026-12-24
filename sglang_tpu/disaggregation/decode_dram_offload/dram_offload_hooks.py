"""Hooks of the offload to decode DRAM into the scheduler, the P/D queues and
the radix cache: the lifecycle wrappers listed in ``_patch_targets``; core
itself is unchanged (why, and when to remove them: patches.py).

The L2 controller (``TpuDMAHybridCacheController``) offloads KV from device
memory to this engine's host pool. With the switch on it also holds this
engine's end of the extension to decode DRAM (``decode_dram_extension``, set
by ``attach_dram_offload_extension``): the prefill pushes cold branches to the
decode that served them (prefill_dram_victim_pusher.py) and recalls them when
they return (prefill_dram_prefix_puller.py); the decode lands pushed branches
(decode_dram_victim_receiver.py) and offers them back
(decode_dram_prefix_offerer.py). L2 knows neither requests nor peers, so the
P/D backend supplies a channel to the peer rank and a bootstrap step in which
recall must finish. The channel transfers pages between the peers' host pools.

Installed only with SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM=1;
startup_validation.py refuses the settings the offload does not support.
"""

from __future__ import annotations

import functools
import time
from typing import Any, Callable, Optional, Union

import msgspec

from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeTransferQueue
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang_tpu.disaggregation.decode_dram_offload.decode_dram_prefix_offerer import (
    DecodeDramPrefixOfferer,
)
from sglang_tpu.disaggregation.decode_dram_offload.decode_dram_victim_receiver import (
    DecodeDramVictimReceiver,
)
from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_prefix_puller import (
    PrefillDramPrefixPuller,
)
from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_victim_pusher import (
    PrefillDramVictimPusher,
)
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    anchor_host_pool,
    deletion_orphans_host_only_child,
    draft_swa_host_pool,
    swa_host_pool,
    window_tokens,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
    DramOffloadWorkerContext,
    RankLockstep,
)
from sglang_tpu.disaggregation.decode_dram_offload.startup_validation import (
    validate_engine_args,
)
from sglang_tpu.pd_decode_swa_hicache import (
    has_separate_opaque_offload_cache,
    opaque_offload_cache_of,
    uses_opaque_peer_host_cache,
)
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

_is_installed = False


class PrefillDramOffloadExtension(msgspec.Struct, frozen=True):
    """The prefill's end: recall and push, driven around each step of the
    bootstrap queue."""

    recall: PrefillDramPrefixPuller
    push: PrefillDramVictimPusher


class DecodeDramOffloadExtension(msgspec.Struct, frozen=True):
    """The decode's end: land pushed branches and offer them back, driven by
    the decode queues."""

    landing: DecodeDramVictimReceiver
    source: DecodeDramPrefixOfferer


DramOffloadExtension = Union[PrefillDramOffloadExtension, DecodeDramOffloadExtension]


def attach_dram_offload_extension(
    *, cache: Any, channel: Any, scheduler: Any, decode_queue: Any = None
) -> DramOffloadExtension:
    """Extend the L2 controller to peer DRAM over the P/D backend's channel.
    A decode passes its transfer queue."""
    host_pool = anchor_host_pool(cache)
    swa_pool = swa_host_pool(cache)
    draft_swa_pool = draft_swa_host_pool(cache)
    bind_kwargs: dict[str, Any] = {"retain_metadata": decode_queue is not None}
    if draft_swa_pool is not None:
        channel.bind_host_pools(host_pool, swa_pool, draft_swa_pool, **bind_kwargs)
    else:
        channel.bind_host_pools(host_pool, swa_pool, **bind_kwargs)
    page_size = int(scheduler.token_to_kv_pool_allocator.page_size)
    lockstep = RankLockstep.of(scheduler)
    ctx = DramOffloadWorkerContext(
        cache=cache,
        host_pool=host_pool,
        page_size=page_size,
        channel=channel,
        lockstep=lockstep,
        swa_host_pool=swa_pool,
        window_tokens=window_tokens(cache, page_size),
    )
    if (
        decode_queue is None
        and lockstep.is_pp
        and hasattr(channel, "set_on_offer_accepted")
    ):
        # Report recall offers to PP0 as soon as the ZMQ listener accepts them,
        # avoiding pipeline-depth latency on offer agreement.
        channel.set_on_offer_accepted(
            lambda room, blocks, swa_blocks: lockstep.report(
                ("offer", room),
                [1, len(blocks), -len(blocks), len(swa_blocks), -len(swa_blocks)],
            )
        )
    extension = (
        PrefillDramOffloadExtension(
            recall=PrefillDramPrefixPuller(ctx), push=PrefillDramVictimPusher(ctx)
        )
        if decode_queue is None
        else DecodeDramOffloadExtension(
            landing=DecodeDramVictimReceiver(ctx),
            source=DecodeDramPrefixOfferer(ctx, decode_queue),
        )
    )
    cache.cache_controller.decode_dram_extension = extension
    return extension


def _extension(cache: Any) -> Optional[DramOffloadExtension]:
    controller = opaque_offload_cache_of(cache).cache_controller
    if isinstance(controller, TpuDMAHybridCacheController):
        return controller.decode_dram_extension
    return None


def _settle_host_transfers(extension: DramOffloadExtension) -> None:
    """A tick that does not step the P/D queues (a paused engine, a memory
    release) must still retire the transfers in flight, or the engine never
    goes idle."""
    if isinstance(extension, PrefillDramOffloadExtension):
        extension.recall._lockstep.begin_step()
        extension.recall.free_settled_host_landings()
        extension.push.retire_settled_pushes()
    else:
        extension.source.settle_offers()
        extension.landing.finish_agreed_landings()


def _holds_host_pages_outside_tree(extension: DramOffloadExtension) -> bool:
    if isinstance(extension, PrefillDramOffloadExtension):
        return (
            extension.recall.holds_host_landing_pages()
            or extension.push.has_pushes_in_flight()
        )
    return bool(extension.source.offers) or extension.landing.has_host_landings()


def _release_all(extension: DramOffloadExtension) -> None:
    if isinstance(extension, PrefillDramOffloadExtension):
        extension.push.release_all()
        extension.recall.release_all()
    else:
        extension.landing.release_all()
        extension.source.release_all()


def _decode_add(
    upstream: Callable, queue: DecodePreallocQueue, req: Any, *args, **kwargs
):
    """Wraps ``DecodePreallocQueue.add``: in single-tree decode DRAM offload,
    the decode caches only pushed sessions; when paired with a decoupled opaque
    PP-peer host backing store, Decode caches its own finished requests in its
    separate HBM-only radix tree."""
    if not has_separate_opaque_offload_cache(getattr(queue, "tree_cache", None)):
        req.skip_radix_cache_insert = True
    return upstream(queue, req, *args, **kwargs)


def _prefill_init_kv_manager(upstream: Callable, queue: Any) -> Any:
    """Wraps ``PrefillBootstrapQueue._init_kv_manager``: refuse unsupported
    settings before the manager exists, then extend L2 over its channel."""
    scheduler = queue.scheduler
    validate_engine_args(role="prefill", scheduler=scheduler)
    manager = upstream(queue)
    attach_dram_offload_extension(
        cache=scheduler.tree_cache,
        channel=manager.dram_offload_channel,
        scheduler=scheduler,
    )
    return manager


def _decode_init_kv_manager(upstream: Callable, queue: DecodePreallocQueue) -> Any:
    """Wraps ``DecodePreallocQueue._init_kv_manager``: as on the prefill."""
    validate_engine_args(role="decode", scheduler=queue.scheduler)
    manager = upstream(queue)
    offload_cache = opaque_offload_cache_of(queue.tree_cache)
    if offload_cache is not queue.tree_cache:
        # Decode's primary radix tree is device-only HBM; opaque PP-stage DRAM
        # pages live in the decoupled backing store and are never locally
        # restored via Decode's L2/L3 HiCache load-back state machine.
        queue.scheduler.enable_decode_hicache = False
    attach_dram_offload_extension(
        cache=offload_cache,
        channel=manager.dram_offload_channel,
        scheduler=queue.scheduler,
        decode_queue=queue.transfer_queue,
    )
    return manager


def _move_bootstrapped(upstream: Callable, queue: Any, *args, **kwargs) -> Any:
    """Wraps ``PrefillBootstrapQueue.move_bootstrapped``: drive the prefill's
    end before the step, settle the requests that left bootstrap after it."""
    scheduler = queue.scheduler
    extension = _extension(scheduler.tree_cache)
    extension.recall._lockstep.begin_step()
    serving = (
        bool(queue.queue or scheduler.waiting_queue)
        or not scheduler.running_batch.is_empty()
    )
    # Intake and queue moves are synchronized across attention-TP ranks. Only
    # their shared idle state can skip selection without a pressure vote.
    # With bootstrap requests, piggyback the vote on recall-status agreement.
    selection_agreed = extension.recall.advance(
        queue.queue,
        waiting_reqs=scheduler.waiting_queue,
        push_under_pressure=extension.push._under_host_pressure()
        if queue.queue
        else None,
    )
    extension.push.advance(
        serving=serving, selection_agreed=selection_agreed if queue.queue else True
    )
    bootstrapped = upstream(queue, *args, **kwargs)
    # Core all-reduces the polls, so every rank bootstraps and drops the same
    # requests in a step and the tree inserts below are in step.
    for req in bootstrapped:
        extension.push.note_decode_of(
            req, recalled=extension.recall.insert_recalled_host_prefix(req)
        )
    extension.recall.drop_departed(queue.queue)
    return bootstrapped


def _release_memory_occupation(upstream: Callable, queue: Any) -> Any:
    """Wraps ``PrefillBootstrapQueue.release_memory_occupation``: let go of
    the pages the prefill's end holds first."""
    _release_all(_extension(queue.scheduler.tree_cache))
    return upstream(queue)


def _record_scheduler_state_for_paused_engine(upstream: Callable, scheduler: Any):
    """Wraps ``Scheduler._record_scheduler_state_for_paused_engine``, a tick
    of a paused engine, which does not step the P/D queues."""
    extension = _extension(scheduler.tree_cache)
    if extension is not None:
        _settle_host_transfers(extension)
    return upstream(scheduler)


def _send_kv_metadata(
    upstream: Callable,
    queue: DecodePreallocQueue,
    decode_req: Any,
    kv_indices: Any,
    page_size: int,
    *args,
    **kwargs,
) -> Any:
    """Wraps ``DecodePreallocQueue._send_kv_metadata``: pin and offer the
    pushed prefix this decode holds for the request first, so that its
    PULL_REQ names the pages. Every rank pre-allocates the same requests in the
    same order in a step, so the host pins agree; a request the decode holds no
    page of (a host receive included) offers nothing."""
    if kwargs["decode_prefix_len"] >= page_size or (
        uses_opaque_peer_host_cache(queue.tree_cache)
        and kwargs.get("destination") is None
    ):
        _extension(queue.tree_cache).source.offer_host_prefix(decode_req)
    return upstream(queue, decode_req, kv_indices, page_size, *args, **kwargs)


def _move_transferred_with_outcomes(
    upstream: Callable, queue: DecodeTransferQueue, *args, **kwargs
):
    """Wraps ``DecodeTransferQueue.move_transferred_with_outcomes``: close the
    offers of the requests that left the queue in this step, on every rank."""
    result = upstream(queue, *args, **kwargs)
    _extension(queue.tree_cache).source.close_departed_offers()
    return result


def _is_busy_decode_queue_step(queue: DecodeTransferQueue, extension: Any) -> bool:
    """Deterministic TP-lockstep check for whether this ``process_decode_queue``
    iteration already runs polling, deferred prealloc, or victim landing."""
    will_act_fn = getattr(extension.landing, "will_act_next_step", None)
    if callable(will_act_fn):
        will_act = will_act_fn()
        if isinstance(will_act, bool) and will_act:
            return True
    scheduler = getattr(queue, "scheduler", None)
    if scheduler is None:
        return False
    if getattr(scheduler, "_tpu_pending_prealloc", False) is True:
        return True
    polling_interval = getattr(scheduler, "polling_interval", None)
    polling_count = getattr(scheduler, "polling_count", None)
    if (
        isinstance(polling_interval, int)
        and polling_interval > 1
        and isinstance(polling_count, int)
    ):
        return (polling_count + 1) % polling_interval == 0
    return False


def _resolve_deferred_releases(upstream: Callable, queue: DecodeTransferQueue) -> Any:
    """Wraps ``DecodeTransferQueue.resolve_deferred_releases``, run every
    decode iteration on every rank: drive the decode's end."""
    result = upstream(queue)
    extension = _extension(queue.tree_cache)
    if _is_busy_decode_queue_step(queue, extension):
        extension.source.settle_offers(allow_unpin=False)
    else:
        extension.source.settle_offers()
    extension.landing.advance()
    return result


def _has_pending_deferred_releases(
    upstream: Callable, queue: DecodeTransferQueue
) -> bool:
    """Wraps ``DecodeTransferQueue.has_pending_deferred_releases``: offered
    and landing pages sit outside the tree by design too."""
    return upstream(queue) or _holds_host_pages_outside_tree(
        _extension(queue.tree_cache)
    )


def _holds_pages_outside_tree(scheduler: Any) -> bool:
    if scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
        return _holds_host_pages_outside_tree(_extension(scheduler.tree_cache))
    if scheduler.disaggregation_mode == DisaggregationMode.DECODE:
        return scheduler.disagg_decode_transfer_queue.has_pending_deferred_releases()
    return False


def _is_fully_idle(
    upstream: Callable,
    scheduler: Any,
    for_health_check: bool = False,
    ignore_waiting: bool = False,
) -> bool:
    """Wraps ``Scheduler.is_fully_idle``: an engine that owns pages outside
    its tree is not idle, so a cache flush is refused and retried instead of
    pulling pages from under a peer's read. A health check asks whether a
    request is running, which those pages do not tell."""
    idle = upstream(
        scheduler, for_health_check=for_health_check, ignore_waiting=ignore_waiting
    )
    if not idle or for_health_check:
        return idle
    return not _holds_pages_outside_tree(scheduler)


# Scheduler steps given to transfers in flight before a memory release: the
# transfer deadline (60 s) at 50 ms a step.
_RELEASE_SETTLE_STEPS = 1200


def _release_memory_occupation_weights(upstream: Callable, updater: Any, recv_req: Any):
    """Wraps ``SchedulerWeightUpdaterManager.release_memory_occupation``,
    which asserts an idle engine: first let the transfers in flight settle, in
    step on every rank."""
    scheduler = updater.scheduler
    extension = _extension(scheduler.tree_cache)
    if (
        isinstance(extension, PrefillDramOffloadExtension)
        and getattr(getattr(extension.recall, "_lockstep", None), "is_pp", False)
        is True
    ):
        # On PP prefill, calling _settle_host_transfers in a nested loop
        # opens a new PPSyncSendWindow round per tick before PP0 forwards
        # recv_reqs to PP1, exhausting the send window. Let upstream's
        # is_fully_idle() refuse while transfers drain on ordinary scheduler
        # iterations instead.
        return upstream(updater, recv_req)
    for _ in range(_RELEASE_SETTLE_STEPS):
        if not _holds_pages_outside_tree(scheduler):
            break
        _settle_host_transfers(extension)
        time.sleep(0.05)
    return upstream(updater, recv_req)


def _evict_device_leaf(upstream: Callable, cache: Any, node_id: Any, tracker: Any):
    """Wraps ``UnifiedRadixCache._evict_device_leaf``: skip a node id the
    walk deleted earlier in the same walk, and keep an unbacked leaf on the
    device while its deletion would orphan a host-only child."""
    if deletion_orphans_host_only_child(cache, node_id) in (None, True):
        return None
    return upstream(cache, node_id, tracker)


def _checkpoint(upstream, cache, req, **kwargs):
    """Wraps ``UnifiedRadixCache.checkpoint``: route the request's leaf to
    the decode that served it."""
    result = upstream(cache, req, **kwargs)
    extension = _extension(cache)
    if isinstance(extension, PrefillDramOffloadExtension):
        extension.push.track_host_leaf(req)
    return result


def _reset_cache(upstream, cache):
    """Wraps ``UnifiedRadixCache.reset``: let go of every page held outside
    the tree first, and also reset a decoupled opaque PP-peer host store."""
    extension = _extension(cache)
    if extension is not None:
        _release_all(extension)
    offload_cache = opaque_offload_cache_of(cache)
    if offload_cache is not cache:
        upstream(offload_cache)
    return upstream(cache)


def _log_hicache_stats(upstream: Callable, reporter: Any) -> Any:
    """Wraps ``SchedulerMetricsReporter._log_hicache_stats``: when Decode's
    HBM radix tree is decoupled from its opaque PP-peer host backing store,
    read host-pool occupancy from the backing store."""
    scheduler = reporter.scheduler
    tree_cache = getattr(scheduler, "tree_cache", None)
    offload_cache = opaque_offload_cache_of(tree_cache)
    if offload_cache is tree_cache:
        return upstream(reporter)
    scheduler.tree_cache = offload_cache
    try:
        return upstream(reporter)
    finally:
        scheduler.tree_cache = tree_cache


def _patch_targets() -> tuple[tuple[Any, str, Callable], ...]:
    # Imported here: these modules are heavy and installs run early.
    from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.metrics_reporter import (
        SchedulerMetricsReporter,
    )
    from sglang.srt.managers.scheduler_components.weight_updater import (
        SchedulerWeightUpdaterManager,
    )

    return (
        (UnifiedRadixCache, "reset", _reset_cache),
        (UnifiedRadixCache, "checkpoint", _checkpoint),
        (UnifiedRadixCache, "_evict_device_leaf", _evict_device_leaf),
        (DecodePreallocQueue, "add", _decode_add),
        (DecodePreallocQueue, "_init_kv_manager", _decode_init_kv_manager),
        (DecodePreallocQueue, "_send_kv_metadata", _send_kv_metadata),
        (PrefillBootstrapQueue, "_init_kv_manager", _prefill_init_kv_manager),
        (PrefillBootstrapQueue, "move_bootstrapped", _move_bootstrapped),
        (
            PrefillBootstrapQueue,
            "release_memory_occupation",
            _release_memory_occupation,
        ),
        (Scheduler, "is_fully_idle", _is_fully_idle),
        (
            SchedulerMetricsReporter,
            "_log_hicache_stats",
            _log_hicache_stats,
        ),
        (
            SchedulerWeightUpdaterManager,
            "release_memory_occupation",
            _release_memory_occupation_weights,
        ),
        (
            Scheduler,
            "_record_scheduler_state_for_paused_engine",
            _record_scheduler_state_for_paused_engine,
        ),
        (
            DecodeTransferQueue,
            "move_transferred_with_outcomes",
            _move_transferred_with_outcomes,
        ),
        (DecodeTransferQueue, "resolve_deferred_releases", _resolve_deferred_releases),
        (
            DecodeTransferQueue,
            "has_pending_deferred_releases",
            _has_pending_deferred_releases,
        ),
    )


def _wrap(owner: Any, name: str, impl: Callable) -> None:
    upstream = getattr(owner, name)

    @functools.wraps(upstream)
    def wrapper(*args, **kwargs):
        return impl(upstream, *args, **kwargs)

    setattr(owner, name, wrapper)


def install() -> None:
    global _is_installed
    if _is_installed:
        return
    _is_installed = True
    for owner, name, impl in _patch_targets():
        _wrap(owner, name, impl)
