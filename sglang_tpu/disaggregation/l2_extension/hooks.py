"""Hooks of the L2 extension into decode DRAM: the lifecycle wrappers listed in
``_patch_targets``; core itself is unchanged (why, and when to remove them:
patches.py).

The prefill's HiCache controller holds the extension (``l2_extension``, set by
``attach_prefill_extension``), driven around each step of the bootstrap queue:
the spill engine keeps the cold end of its host tier copied to the decodes
(spill_engine.py), and the host-leaf eviction tells it what left; the fill
path reads a returning prompt's pages back before the request leaves
bootstrap (fill_path.py). The decode
builds its slab with its transfer manager and takes no further part: its agent
thread serves the prefills (decode_slab.py).

Installed only with SGLANG_ENABLE_PREFILL_L2_EXTENSION=1;
startup_validation.py refuses the settings the extension does not support.
"""

from __future__ import annotations

import functools
import logging
import secrets
import time
import weakref
from typing import Any, Callable, Optional

import msgspec
import torch.distributed as dist

from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    anchor_host_pool,
    deletion_orphans_host_only_child,
    swa_host_pool,
    window_tokens,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import RankLockstep
from sglang_tpu.disaggregation.l2_extension.context import (
    AgreedClock,
    NodeHashes,
    PrefillL2Context,
)
from sglang_tpu.disaggregation.l2_extension.decode_registry import DecodeRegistry
from sglang_tpu.disaggregation.l2_extension.decode_slab import build_decode_slab
from sglang_tpu.disaggregation.l2_extension.fill_path import PrefillFillPath
from sglang_tpu.disaggregation.l2_extension.page_format import format_tag
from sglang_tpu.disaggregation.l2_extension.remote_index import RemoteIndex
from sglang_tpu.disaggregation.l2_extension.spill_engine import PrefillSpillEngine
from sglang_tpu.disaggregation.l2_extension.spill_policy import (
    SessionTag,
    SpillFilter,
    SpillPolicy,
)
from sglang_tpu.disaggregation.l2_extension.startup_validation import (
    validate_engine_args,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

logger = logging.getLogger(__name__)

_is_installed = False
# Tree core -> its engine's extension, for the host-leaf eviction hook.
_by_core: weakref.WeakKeyDictionary[Any, PrefillL2Extension] = (
    weakref.WeakKeyDictionary()
)


class _RequestNote(msgspec.Struct, frozen=True):
    """What a request carried out of bootstrap: its session tag and the decode
    that serves it (0 when not known yet)."""

    tag: SessionTag
    decode: int


class PrefillL2Extension:
    """The prefill's end, driven around each step of the bootstrap queue."""

    def __init__(self, ctx: PrefillL2Context, *, fill_timeout_s: float) -> None:
        self.ctx = ctx
        self.spill = PrefillSpillEngine(ctx)
        self.fill = PrefillFillPath(ctx, timeout_s=fill_timeout_s)
        ctx.channel.hold_rooms_for_fill(fill_timeout_s)
        # Request -> its note, until the request is cached.
        self._notes: weakref.WeakKeyDictionary[Any, _RequestNote] = (
            weakref.WeakKeyDictionary()
        )

    def note_bootstrapped(self, req: Any) -> None:
        """A request left bootstrap; every rank, in queue order."""
        endpoint = self.ctx.channel.decode_peer(req.bootstrap_room)
        self.ctx.registry.learn(endpoint)
        self._notes[req] = _RequestNote(
            tag=self.ctx.policy.note_request(req),
            decode=self.ctx.registry.decode_of(endpoint),
        )

    def note_cached(self, req: Any) -> None:
        """The request's KV reached the tree: tag the node it ended on."""
        note = self._notes.get(req)
        if note is None or req.last_node is None:
            return
        try:
            node = self.ctx.cache.tree_core.node_by_id(req.last_node)
        except KeyError:
            return
        self.ctx.policy.tag(node, note.tag)
        self.spill.note_served(node, note.decode)

    def holds_work(self) -> bool:
        """Transfers in flight the engine must settle before it is idle."""
        return self.spill.has_spills_in_flight() or self.fill.holds_work()

    def settle(self) -> None:
        """A tick that does not step the bootstrap queue (a paused engine, a
        memory release) still settles the transfers in flight."""
        self.fill.free_settled_landings()
        self.spill.advance(serving=False, may_start=False)

    def release_all(self) -> None:
        self.fill.release_all()
        self.spill.release_all()


def attach_prefill_extension(
    *, cache: Any, channel: Any, scheduler: Any, bootstrap_timeout: float
) -> PrefillL2Extension:
    """Extend ``cache``'s L2 tier into the decodes' slabs, over ``channel``."""
    host_pool, swa_pool = anchor_host_pool(cache), swa_host_pool(cache)
    channel.bind_host_pools(host_pool, swa_pool)
    page_size = int(scheduler.token_to_kv_pool_allocator.page_size)
    lockstep = RankLockstep.of(scheduler)
    # The prefill's incarnation, shared by its ranks.
    epoch = lockstep.reduce([[secrets.randbits(62) | 1]], dist.ReduceOp.MIN)[0][0]
    server_args = scheduler.server_args
    window_pages = window_tokens(cache, page_size) // page_size
    ctx = PrefillL2Context(
        cache=cache,
        host_pool=host_pool,
        page_size=page_size,
        channel=channel,
        lockstep=lockstep,
        registry=DecodeRegistry(
            channel=channel,
            lockstep=lockstep,
            prefill_epoch=epoch,
            format_tag=format_tag(
                device_pools=(
                    host_pool.device_pool,
                    swa_pool.device_pool if swa_pool is not None else None,
                ),
                model_path=server_args.model_path,
                revision=server_args.revision,
            ),
        ),
        index=RemoteIndex(window_pages=window_pages),
        policy=SpillFilter(
            policy=SpillPolicy(tpu_envs.SGLANG_L2_EXT_SPILL_POLICY.get()),
            page_size=page_size,
        ),
        hashes=NodeHashes(cache=cache, page_size=page_size),
        clock=AgreedClock(),
        prefill_epoch=epoch,
        swa_host_pool=swa_pool,
        window_pages=window_pages,
    )
    fill_timeout = tpu_envs.SGLANG_L2_EXT_FILL_TIMEOUT_S.get()
    extension = PrefillL2Extension(
        ctx,
        # Half the bootstrap timeout: a held request must leave bootstrap well
        # before the decode's waiting timeout, whose clock starts no later.
        fill_timeout_s=bootstrap_timeout / 2 if fill_timeout is None else fill_timeout,
    )
    cache.cache_controller.l2_extension = extension
    _by_core[cache.tree_core] = extension
    logger.info("[l2-ext] prefill epoch %x, window %d pages", epoch, window_pages)
    return extension


def _extension(cache: Any) -> Optional[PrefillL2Extension]:
    controller = cache.cache_controller
    if isinstance(controller, TpuDMAHybridCacheController):
        return controller.l2_extension
    return None


# ----- prefill -------------------------------------------------------------------


def _prefill_init_kv_manager(upstream: Callable, queue: Any) -> Any:
    """Wraps ``PrefillBootstrapQueue._init_kv_manager``: refuse unsupported
    settings before the manager exists, then extend L2 over its channel."""
    scheduler = queue.scheduler
    validate_engine_args(role="prefill", scheduler=scheduler)
    manager = upstream(queue)
    attach_prefill_extension(
        cache=scheduler.tree_cache,
        channel=manager.l2_extension_channel,
        scheduler=scheduler,
        bootstrap_timeout=manager.bootstrap_timeout,
    )
    return manager


def _move_bootstrapped(upstream: Callable, queue: Any, *args, **kwargs) -> Any:
    """Wraps ``PrefillBootstrapQueue.move_bootstrapped``: drive the prefill's
    end before the step, note the requests that left bootstrap after it."""
    scheduler = queue.scheduler
    extension = _extension(scheduler.tree_cache)
    serving = (
        bool(queue.queue or scheduler.waiting_queue)
        or not scheduler.running_batch.is_empty()
    )
    extension.spill.advance(serving=serving)
    extension.fill.advance(queue.queue, waiting_reqs=scheduler.waiting_queue)
    bootstrapped = upstream(queue, *args, **kwargs)
    # Core all-reduces the polls, so every rank bootstraps and drops the same
    # requests in a step and the tree inserts below are in step.
    for req in bootstrapped:
        extension.fill.insert_filled_prefix(req)
        extension.note_bootstrapped(req)
    extension.fill.drop_departed(queue.queue)
    return bootstrapped


def _checkpoint(upstream: Callable, cache: Any, req: Any, **kwargs) -> Any:
    """Wraps ``UnifiedRadixCache.checkpoint``: tag the node the request's KV
    ended on with what spill policy and placement need."""
    result = upstream(cache, req, **kwargs)
    extension = _extension(cache)
    if extension is not None:
        extension.note_cached(req)
    return result


def _evict_host_leaf(upstream: Callable, core: Any, node: Any, *args, **kwargs):
    """Wraps ``UnifiedTreeCore._evict_host_leaf``, the one place every host
    leaf leaves the tree: count it spilled or lost before it goes."""
    extension = _by_core.get(core)
    if extension is not None:
        try:
            extension.spill.on_host_leaf_evicted(node)
        except Exception:  # noqa: BLE001 - accounting must not break eviction
            logger.exception("L2 extension eviction accounting failed")
    return upstream(core, node, *args, **kwargs)


def _evict_device_leaf(upstream: Callable, cache: Any, node_id: Any, tracker: Any):
    """Wraps ``UnifiedRadixCache._evict_device_leaf``: skip a node id the
    walk deleted earlier in the same walk, and keep an unbacked leaf on the
    device while its deletion would orphan a host-only child (a fill's
    landing can leave one)."""
    if deletion_orphans_host_only_child(cache, node_id) in (None, True):
        return None
    return upstream(cache, node_id, tracker)


def _reset_cache(upstream: Callable, cache: Any) -> Any:
    """Wraps ``UnifiedRadixCache.reset``: forget what the index stored first."""
    extension = _extension(cache)
    if extension is not None:
        extension.release_all()
    return upstream(cache)


def _release_memory_occupation(upstream: Callable, queue: Any) -> Any:
    """Wraps ``PrefillBootstrapQueue.release_memory_occupation``."""
    _extension(queue.scheduler.tree_cache).release_all()
    return upstream(queue)


def _record_scheduler_state_for_paused_engine(upstream: Callable, scheduler: Any):
    """Wraps ``Scheduler._record_scheduler_state_for_paused_engine``, a tick
    of a paused engine, which does not step the bootstrap queue."""
    extension = _prefill_extension(scheduler)
    if extension is not None:
        extension.settle()
    return upstream(scheduler)


def _prefill_extension(scheduler: Any) -> Optional[PrefillL2Extension]:
    if scheduler.disaggregation_mode != DisaggregationMode.PREFILL:
        return None
    return _extension(scheduler.tree_cache)


def _is_fully_idle(
    upstream: Callable,
    scheduler: Any,
    for_health_check: bool = False,
    ignore_waiting: bool = False,
) -> bool:
    """Wraps ``Scheduler.is_fully_idle``: an engine with transfers in flight
    is not idle, so a cache flush is refused and retried instead of pulling
    pages from under a peer's read. A health check asks whether a request is
    running, which those transfers do not tell."""
    idle = upstream(
        scheduler, for_health_check=for_health_check, ignore_waiting=ignore_waiting
    )
    if not idle or for_health_check:
        return idle
    extension = _prefill_extension(scheduler)
    return extension is None or not extension.holds_work()


# Scheduler steps given to transfers in flight before a memory release: twice
# the transfer deadline (60 s) at 50 ms a step.
_RELEASE_SETTLE_STEPS = 2400


def _release_memory_occupation_weights(upstream: Callable, updater: Any, recv_req: Any):
    """Wraps ``SchedulerWeightUpdaterManager.release_memory_occupation``,
    which asserts an idle engine: first let the transfers in flight settle, in
    step on every rank."""
    extension = _prefill_extension(updater.scheduler)
    for _ in range(_RELEASE_SETTLE_STEPS if extension is not None else 0):
        if not extension.holds_work():
            break
        extension.settle()
        time.sleep(0.05)
    return upstream(updater, recv_req)


# ----- decode --------------------------------------------------------------------


def _decode_init_kv_manager(upstream: Callable, queue: DecodePreallocQueue) -> Any:
    """Wraps ``DecodePreallocQueue._init_kv_manager``: refuse unsupported
    settings before the manager exists, then lend the slab over its channel."""
    validate_engine_args(role="decode", scheduler=queue.scheduler)
    manager = upstream(queue)
    slab = build_decode_slab(
        scheduler=queue.scheduler,
        channel=manager.l2_extension_channel,
        lockstep=RankLockstep.of(queue.scheduler),
    )
    slab.start()
    return manager


def _patch_targets() -> tuple[tuple[Any, str, Callable], ...]:
    # Imported here: these modules are heavy and installs run early.
    from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.weight_updater import (
        SchedulerWeightUpdaterManager,
    )

    return (
        (UnifiedRadixCache, "reset", _reset_cache),
        (UnifiedRadixCache, "checkpoint", _checkpoint),
        (UnifiedTreeCore, "_evict_host_leaf", _evict_host_leaf),
        (UnifiedRadixCache, "_evict_device_leaf", _evict_device_leaf),
        (PrefillBootstrapQueue, "_init_kv_manager", _prefill_init_kv_manager),
        (PrefillBootstrapQueue, "move_bootstrapped", _move_bootstrapped),
        (
            PrefillBootstrapQueue,
            "release_memory_occupation",
            _release_memory_occupation,
        ),
        (Scheduler, "is_fully_idle", _is_fully_idle),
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
        (DecodePreallocQueue, "_init_kv_manager", _decode_init_kv_manager),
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
