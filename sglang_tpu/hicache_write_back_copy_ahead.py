# SPDX-License-Identifier: Apache-2.0
"""Copy the next eviction victims to host ahead of write_back evictions.

Why: under ``--hicache-write-policy write_back`` the unified cache copies a
     victim's KV to host at eviction time and waits for the copy before it
     frees the device pages. On TPU the engine D2H is a background DMA that
     is also fenced behind every in-flight forward, so each such eviction
     stalls the scheduler for a device sync plus the copy, on the allocation
     path of the batch being formed.
How: ``WriteBackCopyAhead`` keeps the next ``copy_ahead_tokens`` of KV in
     eviction order, the copy-ahead window, copied to host. Eviction still
     runs only when allocation needs pages, and the copied nodes stay on
     device until then. Once per scheduler step, after the cache's own ack
     poll, it walks the two orders the eviction takes (FULL device leaves by
     eviction priority, a parent once its last device child is covered; and,
     with its own share of the window, the SWA LRU) and issues a
     write-through style backup, locked until its ack, for every victim in
     the window without a host copy. The per-step poll reaps the acks and
     releases the locks, so an eviction demotes those victims without
     waiting; a victim past the window takes the synchronous path, which
     does not wait for window copies. An eviction that comes up short behind
     window copies waits for them once and walks again.
     AFTER UnifiedRadixCache.init_hicache (attach the window), REPLACE
     UnifiedRadixCache._evict (skip the trailing drain; retry once behind
     window copies), AFTER UnifiedRadixCache.check_hicache_events (refill the
     window; under free-ahead, demote acked victims first), ADD
     UnifiedRadixCache.poll_free_ahead_while_waiting (the same on a pass of the
     P/D prefill's result wait), AROUND UnifiedRadixCache._finish_write_through_ack (a window
     copy's lock release leaves the write horizon alone), AROUND
     UnifiedRadixCache.writing_check and REPLACE
     UnifiedRadixCache.backup_node_for_write_back (a synchronous write_back
     wait skips window copies it does not depend on). Only TPU DMA write_back
     caches take the new arms.
Upstream PR or issue: not filed; the walk reads the Python tree core.
Remove when: core backs up the eviction frontier asynchronously itself.

Every Full host copy of a node inside the window is pinned, whoever made it, or
host pressure would reclaim it as a duplicate and the next step would copy the
same victim again. Outside the window it is an ordinary duplicate, so the host
pins at most ``copy_ahead_tokens`` of duplicates. A window of 0 keeps the
synchronous policy.

Free-ahead (``SGLANG_TPU_HICACHE_FREE_AHEAD=<tokens>``, off by default) keeps that
many Full-KV tokens of device pages free, so an allocation rarely finds a shortfall
and the eviction rarely runs on the batch-formation path. ``free_ahead`` demotes
window victims early, at the HiCache poll, under these rules:
  * A victim is demoted only when its host copy is complete: the node is backed up,
    no component state is device-only, and no copy of it is pending. A pending mark
    is cleared only by ``_finish_write_through_ack``, which the poll drives from the
    ack count MIN-reduced over the ranks, so the copy has landed on every rank.
    ``free_ahead`` issues no copy and waits for none.
  * Victims come from the eviction's own Full device walk
    (``_evict_device_next_node``, hence ``_device_eviction_key``), and the walk stops
    at the first victim that is not ready: the demoted nodes are a prefix of what an
    eviction of the same size would take. The walk offers only unlocked device
    leaves, so a node a running or queued request (or a copy in flight) locks is
    never demoted.
  * A victim whose pages the KV free fence would hold (written since the oldest
    running forward's batch formed) also stops the walk: its pages would not count
    toward the reserve until that forward retires.
  * Every input is the same on every rank: tree and allocator state, the fence's
    formed and retired forwards, the reduced ack count. The poll runs at batch
    formation and, on the P/D prefill, on each pass of the result wait, whose passes
    the ranks leave together (the readiness of the result is MIN-reduced).
Only the Full pool has a reserve; a window pool's shortfall is evicted as before.
"""

from __future__ import annotations

import heapq
import logging
import time
from typing import TYPE_CHECKING, Callable, Optional

from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    EvictParams,
    EvictResult,
    IncLockRefResult,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.plan import TREE_STATE
from sglang.srt.mem_cache.unified_cache.cache_action import BackupKV
from sglang.srt.mem_cache.unified_cache.components import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)
from sglang_tpu.envs import envs as tpu_envs

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
        UnifiedTreeCore,
        UnifiedTreeNode,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)

# Default window, in prefill chunks. A copy started in a step lands only after
# the forward in flight; measured on gpt-oss-120b TP8, two chunks still left
# 5-10 ms of stall per eviction and four left none.
_COPY_AHEAD_CHUNKS = 4
# Stands in for the chunk when chunked prefill is off.
_DEFAULT_CHUNK_TOKENS = 4096
# The SWA eviction order gets 1/_SWA_WINDOW_DIVISOR of the window when no
# dedicated SWA copy-ahead budget is configured.
_SWA_WINDOW_DIVISOR = 4
# Default independent SWA copy-ahead budget on the unified KV pool.
_DEFAULT_UNIFIED_SWA_COPY_AHEAD_TOKENS = 131072


def resolve_copy_ahead_tokens(
    *, chunked_prefill_size: Optional[int], page_size: int
) -> int:
    tokens = tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.get()
    if tokens is None:
        chunk = chunked_prefill_size
        if chunk is None or chunk <= 0:
            chunk = _DEFAULT_CHUNK_TOKENS
        tokens = _COPY_AHEAD_CHUNKS * chunk
    if tokens <= 0:
        return 0
    return -(-tokens // page_size) * page_size


def resolve_swa_copy_ahead_tokens(
    *, is_unified_pool: bool, page_size: int
) -> Optional[int]:
    tokens = tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_SWA_COPY_AHEAD_TOKENS.get()
    if tokens is None:
        if not is_unified_pool:
            return None
        tokens = _DEFAULT_UNIFIED_SWA_COPY_AHEAD_TOKENS
    if tokens <= 0:
        return 0
    return -(-tokens // page_size) * page_size


class WriteBackCopyAhead:
    """Keeps the eviction frontier of a write_back unified cache copied to host."""

    def __init__(
        self,
        *,
        cache: UnifiedRadixCache,
        copy_ahead_tokens: int,
        swa_copy_ahead_tokens: Optional[int] = None,
        free_ahead_tokens: int = 0,
    ) -> None:
        self._cache = cache
        self.copy_ahead_tokens = copy_ahead_tokens
        self.swa_copy_ahead_tokens = swa_copy_ahead_tokens
        # Full-KV tokens kept free on device by demoting acked victims early; 0: off.
        self.free_ahead_tokens = free_ahead_tokens
        # Window copies whose ack was finished; the result-wait poll walks again
        # only when this moved, which is the same pass on every rank.
        self.num_acks_finished = 0
        # Whether the current result wait has walked since the last step's poll.
        self._walked_in_wait = False
        self.num_free_ahead_demotes = 0
        self.num_free_ahead_tokens = 0
        # ack id (= node id) -> tokens of a window copy not yet acked.
        self._pending: dict[int, int] = {}
        # The pending copies the SWA order issued; each order has its own cap
        # on copies in flight, keyed by whether it is the SWA order.
        self._swa_pending: set[int] = set()
        self._caps: dict[bool, int] = {False: copy_ahead_tokens, True: 0}
        self._inflight_tokens: dict[bool, int] = {False: 0, True: 0}
        # node id -> host lock receipt, held while the copied node is on device
        # and inside the window.
        self._host_locks: dict[int, DecLockRefParams] = {}
        self.num_backups = 0
        self.num_tokens = 0

    @property
    def pending_node_ids(self) -> set[int]:
        return set(self._pending)

    def owns_ack(self, ack_id: int) -> bool:
        return ack_id in self._pending

    def forget_ack(self, ack_id: int) -> None:
        # At the ack, not the next refill: the node's later synchronous backup
        # reuses the ack id and must not look like a window copy.
        tokens = self._pending.pop(ack_id, None)
        if tokens is not None:
            self._inflight_tokens[ack_id in self._swa_pending] -= tokens
            self.num_acks_finished += 1
        self._swa_pending.discard(ack_id)

    def window_ack_of(self, node_id: int) -> set[int]:
        """The window ack ``node_id`` is pending under, if any; a barrier backup
        marks only the node and unbacked ancestors below the first pending one."""
        ack_id = self._cache.tree_core.node_by_id(node_id).write_through_pending_id
        return {ack_id} if ack_id in self._pending else set()

    def wait_for_acks(self, *, window_acks: set[int] = frozenset()) -> None:
        """Finish every queued ack except those holding only window copies not
        in ``window_acks``; the step's poll reaps the rest.

        Rank-consistent: every rank queues the same acks and owns the same
        window copies, so every rank removes the same entries.
        """
        cache = self._cache
        controller = cache.cache_controller
        controller.start_writing()
        kept = []
        for ack in controller.ack_write_queue:
            if all(
                ack_id in self._pending and ack_id not in window_acks
                for ack_id in ack.node_ids
            ):
                kept.append(ack)
                continue
            ack.finish_event.synchronize()
            for ack_id in ack.node_ids:
                if ack_id in cache.ongoing_write_through:
                    cache._finish_write_through_ack(ack_id)
            cache._log_write_ack_metrics(ack)
        controller.ack_write_queue.clear()
        controller.ack_write_queue.extend(kept)

    def free_device_tokens(self) -> int:
        """Full-KV tokens an allocation can take now without waiting for a forward:
        the pool's available size less the pages the KV free fence holds."""
        cache = self._cache
        available = cache._pool_available(BASE_COMPONENT_TYPE)
        allocator = cache.token_to_kv_pool_allocator
        pool = getattr(allocator, "full_attn_allocator", allocator)
        held = getattr(pool, "held_pages", None)
        if held is not None:
            available -= held.num_pages * cache.page_size
        return available

    def _ready_to_demote(self, node: UnifiedTreeNode) -> bool:
        """Whether ``node`` can leave the device with no copy and no wait, into pages
        that are free at once."""
        cache = self._cache
        if (
            not node.backuped
            # A copy that still reads the node's device slots; cleared only by the
            # rank-consistent ack.
            or node.write_through_pending_id is not None
            or cache.tree_core.needs_incremental_component_backup(node.id)
            # The walk offers unlocked nodes only; never demote under a lock.
            or any(cd.lock_ref > 0 for cd in node.component_data)
        ):
            return False
        fence = getattr(cache.token_to_kv_pool_allocator, "kv_free_fence", None)
        return fence is None or fence.no_running_forward_writes(node.write_horizon)

    def free_ahead(self) -> int:
        """Demote the next eviction victims that are ready, in eviction order, until
        ``free_ahead_tokens`` are free; the Full tokens demoted. See the module
        docstring for the rules."""
        cache = self._cache
        if (
            self.free_ahead_tokens <= 0
            or cache.disable
            or cache.cache_controller is None
        ):
            return 0
        ct = BASE_COMPONENT_TYPE
        shortfall = self.free_ahead_tokens - self.free_device_tokens()
        if shortfall <= 0:
            return 0
        core: UnifiedTreeCore = cache.tree_core
        tracker = {component: 0 for component in cache.tree_components}
        demoted = 0
        # The eviction's own walk, so the victims and their order are the eviction's.
        core.evict_device_start(ct, shortfall)
        try:
            while tracker[ct] < shortfall:
                node_id, _ = cache._evict_device_next_node(ct, tracker)
                if node_id is None:
                    break
                if not self._ready_to_demote(core.node_by_id(node_id)):
                    # The eviction would copy this victim, or wait for it, before
                    # any later one: stop, so the order is kept.
                    break
                backup_kv = cache._evict_device_leaf(node_id, tracker)
                assert backup_kv is None, f"free-ahead victim {node_id} needs a copy"
                demoted += 1
        finally:
            core.evict_device_end(ct)
        self.num_free_ahead_demotes += demoted
        self.num_free_ahead_tokens += tracker[ct]
        return tracker[ct]

    def refill(self) -> None:
        """Keep the victims inside the window copied to host and pinned."""
        cache = self._cache
        if cache.disable or cache.cache_controller is None:
            return
        # Before the walk, so this step's copies can take the freed host slots.
        self._release_host_locks(window=None)
        core: UnifiedTreeCore = cache.tree_core
        # The SWA order gets either its own configured share or a reserved
        # fraction of the Full window whenever many leaves are evictable.
        full_cap = self.copy_ahead_tokens
        swa_cap = 0
        if cache.is_swa_enabled and core.has_swa_host_pool:
            if self.swa_copy_ahead_tokens is None:
                swa_cap = self.copy_ahead_tokens // _SWA_WINDOW_DIVISOR
                full_cap = self.copy_ahead_tokens - swa_cap
            else:
                swa_cap = self.swa_copy_ahead_tokens
        self._prune_acked()
        window: set[int] = set()
        # Copies in flight are locked, so neither walk sees them: subtract them.
        self._caps = {False: full_cap, True: swa_cap}
        full_budget = self._caps[False] - self._inflight(swa=False)
        if full_budget > 0:
            self._cover_full(core=core, budget=full_budget, window=window)
        swa_budget = self._caps[True] - self._inflight(swa=True)
        if swa_budget > 0:
            self._cover_swa(core=core, budget=swa_budget, window=window)
        self._release_host_locks(window=window)

    def _release_host_locks(self, *, window: Optional[set[int]]) -> None:
        """Unpin copies whose node left the device and, given the walked
        ``window``, landed copies whose node is outside it."""
        core = self._cache.tree_core
        for node_id, params in list(self._host_locks.items()):
            try:
                node = core.node_by_id(node_id)
            except KeyError:
                del self._host_locks[node_id]
                continue
            outside = (
                window is not None
                and node_id not in window
                and node_id not in self._pending
            )
            if node.evicted or outside:
                self._cache.dec_host_lock_ref(node_id, params)
                del self._host_locks[node_id]

    def _prune_acked(self) -> None:
        ongoing = self._cache.ongoing_write_through
        for ack_id in [a for a in self._pending if a not in ongoing]:
            self.forget_ack(ack_id)

    def _inflight(self, *, swa: bool) -> int:
        return self._inflight_tokens[swa]

    def _cover_full(
        self, *, core: UnifiedTreeCore, budget: int, window: set[int]
    ) -> None:
        full = self._cache.components[BASE_COMPONENT_TYPE]
        # The device walk's key, which skips session coverage when it is host-only.
        priority = full._device_eviction_key
        heap = [(priority(n), n) for n in core.evictable_device_leaves]
        heapq.heapify(heap)
        taken: set[int] = set()
        covered = 0
        while heap and covered < budget:
            _, node = heapq.heappop(heap)
            if node.id in taken:
                continue
            taken.add(node.id)
            value = node.component_data[BASE_COMPONENT_TYPE].value
            if value is None:
                continue
            covered += len(value)
            if covered > budget:
                # Crossing the window's end: left to the synchronous backup.
                break
            window.add(node.id)
            self._keep_copied(node, swa=False)
            # The parent is the next victim once its last device child is gone.
            parent = node.parent
            if (
                parent is not None
                and parent is not core.root_node
                and not parent.evicted
                and all(cd.lock_ref == 0 for cd in parent.component_data)
                and all(
                    child.id in taken
                    or child.component_data[BASE_COMPONENT_TYPE].value is None
                    for child in parent.children.values()
                )
            ):
                heapq.heappush(heap, (priority(parent), parent))

    def _cover_swa(
        self, *, core: UnifiedTreeCore, budget: int, window: set[int]
    ) -> None:
        # Mirrors SWAComponent._evict_device_next_node. Copied or pinned nodes
        # count Full tokens; the rest, and candidates too large to fit, count SWA.
        ct = ComponentType.SWA
        swa = self._cache.components[ct]
        lru = core.lru_lists[ct]
        covered = 0
        node = lru.get_lru_no_lock()
        while node is not None and covered < budget:
            cd = node.component_data[ct]
            full_value = node.component_data[BASE_COMPONENT_TYPE].value
            if cd.value is not None and full_value is not None:
                # The eviction backs up an internal node only for a window it would copy.
                # SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES: a backed-up node with a needed
                # device-only window slice is a candidate too, and its copy is that
                # slice alone.
                window_only = (
                    core.swa_backup_backed_nodes
                    and cd.host_value is None
                    and node.backuped
                    and swa._window_slice_needed(node)
                )
                candidate = (
                    node in core.evictable_device_leaves
                    or node.id in self._host_locks
                    or (
                        cd.host_value is None
                        and not node.backuped
                        and swa.needs_incremental_backup(node)
                    )
                    or window_only
                )
                cost = len(cd.value) if window_only else len(full_value)
                if candidate and covered + cost <= budget:
                    covered += cost
                    window.add(node.id)
                    self._keep_copied(node, swa=True)
                else:
                    covered += len(cd.value)
            node = lru.get_prev_no_lock(node)

    def _keep_copied(self, node: UnifiedTreeNode, *, swa: bool) -> None:
        """Pin ``node``'s host copy, copying it first if its Full KV or any auxiliary
        component state is missing from host and the order's copies in flight stay
        within its cap."""
        if node.write_through_pending_id is not None:
            return
        cache = self._cache
        needs_full = not node.backuped
        # A backed-up victim whose SWA slice is on device only: its eviction would
        # otherwise run that backup synchronously.
        needs_incremental = (
            not needs_full
            and cache.tree_core.needs_incremental_component_backup(node.id)
        )
        if node.id in self._host_locks and not needs_incremental:
            return
        if needs_full or needs_incremental:
            # A stale window's Full copy would carry no SWA, and once a match revives
            # it, its eviction skips backuped nodes; the eviction backs it up instead.
            if (
                needs_full
                and cache.is_swa_enabled
                and cache.tree_core.has_swa_host_pool
                and cache.tree_core.lru_lists[ComponentType.SWA].skips_host_backup(node)
            ):
                return
            full_tokens = len(node.component_data[BASE_COMPONENT_TYPE].value)
            if self._inflight(swa=swa) + full_tokens > self._caps[swa]:
                if node.backuped and node.id not in self._host_locks:
                    self._host_locks[node.id] = self._pin_full_host(node)
                return
            swa_tokens = 0
            if cache.is_swa_enabled and cache.tree_core.has_swa_host_pool:
                swa_tokens = self._reserve_swa_host(node)
            # Locked until the ack, like a write-through backup, so no eviction
            # frees pages the DMA still reads; the ack releases the lock.
            written = cache._execute_and_commit_kv_backup(
                BackupKV(node_ids=[node.id]), write_back=False
            )
            if written is None or node.id not in cache.ongoing_write_through:
                # Nothing queued (no host room, or nothing left to copy): keep the
                # Full pin so the copy is retried on a later refill.
                if node.backuped and node.id not in self._host_locks:
                    self._host_locks[node.id] = self._pin_full_host(node)
                return
            # An incremental backup writes 0 Full tokens, but its pending ack locks
            # the node's Full device slots until it lands: count them against the cap.
            inflight_tokens = written if written > 0 else full_tokens
            self._pending[node.id] = inflight_tokens
            self._inflight_tokens[swa] += inflight_tokens
            if swa:
                self._swa_pending.add(node.id)
            self.num_backups += 1
            self.num_tokens += (
                written
                if written > 0
                else (swa_tokens if isinstance(swa_tokens, int) else 0)
            )
        # Pinned while in the window: host pressure must not reclaim a copy the
        # next eviction is about to need.
        if node.id not in self._host_locks:
            self._host_locks[node.id] = self._pin_full_host(node)

    def _pin_full_host(self, node: UnifiedTreeNode) -> DecLockRefParams:
        # Full only: an SWA host lock would hold a window of ancestors off the
        # SWA host LRU and steer SWA host eviction onto host leaves.
        core = self._cache.tree_core
        result = IncLockRefResult(
            node_id=node.id,
            skipped_lock_components=tuple(
                c.component_type
                for c in core.components
                if c.component_type != BASE_COMPONENT_TYPE
            ),
        )
        full = self._cache.components[BASE_COMPONENT_TYPE]
        return full.acquire_component_lock(
            node=node, result=result, lock_host=True
        ).to_dec_params()

    def _reserve_swa_host(self, node: UnifiedTreeNode) -> int:
        """Make host room for the SWA slices ``node``'s backup copies; their tokens."""
        cache = self._cache
        swa = cache.components[ComponentType.SWA]
        needed = sum(
            len(n.component_data[ComponentType.SWA].value)
            for n in swa._collect_unbacked_swa_nodes(node)
        )
        pool = cache.host_pool_group.get_pool(PoolName.SWA)
        if needed and pool is not None and pool.available_size() < needed:
            cache.evict_host(num_tokens=needed, component_type=ComponentType.SWA)
        return needed


def resolve_free_ahead_tokens(*, page_size: int) -> int:
    tokens = tpu_envs.SGLANG_TPU_HICACHE_FREE_AHEAD.get()
    if tokens is None or tokens <= 0:
        return 0
    return -(-tokens // page_size) * page_size


def attach_copy_ahead(
    *, cache: UnifiedRadixCache, chunked_prefill_size: Optional[int]
) -> None:
    """Give a TPU DMA write_back cache a copy-ahead window; others get None."""
    from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

    cache._write_back_copy_ahead = None
    controller = cache.cache_controller
    if (
        not isinstance(controller, TpuDMAHybridCacheController)
        or controller.write_policy != "write_back"
        or cache.host_memory_mode != "cache"
    ):
        return
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

    if cache.pp_size > 1 or not isinstance(cache.tree_core, UnifiedTreeCore):
        logger.warning(
            "HiCache write_back copy-ahead needs the Python tree core and no "
            "pipeline parallelism; evictions back up their victims synchronously."
        )
        return
    copy_ahead_tokens = resolve_copy_ahead_tokens(
        chunked_prefill_size=chunked_prefill_size, page_size=cache.page_size
    )
    if copy_ahead_tokens <= 0:
        logger.info(
            "HiCache write_back copy-ahead off: evictions back up synchronously."
        )
        return
    from sglang_tpu.unified_kv_pool import TpuUnifiedSWATokenToKVPoolAllocator

    is_unified = isinstance(
        cache.token_to_kv_pool_allocator, TpuUnifiedSWATokenToKVPoolAllocator
    )
    swa_copy_ahead_tokens = (
        resolve_swa_copy_ahead_tokens(
            is_unified_pool=is_unified, page_size=cache.page_size
        )
        if cache.is_swa_enabled
        else None
    )
    free_ahead_tokens = resolve_free_ahead_tokens(page_size=cache.page_size)
    cache._write_back_copy_ahead = WriteBackCopyAhead(
        cache=cache,
        copy_ahead_tokens=copy_ahead_tokens,
        swa_copy_ahead_tokens=swa_copy_ahead_tokens,
        free_ahead_tokens=free_ahead_tokens,
    )
    logger.info(
        "HiCache write_back copy-ahead: %d tokens copied to host ahead of eviction.",
        copy_ahead_tokens,
    )
    if free_ahead_tokens > 0:
        logger.info(
            "HiCache write_back free-ahead: acked victims are demoted while fewer "
            "than %d device tokens are free.",
            free_ahead_tokens,
        )


def evict_with_copy_ahead(
    cache: UnifiedRadixCache,
    params: EvictParams,
    *,
    demand: Optional[dict[ComponentType, int]] = None,
    satisfied: Optional[Callable[[], bool]] = None,
) -> EvictResult:
    if cache.disable:
        return EvictResult()
    start_time = time.perf_counter()
    tracker = {ct: 0 for ct in cache.tree_components}
    request_by_type = cache._evict_request_by_type(params)
    cache._evict_components(
        request_by_type, tracker, demand=demand, satisfied=satisfied
    )
    # Short behind window copies' locks would retract a request: wait for them
    # once and walk again with the same request (the tracker is cumulative).
    copy_ahead = cache._write_back_copy_ahead
    if copy_ahead.pending_node_ids and _is_short(
        cache, request_by_type, tracker, demand, satisfied
    ):
        copy_ahead.wait_for_acks(window_acks=copy_ahead.pending_node_ids)
        cache._evict_components(
            request_by_type, tracker, demand=demand, satisfied=satisfied
        )
    cache.update_eviction_metrics(tracker[BASE_COMPONENT_TYPE], start_time)
    return EvictResult(
        num_tokens_evicted=tracker[BASE_COMPONENT_TYPE],
        mamba_num_evicted=tracker.get(cache.slot_id(TREE_STATE), 0),
        window_num_tokens_evicted={
            name: tracker.get(ct, 0)
            for ct, name in cache._window_sub_pools_by_slot().items()
        },
    )


def _is_short(
    cache: UnifiedRadixCache,
    request_by_type: dict[ComponentType, int],
    tracker: dict[ComponentType, int],
    demand: Optional[dict[ComponentType, int]],
    satisfied: Optional[Callable[[], bool]],
) -> bool:
    if satisfied is not None and satisfied():
        return False
    for component_type in cache.tree_components:
        requested = request_by_type.get(component_type, 0)
        if requested <= 0 or tracker.get(component_type, 0) >= requested:
            continue
        if (
            demand is not None
            and component_type in demand
            and cache._pool_available(component_type) >= demand[component_type]
        ):
            continue
        return True
    return False


def install(cache_cls: Optional[type] = None) -> None:
    """Wrap ``UnifiedRadixCache`` so TPU DMA write_back caches copy ahead."""
    if cache_cls is None:
        from sglang.srt.mem_cache.unified_radix_cache import (
            UnifiedRadixCache as cache_cls,
        )

    orig_init_hicache = cache_cls.init_hicache
    if getattr(orig_init_hicache, "_tpu_write_back_copy_ahead", False):
        return
    orig_evict = cache_cls._evict
    orig_check_hicache_events = cache_cls.check_hicache_events
    orig_finish_ack = cache_cls._finish_write_through_ack
    orig_writing_check = cache_cls.writing_check
    orig_backup_node_for_write_back = cache_cls.backup_node_for_write_back

    def init_hicache(self, server_args, params):
        orig_init_hicache(self, server_args, params)
        attach_copy_ahead(
            cache=self, chunked_prefill_size=server_args.chunked_prefill_size
        )

    def _evict(
        self, params: EvictParams, *, demand=None, satisfied=None
    ) -> EvictResult:
        if self._write_back_copy_ahead is None:
            return orig_evict(self, params, demand=demand, satisfied=satisfied)
        return evict_with_copy_ahead(self, params, demand=demand, satisfied=satisfied)

    def check_hicache_events(self):
        orig_check_hicache_events(self)
        copy_ahead = self._write_back_copy_ahead
        if copy_ahead is not None:
            if copy_ahead.free_ahead_tokens > 0:
                # After the poll above finished the acks every rank has, and before
                # the refill, which then covers the victims behind the demoted ones.
                copy_ahead._walked_in_wait = False
                copy_ahead.free_ahead()
            copy_ahead.refill()
            # Submit now, not at the end of the step: the copy lands a forward earlier.
            self.flush_pending_backups()

    def poll_free_ahead_while_waiting(self):
        """One pass of the P/D prefill's result wait under free-ahead: the step's
        poll (which reaps the acks every rank has), then demote and refill on the
        wait's first pass and whenever a window copy was acked since. Every rank
        makes the same passes and reaps the same acks, so every rank walks on the
        same passes."""
        copy_ahead = self._write_back_copy_ahead
        if copy_ahead is None or copy_ahead.free_ahead_tokens <= 0:
            return
        finished = copy_ahead.num_acks_finished
        orig_check_hicache_events(self)
        if copy_ahead._walked_in_wait and copy_ahead.num_acks_finished == finished:
            return
        copy_ahead._walked_in_wait = True
        copy_ahead.free_ahead()
        copy_ahead.refill()
        self.flush_pending_backups()

    def _finish_write_through_ack(self, ack_id):
        copy_ahead = self._write_back_copy_ahead
        if copy_ahead is None or not copy_ahead.owns_ack(ack_id):
            return orig_finish_ack(self, ack_id)
        # The lock release stamps the victim's path as just written, which
        # would hold its pages behind the in-flight forward once demoted and
        # make the next host reload wait for the device. The copy wrote
        # nothing, so the horizon stays where it was.
        saved = []
        node = self.tree_core.node_by_id(ack_id)
        while node is not None:
            saved.append((node, node.write_horizon))
            node = node.parent
        orig_finish_ack(self, ack_id)
        for node, horizon in saved:
            node.write_horizon = horizon
        copy_ahead.forget_ack(ack_id)

    def writing_check(self, write_back=False, finish_count=None):
        copy_ahead = self._write_back_copy_ahead
        if not write_back or copy_ahead is None:
            return orig_writing_check(self, write_back, finish_count)
        # A synchronous write_back wait skips the window's copies.
        copy_ahead.wait_for_acks()

    def backup_node_for_write_back(self, node_id):
        copy_ahead = self._write_back_copy_ahead
        if copy_ahead is None:
            return orig_backup_node_for_write_back(self, node_id)
        # Upstream drains every ack first in case one already covers this node;
        # of the window copies, only the node's own can.
        copy_ahead.wait_for_acks(window_acks=copy_ahead.window_ack_of(node_id))
        written = self._execute_and_commit_kv_backup(
            BackupKV(node_ids=[node_id]), write_back=True
        )
        if written is None:
            return False
        copy_ahead.wait_for_acks()
        return True

    init_hicache._tpu_write_back_copy_ahead = True
    # Caches that never attach HiCache keep the class default.
    cache_cls._write_back_copy_ahead = None
    cache_cls.init_hicache = init_hicache
    cache_cls._evict = _evict
    cache_cls.check_hicache_events = check_hicache_events
    cache_cls.poll_free_ahead_while_waiting = poll_free_ahead_while_waiting
    cache_cls._finish_write_through_ack = _finish_write_through_ack
    cache_cls.writing_check = writing_check
    cache_cls.backup_node_for_write_back = backup_node_for_write_back
