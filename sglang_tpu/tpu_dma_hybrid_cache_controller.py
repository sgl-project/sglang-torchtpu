"""Hybrid HiCache controller for TPU (full + SWA pools) over a TPU DMA backend.

Hybrid sliding-window models run under the unified cache with a
``HostPoolGroup`` of two host pools: the full-attention pool (anchor,
``PoolName.KV``) and the SWA pool (``PoolName.SWA``), each mirroring its own
device sub-pool with its own page-id space. Each ``TpuDMAHostKVPool`` owns a
``TpuDMAKVTransfer`` engine over just its sub-pool's layers, so a transfer
issues one all-layer engine copy per pool.

torch_tpu has no real device streams or events, so the CUDA
``HybridCacheController`` data path (side streams, per-layer load loop,
recorded events) is replaced the same way ``TpuDMAHiCacheController``
replaces the single-pool path: the engine issues every copy off the scheduler
thread and returns poll-only future-events, which serve as the acks and feed a
``BatchDoneCounter`` gating the whole forward instead of a per-layer
``LayerDoneCounter``; index tensors stay host-resident throughout
(``SGLANG_TPU_REQ_TO_TOKEN_ON_HOST=1``).
"""

from __future__ import annotations

import functools
import logging
import time
import weakref
from collections import deque
from typing import Any, Callable, Deque, List, Optional

import torch

from sglang.srt.managers.cache_controller import BatchDoneCounter, HiCacheAck
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    CacheOperation,
    HybridCacheController,
)
from sglang.srt.mem_cache.l2_transfer import (
    L2Transfer,
    L2TransferEngine,
    TransferCompletion,
)
from sglang.srt.mem_cache.pool_host.base import uses_shared_host_layout
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
from sglang_tpu.kv_free_fence import (
    KVFreeFence,
    assert_not_forward_write_target,
    deferred_dma_read,
)
from sglang_tpu.tpu_dma_hicache import NOOP_EVENT, CombinedFutureEvent, TransferEvent
from sglang_tpu.unified_kv_pool import _SharedPagesAllocator

logger = logging.getLogger(__name__)

# Pools indexed by KV allocator pages, which the KV free fence keeps from loads
# while a forward may still write them.
_KV_PAGE_POOLS = frozenset(
    (PoolName.KV, PoolName.SWA, PoolName.DRAFT, PoolName.DRAFT_SWA)
)
# Recurrent-state slots: the fence does not hold freed slots, so a load into one
# waits for the in-flight forwards instead (see start_loading).
_STATE_SLOT_POOLS = frozenset((PoolName.MAMBA,))


def _check_kv_page_pool(name: PoolName) -> None:
    if name not in _KV_PAGE_POOLS | _STATE_SLOT_POOLS:
        raise NotImplementedError(
            f"The TPU hybrid HiCache path does not offload the {name.value} pool."
        )


# Slot ring depth for overlapping whole-batch HiCache H2D loads (current batch
# load + lookahead loads across consecutive pipeline/overlap steps). 16 slots
# prevent ring-wrap stalls under deep PP8 overlap with lookahead enabled.
_BATCH_GATE_DEFAULT_SLOTS = 16
# Maximum deterministic pre-eviction passes before a load allocation when a
# first eviction pass frees a mix of held and unheld pages. Each pass stops
# immediately if no additional unheld capacity is gained.
_MAX_PRE_EVICT_PASSES = 4

PageIdsByPool = dict[PoolName, frozenset[int]]


def _pages_overlap(
    entry_pages: Optional[PageIdsByPool],
    consumer_pages: Optional[PageIdsByPool],
) -> bool:
    """Return True if an in-flight H2D load may overlap the pages read by a
    consuming batch (conservatively True when either side is unscoped or when
    the consumer omits a pool written by the load)."""
    if entry_pages is None or consumer_pages is None:
        return True
    for pool_name, loaded_pages in entry_pages.items():
        if not loaded_pages:
            continue
        needed_pages = consumer_pages.get(pool_name)
        if needed_pages is None:
            return True
        if not loaded_pages.isdisjoint(needed_pages):
            return True
    return False


class BatchGateCounter(BatchDoneCounter):
    """BatchDoneCounter plus sequence-watermark gating, selective per-pool
    page-ID filtering, and per-layer ``wait_until``.

    In addition to ``BatchDoneCounter``'s per-batch slot (``consumer_index``),
    tracks every submitted H2D event with a monotonic sequence number and
    optional destination ``page_ids_by_pool`` so:
    - A batch hitting pages prefetched on an earlier step
      (``consumer_index == -1``) waits until every overlapping load up to its
      watermark has landed.
    - A COLD batch or a WARM_HBM/CONT batch reading disjoint HBM pages skips
      synchronizing unrelated in-flight lookahead DMAs while keeping those
      pending entries in ``_in_flight`` for the later batch that reads them.
    """

    def __init__(self, num_counters: int = _BATCH_GATE_DEFAULT_SLOTS) -> None:
        super().__init__(num_counters=num_counters)
        self._next_seq: int = 0
        self._in_flight: Deque[tuple[int, TransferEvent, Optional[PageIdsByPool]]] = (
            deque()
        )
        self._consumer_watermark: int = -1
        self._consumer_page_ids: Optional[PageIdsByPool] = None
        # Cumulative synchronous H2D stall telemetry (monotonic; never used
        # for scheduling decisions).
        self.wait_sync_count: int = 0
        self.wait_sync_time_s: float = 0.0
        self.wait_watermark_sync_count: int = 0
        self.wait_watermark_sync_time_s: float = 0.0

    @property
    def latest_seq(self) -> int:
        """Monotonic sequence number of the most recently recorded H2D load."""
        return self._next_seq

    def record_in_flight(
        self,
        event: TransferEvent,
        *,
        page_ids_by_pool: Optional[PageIdsByPool] = None,
    ) -> int:
        """Register a newly submitted H2D event and return its sequence number."""
        while self._in_flight and self._in_flight[0][1].query():
            self._in_flight.popleft()
        self._next_seq += 1
        seq = self._next_seq
        self._in_flight.append((seq, event, page_ids_by_pool))
        return seq

    def set_consumer_watermark(
        self,
        watermark: int,
        *,
        page_ids_by_pool: Optional[PageIdsByPool] = None,
    ) -> None:
        """Set the maximum H2D sequence number and read page set for the next forward."""
        self._consumer_watermark = watermark
        self._consumer_page_ids = page_ids_by_pool

    def has_pending_up_to(
        self,
        watermark: int,
        *,
        page_ids_by_pool: Optional[PageIdsByPool] = None,
    ) -> bool:
        """Return True if any unfinished H2D load with ``seq <= watermark`` may
        overlap ``page_ids_by_pool``."""
        if watermark < 0:
            return False
        for seq, event, entry_pages in self._in_flight:
            if seq > watermark:
                break
            if not event.query() and _pages_overlap(entry_pages, page_ids_by_pool):
                return True
        return False

    def wait_up_to(
        self,
        watermark: int,
        *,
        page_ids_by_pool: Optional[PageIdsByPool] = None,
    ) -> None:
        """Synchronize every unfinished H2D load with ``seq <= watermark`` that
        may overlap ``page_ids_by_pool``, keeping disjoint pending entries for
        later consumers."""
        if watermark < 0 or not self._in_flight:
            return
        remaining: Deque[tuple[int, TransferEvent, Optional[PageIdsByPool]]] = deque()
        while self._in_flight:
            entry = self._in_flight.popleft()
            seq, event, entry_pages = entry
            if event.query():
                continue
            if seq <= watermark and _pages_overlap(entry_pages, page_ids_by_pool):
                t0 = time.perf_counter()
                event.synchronize()
                dt = time.perf_counter() - t0
                self.wait_watermark_sync_count += 1
                self.wait_watermark_sync_time_s += dt
                continue
            remaining.append(entry)
        self._in_flight = remaining

    def wait(self) -> None:
        idx = self.consumer_index
        if idx >= 0:
            t0 = time.perf_counter()
            super().wait()
            dt = time.perf_counter() - t0
            self.wait_sync_count += 1
            self.wait_sync_time_s += dt
            # Consume this batch's reload slot once its event has synchronized
            # so subsequent forwards (e.g. speculative draft steps) do not
            # repeatedly re-wait on the same slot or stall if it is reused.
            self.consumer_index = -1
        else:
            super().wait()
        self.wait_up_to(
            self._consumer_watermark,
            page_ids_by_pool=self._consumer_page_ids,
        )

    def wait_until(self, threshold: int) -> None:
        # The whole batch lands at once; the TPU backends read state without it.
        del threshold
        # CompiledForwardShim waited before the graph; branching here guards it.
        if torch.compiler.is_compiling():
            return
        self.wait()

    def reset(self) -> None:
        self._in_flight.clear()
        self._consumer_watermark = -1
        self._consumer_page_ids = None
        super().reset()


class _FencedDeviceToHostEngine(L2TransferEngine):
    """The L2 engine for the unified cache's blocking backup, a host-only state
    checkpoint (SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT). The base engine's torch
    events neither order nor track a TPU DMA, so issue the copy behind the
    in-flight forwards, as start_writing does, and finish on the DMA's event."""

    def __init__(self, controller: TpuDMAHybridCacheController):
        super().__init__(controller.io_backend)
        # The controller owns this engine. A strong reference back would leave its
        # host pools to the garbage collector, which at exit runs after the TPU
        # runtime is gone and crashes. Callers reach the engine through the
        # controller, so it is alive in every call.
        self._controller = weakref.proxy(controller)

    def submit_device_to_host(self, transfers: list[L2Transfer]) -> TransferCompletion:
        # The DMA engine takes pool rows as they are; the base engine would translate.
        assert all(transfer.device_translate is None for transfer in transfers)

        def issue() -> CombinedFutureEvent:
            return CombinedFutureEvent(
                transfer.host_pool.backup_from_device_all_layer(
                    transfer.device_pool,
                    transfer.host_indices,
                    transfer.device_indices,
                    self.io_backend,
                )
                for transfer in transfers
            )

        finish_event = deferred_dma_read(self._controller.kv_free_fence, issue)
        return TransferCompletion(
            start_event=NOOP_EVENT, finish_event=finish_event, timing_enabled=False
        )


class _DeferredWriteEvent:
    """Completion of a write-through D2H held until H2D loads enter the FIFO.

    Used when no ``KVFreeFence`` is attached; fenced controllers defer through
    ``KVFreeFence.set_defer_after_callbacks`` instead.
    """

    def __init__(self, issue: Callable[[], TransferEvent]) -> None:
        self._issue = issue
        self._event: Optional[TransferEvent] = None
        self.issued = False

    def issue(self) -> None:
        if not self.issued:
            self.issued = True
            self._event = self._issue()

    def query(self) -> bool:
        return self._event is not None and self._event.query()

    def synchronize(self) -> None:
        if not self.issued:
            self.issue()
        assert self._event is not None
        self._event.synchronize()


class TpuDMAHybridCacheController(HybridCacheController):
    """Hybrid (multi-pool) HiCache controller whose transfers go through a
    TPU DMA backend, one all-layer call per pool entry."""

    # Set by the scheduler for the tree's controller; see fence_hicache_backups.
    kv_free_fence: Optional[KVFreeFence] = None
    # This engine's end of the prefill DRAM offload's extension to decode
    # DRAM, set once the P/D manager exists; None without it. See
    # disaggregation/decode_dram_offload/dram_offload_hooks.py.
    decode_dram_extension: Optional[Any] = None
    # Class-level defaults keep ``object.__new__(TpuDMAHybridCacheController)``
    # unit tests working without calling ``__init__``.
    _tree_cache_ref: Optional[weakref.ReferenceType[Any]] = None
    _defer_writes: bool = False
    _pending_writes: Optional[Deque[_DeferredWriteEvent]] = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tree_cache_ref = None
        self._defer_writes = False
        self._pending_writes = deque()
        for entry in self.mem_pool_host.entries:
            _check_kv_page_pool(entry.name)
            if entry.name != PoolName.SWA:
                continue
            swa_allocator = getattr(
                self.mem_pool_device_allocator, "swa_attn_allocator", None
            )
            # Both split and unified SWA stacks supply these callbacks. They
            # only allocate reload destinations, whose DMA metadata stays on CPU.
            if (
                type(swa_allocator)
                in (TpuPagedTokenToKVPoolAllocator, _SharedPagesAllocator)
                and entry.device_alloc_fn == swa_allocator.alloc
                and entry.device_free_fn == swa_allocator.free
            ):
                entry.device_alloc_fn = functools.partial(
                    swa_allocator.alloc, return_host=True
                )
        # The engine gates the whole forward at once (no per-layer device streams).
        # Swap the per-layer LayerDoneCounter for a BatchDoneCounter and
        # re-register it on the device pool wrapper (SWAKVPool holds the
        # counter itself; its sub-pools carry None), so CompiledForwardShim's
        # whole-batch ``wait()`` resolves against the reload event.
        self.layer_done_counter = BatchGateCounter()
        self.mem_pool_device.register_layer_transfer_counter(self.layer_done_counter)
        # A packed MTP draft pool's forward gates on its own counter; its pages
        # land in the same engine call as the target's.
        for entry in self.mem_pool_host.entries:
            for draft_pool in entry.packed_draft_device_pools:
                draft_pool.register_layer_transfer_counter(self.layer_done_counter)
        self.l2_transfer_engine = _FencedDeviceToHostEngine(self)

    # ----- draft registration guards -----------------------------------------

    def set_draft_kv_pool(self, draft_device_pool, draft_host_pool):
        # Hybrid models register speculative draft KV as a sidecar pool entry
        # (register_host_pool_entry below); this legacy hook is only reachable
        # from the non-unified cache, which hybrid models never use.
        raise NotImplementedError(
            "Hybrid draft KV registers as a sidecar pool entry, not through "
            "the legacy draft hook."
        )

    def set_mtp_draft_pools(self, mtp_draft_device_pools):
        raise NotImplementedError(
            "MTP draft KV offload is not supported on the TPU hybrid HiCache path."
        )

    # ----- sidecar registration ----------------------------------------------

    def register_host_pool_entry(self, entry) -> None:
        _check_kv_page_pool(entry.name)
        super().register_host_pool_entry(entry)
        # Draft sidecar KV is consumed by the draft model's forward, whose
        # CompiledForwardShim gates on the draft pool's own transfer counter.
        # Point it at the same whole-batch counter as the target pools: the
        # reload ack is a conjunction over every pool's DMA, so the draft KV
        # has landed by the time the counter releases the batch.
        if entry.name in (PoolName.DRAFT, PoolName.DRAFT_SWA):
            entry.device_pool.register_layer_transfer_counter(self.layer_done_counter)

    # ----- lifecycle ---------------------------------------------------------

    def attach_tree_cache(self, tree_cache: Any) -> None:
        """Bind a weak reference to the owning ``UnifiedRadixCache`` for
        deterministic unheld-page pre-eviction before ``load()`` allocates."""
        self._tree_cache_ref = weakref.ref(tree_cache)

    def set_defer_writes(self, defer: bool) -> None:
        """Hold unfenced D2H writes until ``flush_deferred_writes()`` runs."""
        self._defer_writes = defer
        if not defer:
            self.flush_deferred_writes()

    def flush_deferred_writes(self) -> None:
        """Submit every unfenced D2H write queued while deferral was active."""
        pending = self._pending_writes
        if not pending:
            return
        while pending:
            pending.popleft().issue()

    def _pre_evict_draft_swa_sidecar(
        self,
        *,
        fence: KVFreeFence,
        tree_cache: Any,
        swa_tokens: int,
    ) -> None:
        """Iteratively pre-evict unheld DRAFT_SWA sidecar pages when held
        sidecar pages could force ``sidecar.allocator._ensure_free_pages()`` to
        stall inside ``KVFreeFence.wait_for_seq()``."""
        if swa_tokens <= 0:
            return
        sidecar = getattr(self.mem_pool_device_allocator, "draft_swa_sidecar", None)
        sc_alloc = getattr(sidecar, "allocator", None)
        if not isinstance(sc_alloc, TpuPagedTokenToKVPoolAllocator):
            return
        reclaim_fn = getattr(
            self.mem_pool_device_allocator, "_reclaim_draft_swa_sidecar", None
        )
        for _ in range(_MAX_PRE_EVICT_PASSES):
            pot_held_tokens = fence.potential_held_pages(sc_alloc) * sc_alloc.page_size
            if pot_held_tokens <= 0:
                return
            est_unheld = max(0, sc_alloc.available_size() - pot_held_tokens)
            shortfall = max(0, swa_tokens - est_unheld)
            if shortfall <= 0:
                return
            if reclaim_fn is not None:
                need_pages = (
                    swa_tokens + pot_held_tokens + sc_alloc.page_size - 1
                ) // sc_alloc.page_size
                reclaim_fn(tree_cache, need_pages)
            else:
                tree_cache.evict(
                    EvictParams(
                        num_tokens=0,
                        window_num_tokens={BaseSWAKVPool.WINDOW_SUB_POOL: shortfall},
                    )
                )
            after_pot_held = fence.potential_held_pages(sc_alloc) * sc_alloc.page_size
            after_unheld = max(0, sc_alloc.available_size() - after_pot_held)
            if after_unheld <= est_unheld:
                return

    def _pre_evict_unheld_for_load(
        self,
        *,
        full_tokens: int,
        extra_pools: Optional[list[PoolTransfer]],
    ) -> None:
        """Pre-evict old unheld radix pages when potentially held pages could
        force ``KVFreeFence.wait_for_in_flight()`` to stall on a device sync.

        Args:
            full_tokens: Full-attention token count to allocate on device
                (0 when the caller pre-supplied ``device_indices``).
            extra_pools: Optional sidecar pool transfers (such as SWA) whose
                ``device_indices`` will be allocated inside ``super().load()``.

        Uses only ``available_size()`` and ``KVFreeFence.potential_held_*()``
        (both strictly lockstep across TP and PP ranks, never local
        ``copy_done.query()`` state). Runs up to ``_MAX_PRE_EVICT_PASSES``
        bounded passes when an eviction frees a mix of held and unheld pages,
        stopping immediately once the shortfall is met or no unheld progress is
        made. Skips ``write_back`` so pre-eviction never triggers a blocking
        host backup.
        """
        fence = self.kv_free_fence
        if fence is None or self.write_policy == "write_back":
            return
        tree_cache = (
            self._tree_cache_ref() if self._tree_cache_ref is not None else None
        )
        if tree_cache is None:
            return

        full_alloc = getattr(
            self.mem_pool_device_allocator,
            "full_attn_allocator",
            self.mem_pool_device_allocator,
        )
        swa_alloc = getattr(self.mem_pool_device_allocator, "swa_attn_allocator", None)
        swa_tokens = sum(
            transfer.host_indices.numel()
            for transfer in (extra_pools or ())
            if transfer.name == PoolName.SWA
            and transfer.device_indices is None
            and transfer.host_indices is not None
        )

        # Reclaim held DRAFT_SWA sidecar shortfall first: evicting sidecar SWA
        # nodes also frees their paired shared SWA pages in the unified pool.
        self._pre_evict_draft_swa_sidecar(
            fence=fence, tree_cache=tree_cache, swa_tokens=swa_tokens
        )

        # Unified shared-page allocator: Full and SWA share one physical page
        # store and one held-page queue.
        if (
            isinstance(full_alloc, TpuPagedTokenToKVPoolAllocator)
            and isinstance(swa_alloc, TpuPagedTokenToKVPoolAllocator)
            and full_alloc.held_pages is swa_alloc.held_pages
            and hasattr(full_alloc, "_page_store")
        ):
            full_pages = full_tokens // full_alloc.page_size
            swa_pages_per_id = getattr(swa_alloc, "_pages_per_id", 1)
            swa_phys = (swa_tokens // swa_alloc.page_size) * swa_pages_per_id
            need_phys = full_pages + swa_phys
            if need_phys <= 0:
                return
            for _ in range(_MAX_PRE_EVICT_PASSES):
                pot_held_phys = fence.potential_held_physical_pages(full_alloc)
                if pot_held_phys <= 0:
                    return
                avail_phys = full_alloc._page_store.num_free_pages()
                est_unheld_phys = max(0, avail_phys - pot_held_phys)
                shortfall_phys = max(0, need_phys - est_unheld_phys)
                if shortfall_phys <= 0:
                    return
                tree_cache.evict(
                    EvictParams(num_tokens=shortfall_phys * full_alloc.page_size)
                )
                after_pot_held = fence.potential_held_physical_pages(full_alloc)
                after_unheld_phys = max(
                    0, full_alloc._page_store.num_free_pages() - after_pot_held
                )
                if after_unheld_phys <= est_unheld_phys:
                    return
            return

        def _shortfalls() -> tuple[int, int, int, int]:
            full_unheld = 0
            full_short = 0
            if full_tokens > 0 and isinstance(
                full_alloc, TpuPagedTokenToKVPoolAllocator
            ):
                pot_held_tokens = (
                    fence.potential_held_pages(full_alloc) * full_alloc.page_size
                )
                if pot_held_tokens > 0:
                    full_unheld = max(0, full_alloc.available_size() - pot_held_tokens)
                    full_short = max(0, full_tokens - full_unheld)

            swa_unheld = 0
            swa_short = 0
            if swa_tokens > 0 and isinstance(swa_alloc, TpuPagedTokenToKVPoolAllocator):
                pot_held_tokens = (
                    fence.potential_held_pages(swa_alloc) * swa_alloc.page_size
                )
                if pot_held_tokens > 0:
                    swa_unheld = max(0, swa_alloc.available_size() - pot_held_tokens)
                    swa_short = max(0, swa_tokens - swa_unheld)

            return full_unheld, full_short, swa_unheld, swa_short

        for _ in range(_MAX_PRE_EVICT_PASSES):
            full_unheld, full_shortfall, swa_unheld, swa_shortfall = _shortfalls()
            if full_shortfall <= 0 and swa_shortfall <= 0:
                return
            window_shortfalls: dict[str, int] = {}
            if swa_shortfall > 0:
                window_shortfalls[BaseSWAKVPool.WINDOW_SUB_POOL] = swa_shortfall
            tree_cache.evict(
                EvictParams(
                    num_tokens=full_shortfall,
                    window_num_tokens=window_shortfalls,
                )
            )
            after_full_unheld, _, after_swa_unheld, _ = _shortfalls()
            full_progressed = full_shortfall > 0 and after_full_unheld > full_unheld
            swa_progressed = swa_shortfall > 0 and after_swa_unheld > swa_unheld
            if not (full_progressed or swa_progressed):
                return

    def reset(self):
        # Drain outstanding DMAs before the base clears the ack queues and the
        # cache frees pages: a page the engine is still copying must not return to
        # a free list mid-DMA.
        self.flush_deferred_writes()
        for ack in list(self.ack_write_queue) + list(self.ack_load_queue):
            ack.finish_event.synchronize()
        self.layer_done_counter.reset()
        super().reset()

    # ----- index handling -----------------------------------------------------

    def move_indices(self, host_indices, device_indices):
        # Engines address whole pages; the token->page conversion happens in
        # each host pool. Keep index tensors as-is: no stream moves, no
        # host/device relocation.
        return host_indices, device_indices

    def load(
        self,
        host_indices: torch.Tensor,
        priority: Optional[int] = None,
        node_id: int = -1,
        extra_pools: Optional[list[PoolTransfer]] = None,
        *,
        device_indices: Optional[torch.Tensor] = None,
        anchor_indices: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        assert_not_forward_write_target(self.mem_pool_device_allocator)
        self._pre_evict_unheld_for_load(
            full_tokens=host_indices.numel() if device_indices is None else 0,
            extra_pools=extra_pools,
        )
        full_allocator = getattr(
            self.mem_pool_device_allocator,
            "full_attn_allocator",
            self.mem_pool_device_allocator,
        )
        allocated_indices = None
        if (
            device_indices is None
            and type(full_allocator)
            in (TpuPagedTokenToKVPoolAllocator, _SharedPagesAllocator)
            and (host_indices.numel() == 0 or self.kv_storage is None)
        ):
            # Use core's preallocated-destination interface. DMA and derived
            # sidecars consume these CPU indices without an upload/readback.
            if host_indices.numel() == 0:
                device_indices = torch.empty((0,), dtype=torch.int64, device="cpu")
            else:
                allocated_indices = full_allocator.alloc(
                    len(host_indices), return_host=True
                )
                if allocated_indices is None:
                    return None
                device_indices = allocated_indices

        loaded_indices = None
        try:
            loaded_indices = super().load(
                host_indices=host_indices,
                priority=priority,
                node_id=node_id,
                extra_pools=extra_pools,
                device_indices=device_indices,
                anchor_indices=anchor_indices,
            )
        finally:
            # Core treats supplied destinations as caller-owned, so it leaves
            # their rollback to us. Never free indices supplied by our caller.
            if loaded_indices is None and allocated_indices is not None:
                full_allocator.free(allocated_indices)
        if loaded_indices is None:
            return None
        # Keep every index tensor host-resident (node.value / prefix_indices
        # stay on CPU under the host-resident req_to_token). The tree-owned
        # PoolTransfer objects were populated in place by
        # _resolve_pool_transfers_allocation, so their device indices are
        # rewritten in place too — the SWA component's commit slices these
        # same tensors.
        device_indices = loaded_indices.cpu()
        queued = self.load_queue[-1]
        queued.device_indices = device_indices
        for transfer in queued.pool_transfers or []:
            if transfer.device_indices is not None:
                transfer.device_indices = transfer.device_indices.cpu()
        return device_indices

    # ----- unified shared-host reclaim ----------------------------------------

    @staticmethod
    def _bytes_to_aligned_tokens(pool: Any, byte_count: int) -> int:
        raw_tokens = (byte_count + pool.size_per_token - 1) // pool.size_per_token
        return (raw_tokens + pool.page_size - 1) // pool.page_size * pool.page_size

    def _alloc_shared_host_requests_with_reclaim(
        self, requests: list[tuple[PoolName, int]]
    ) -> Optional[list[torch.Tensor]]:
        from sglang_tpu.kv_pool_host import _SharedUnifiedDMAHostState

        entries = [self.mem_pool_host.entry_map[name] for name, _ in requests]
        domain = entries[0].host_pool.shared_allocation_domain
        if not isinstance(domain, _SharedUnifiedDMAHostState):
            return super()._alloc_shared_host_requests_with_reclaim(requests)
        if any(
            entry.host_pool.shared_allocation_domain is not domain for entry in entries
        ):
            raise ValueError("Host pools do not share one allocation domain.")
        domain_requests = [
            (entry.host_pool.pool_label, need_size)
            for entry, (_, need_size) in zip(entries, requests, strict=True)
        ]

        allocated = domain.alloc_many(domain_requests)
        if allocated is not None:
            return allocated

        pools = [entry.host_pool for entry in entries]
        requested_bytes = sum(
            need_size * pool.size_per_token
            for pool, (_, need_size) in zip(pools, requests, strict=True)
        )
        requested_names = list(dict.fromkeys(name for name, _ in reversed(requests)))
        candidates = [self.mem_pool_host.entry_map[name] for name in requested_names]
        candidates.extend(
            entry
            for entry in self.mem_pool_host.entries
            if entry.name not in requested_names
            and uses_shared_host_layout(entry.host_pool)
            and entry.host_pool.shared_allocation_domain is domain
        )
        candidates.sort(
            key=lambda entry: domain.sides[entry.host_pool.pool_label].reclaim_priority
        )

        total_bytes = domain.total_bytes()
        capped_entries = [
            (entry, int(side.max_share * total_bytes))
            for entry in candidates
            if entry.host_evict_fn is not None
            and (side := domain.sides[entry.host_pool.pool_label]).max_share is not None
        ]

        while True:
            made_progress = False
            for entry, cap_bytes in capped_entries:
                pool = entry.host_pool
                excess_bytes = domain.used_bytes(pool.pool_label) - cap_bytes
                if excess_bytes <= 0:
                    continue
                shortfall_bytes = min(
                    excess_bytes,
                    max(
                        pool.page_size * pool.size_per_token,
                        requested_bytes - domain.free_bytes(),
                    ),
                )
                tokens = self._bytes_to_aligned_tokens(pool, shortfall_bytes)
                if entry.host_evict_fn(tokens) <= 0:
                    continue
                made_progress = True
                allocated = domain.alloc_many(domain_requests)
                if allocated is not None:
                    return allocated
            for entry in candidates:
                if entry.host_evict_fn is None:
                    continue
                pool = entry.host_pool
                shortfall_bytes = max(
                    pool.page_size * pool.size_per_token,
                    requested_bytes - domain.free_bytes(),
                )
                tokens = self._bytes_to_aligned_tokens(pool, shortfall_bytes)
                if entry.host_evict_fn(tokens) <= 0:
                    continue
                made_progress = True
                allocated = domain.alloc_many(domain_requests)
                if allocated is not None:
                    return allocated
            if not made_progress:
                return None

    # ----- transfers ----------------------------------------------------------

    def _issue_pool_dmas(self, op: CacheOperation, load: bool) -> List[TransferEvent]:
        """One all-layer engine copy per pool entry of the merged operation.

        The ``HostPoolGroup`` transfer methods discard the returned
        future-events, so the child host pools are driven directly.
        """
        anchor = self.mem_pool_host.anchor_entry
        events = []
        if load:
            events.append(
                anchor.host_pool.load_all_layer(
                    anchor.device_pool, op.host_indices, op.device_indices
                )
            )
        else:
            events.append(
                anchor.host_pool.backup_from_device_all_layer(
                    anchor.device_pool,
                    op.host_indices,
                    op.device_indices,
                    self.io_backend,
                )
            )
        for transfer in op.pool_transfers or []:
            entry = self.mem_pool_host.entry_map.get(transfer.name)
            if entry is None or entry is anchor:
                continue
            if load:
                events.append(
                    entry.host_pool.load_all_layer(
                        entry.device_pool,
                        transfer.host_indices,
                        transfer.device_indices,
                    )
                )
            else:
                events.append(
                    entry.host_pool.backup_from_device_all_layer(
                        entry.device_pool,
                        transfer.host_indices,
                        transfer.device_indices,
                        self.io_backend,
                    )
                )
        return events

    def start_writing(self) -> None:
        if not self.write_queue:
            return
        op = CacheOperation.merge_ops(self.write_queue)
        self.write_queue.clear()

        def issue() -> CombinedFutureEvent:
            return CombinedFutureEvent(self._issue_pool_dmas(op, load=False))

        if self.kv_free_fence is not None:
            finish_event = deferred_dma_read(self.kv_free_fence, issue)
        elif self._defer_writes:
            finish_event = _DeferredWriteEvent(issue)
            if self._pending_writes is None:
                self._pending_writes = deque()
            self._pending_writes.append(finish_event)
        else:
            finish_event = issue()
        self.ack_write_queue.append(
            HiCacheAck(
                start_event=NOOP_EVENT,
                finish_event=finish_event,
                node_ids=op.node_ids,
                num_tokens=len(op.device_indices),
                num_tokens_by_pool=self._num_tokens_by_pool(op),
                num_bytes=self._transfer_num_bytes(op),
            )
        )

    @staticmethod
    def _indices_to_page_ids(
        host_pool: Any, device_indices: Optional[torch.Tensor]
    ) -> Optional[frozenset[int]]:
        """Extract device page IDs written by one host-pool H2D transfer.

        Returns ``None`` if indices are absent/non-CPU or ``page_size`` is
        unavailable so callers fall back to an unscoped conservative wait
        without performing any device-to-host read.
        """
        if device_indices is None:
            return None
        if device_indices.numel() == 0:
            return frozenset()
        if device_indices.device.type != "cpu":
            return None
        page_size = int(getattr(host_pool, "page_size", 0) or 0)
        if page_size <= 0:
            return None
        pages = (device_indices[::page_size] // page_size).tolist()
        translator = getattr(host_pool, "_device_page_translator", None)
        if translator is not None:
            pages = translator(pages)
        return frozenset(int(p) for p in pages if int(p) > 0)

    def _extract_load_page_ids(self, op: CacheOperation) -> Optional[PageIdsByPool]:
        """Collect per-pool destination KV page IDs for an H2D ``CacheOperation``.

        Returns ``None`` if any transfer targets a non-KV-page pool (such as
        Mamba recurrent state) or lacks host-resident indices, forcing an
        unscoped wait on ``BatchGateCounter``.
        """
        mem_pool_host = getattr(self, "mem_pool_host", None)
        if mem_pool_host is None:
            return None
        anchor = mem_pool_host.anchor_entry
        if anchor.name not in _KV_PAGE_POOLS:
            return None
        anchor_pages = self._indices_to_page_ids(anchor.host_pool, op.device_indices)
        if anchor_pages is None:
            return None
        pages_by_pool: dict[PoolName, set[int]] = {anchor.name: set(anchor_pages)}
        for transfer in op.pool_transfers or ():
            entry = mem_pool_host.entry_map.get(transfer.name)
            if entry is None or entry is anchor:
                continue
            if transfer.name not in _KV_PAGE_POOLS:
                return None
            pool_pages = self._indices_to_page_ids(
                entry.host_pool, transfer.device_indices
            )
            if pool_pages is None:
                return None
            pages_by_pool.setdefault(transfer.name, set()).update(pool_pages)
        return {name: frozenset(pids) for name, pids in pages_by_pool.items()}

    def start_loading(self) -> int:
        if not self.load_queue:
            return -1
        producer_id = self.layer_done_counter.update_producer()
        op = CacheOperation.merge_ops(self.load_queue)
        self.load_queue.clear()
        # A request that finished one step ago may still be writing its freed
        # state slot in the in-flight forward, and that slot can be this load's target.
        if self.kv_free_fence is not None and any(
            t.name in _STATE_SLOT_POOLS for t in op.pool_transfers or ()
        ):
            self.kv_free_fence.wait_for_in_flight()

        # All pools' H2d; each future-event comes back before its DMA lands.
        # The consuming forward's CompiledForwardShim wait() polls the combined
        # event through the whole-batch gate (poll-only; never Await), so the
        # DMAs overlap whatever the scheduler runs before that forward.
        finish_event = CombinedFutureEvent(self._issue_pool_dmas(op, load=True))
        self.layer_done_counter.set_event(producer_id, finish_event)
        if isinstance(self.layer_done_counter, BatchGateCounter):
            self.layer_done_counter.record_in_flight(
                finish_event,
                page_ids_by_pool=self._extract_load_page_ids(op),
            )
        self.ack_load_queue.append(
            HiCacheAck(
                start_event=NOOP_EVENT,
                finish_event=finish_event,
                node_ids=op.node_ids,
                num_tokens=len(op.device_indices),
                num_tokens_by_pool=self._num_tokens_by_pool(op),
                num_bytes=self._transfer_num_bytes(op),
            )
        )
        return producer_id

    def is_load_back_event_done(
        self, consumer_index: int, all_reduce: Callable[[torch.Tensor, Any], None]
    ) -> bool:
        """Return True once the load-back in ``consumer_index`` landed on all ranks.

        The controller-level counterpart of the cache's
        ``is_load_back_event_done``: it only answers the question and has no
        side effects. The cache runs ``loading_check`` after a True answer.

        Each ``BatchDoneCounter`` slot holds the load's combined future-event
        itself, or ``None`` before the slot's first load. An engine copy can
        finish at different times on different ranks, while the cache's
        ``loading_check`` issues collectives. ``all_reduce`` combines the local
        results over the cache's rank groups, so every rank makes the same
        decision and enters those collectives together.
        """
        if consumer_index < 0:
            return True
        event = self.layer_done_counter.events[consumer_index]
        done = torch.tensor(
            int(event is None or event.query()), dtype=torch.int, device="cpu"
        )
        all_reduce(done, torch.distributed.ReduceOp.MIN)
        return bool(done.item())
