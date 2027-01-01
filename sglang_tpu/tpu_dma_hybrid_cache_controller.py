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
import weakref
from typing import Any, Callable, List, Optional

import torch

from sglang.srt.managers.cache_controller import BatchDoneCounter, HiCacheAck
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
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator, host_alloc_indices
from sglang_tpu.kv_free_fence import (
    KVFreeFence,
    assert_not_forward_write_target,
    deferred_dma_read,
)
from sglang_tpu.shared_slice import SharedSliceStorageGuard
from sglang_tpu.tpu_dma_hicache import NOOP_EVENT, CombinedFutureEvent, TransferEvent
from sglang_tpu.unified_kv_pool import _SharedPagesAllocator

logger = logging.getLogger(__name__)

# Pools indexed by KV allocator pages, which the KV free fence keeps from loads
# while a forward may still write them.
_KV_PAGE_POOLS = frozenset(
    (PoolName.KV, PoolName.SWA, PoolName.DRAFT, PoolName.DRAFT_SWA)
)
# Recurrent-state slots: the fence does not hold freed slots, so a load into one
# waits for the in-flight forwards when a target slot may still be written
# (see start_loading).
_STATE_SLOT_POOLS = frozenset((PoolName.MAMBA,))


def _check_kv_page_pool(name: PoolName) -> None:
    if name not in _KV_PAGE_POOLS | _STATE_SLOT_POOLS:
        raise NotImplementedError(
            f"The TPU hybrid HiCache path does not offload the {name.value} pool."
        )


class BatchGateCounter(BatchDoneCounter):
    """BatchDoneCounter plus the per-layer ``wait_until`` that recurrent-state
    accessors call once the counter is registered on the req-to-token pool."""

    def wait_until(self, threshold: int) -> None:
        # The whole batch lands at once; the TPU backends read state without it.
        del threshold
        # CompiledForwardShim waited before the graph; branching here guards it.
        if torch.compiler.is_compiling():
            return
        self.wait()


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
        fence = self._controller.kv_free_fence
        if fence is not None and fence._host_write_owners:
            for transfer in transfers:
                if (
                    transfer.host_indices is not None
                    and transfer.host_indices.numel() > 0
                    and TpuDMAHybridCacheController._is_tracked_dma_host_pool(
                        transfer.host_pool
                    )
                ):
                    fence.wait_pending_host_writes(
                        id(transfer.host_pool),
                        transfer.host_pool._to_page_ids(transfer.host_indices),
                    )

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


class TpuDMAHybridCacheController(SharedSliceStorageGuard, HybridCacheController):
    """Hybrid (multi-pool) HiCache controller whose transfers go through a
    TPU DMA backend, one all-layer call per pool entry."""

    # Set by the scheduler for the tree's controller; see fence_hicache_backups.
    kv_free_fence: Optional[KVFreeFence] = None
    # This engine's end of the prefill DRAM offload's extension to decode
    # DRAM, set once the P/D manager exists; None without it. See
    # disaggregation/decode_dram_offload/dram_offload_hooks.py.
    decode_dram_extension: Optional[Any] = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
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
        # Footprints for in-flight write-through acks (id(ack) -> footprint or
        # None when an untracked pool/translator requires synchronous ack wait).
        self._ack_write_footprints: dict[int, Optional[tuple]] = {}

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

    def reset(self):
        # Drain outstanding DMAs before the base clears the ack queues and the
        # cache frees pages: a page the engine is still copying must not return to
        # a free list mid-DMA.
        self.drain_deferred_write_acks()
        self._ack_write_footprints.clear()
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
            # The .cpu() reads below would wait for the forward in flight;
            # host-built indices skip the round trip for any remaining allocs.
            with host_alloc_indices():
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

    def _resolve_tracked_kv_allocator(
        self, pool_name: PoolName
    ) -> Optional[TpuPagedTokenToKVPoolAllocator]:
        """Return the concrete ``TpuPagedTokenToKVPoolAllocator`` for
        ``pool_name`` if it is attached to ``self.kv_free_fence``, else None."""
        fence = self.kv_free_fence
        if fence is None:
            return None
        if pool_name == PoolName.KV:
            alloc = getattr(
                self.mem_pool_device_allocator,
                "full_attn_allocator",
                self.mem_pool_device_allocator,
            )
        elif pool_name == PoolName.SWA:
            alloc = getattr(
                self.mem_pool_device_allocator, "swa_attn_allocator", None
            )
        else:
            return None
        if (
            type(alloc) is TpuPagedTokenToKVPoolAllocator
            and alloc.kv_free_fence is fence
        ):
            return alloc
        return None

    @staticmethod
    def _is_tracked_dma_host_pool(host_pool: Any) -> bool:
        from sglang_tpu.kv_pool_host import TpuDMAHostKVPool

        return (
            isinstance(host_pool, TpuDMAHostKVPool)
            and host_pool._host_page_translator is None
            and host_pool._device_page_translator is None
            and getattr(host_pool, "shared_allocation_domain", None) is None
        )

    def _extract_write_footprint(self, op: CacheOperation) -> Optional[tuple]:
        """Extract exact device/host page/slot sets for a merged write-through
        op so it can retire asynchronously behind ``KVFreeFence`` hazard
        guards. Returns None when any pool uses an untracked allocator or
        translator (falling back conservatively to synchronous ack waits)."""
        fence = self.kv_free_fence
        if fence is None or self.decode_dram_extension is not None:
            return None

        dev_kv_pages_by_alloc: dict[int, set[int]] = {}
        dev_mamba_slots: set[int] = set()
        host_pages_by_pool: dict[int, set[int]] = {}

        anchor = self.mem_pool_host.anchor_entry
        if op.device_indices.numel() > 0 or op.host_indices.numel() > 0:
            if not self._is_tracked_dma_host_pool(anchor.host_pool):
                return None
            kv_alloc = self._resolve_tracked_kv_allocator(anchor.name)
            if kv_alloc is None or kv_alloc.page_size != anchor.host_pool.page_size:
                return None
            if op.device_indices.numel() > 0:
                dev_kv_pages_by_alloc.setdefault(id(kv_alloc), set()).update(
                    anchor.host_pool._to_page_ids(op.device_indices)
                )
            if op.host_indices.numel() > 0:
                host_pages_by_pool.setdefault(id(anchor.host_pool), set()).update(
                    anchor.host_pool._to_page_ids(op.host_indices)
                )

        for transfer in op.pool_transfers or ():
            entry = self.mem_pool_host.entry_map.get(transfer.name)
            if entry is None or entry is anchor:
                continue
            has_dev = (
                transfer.device_indices is not None
                and transfer.device_indices.numel() > 0
            )
            has_host = (
                transfer.host_indices is not None
                and transfer.host_indices.numel() > 0
            )
            if not has_dev and not has_host:
                continue
            if not self._is_tracked_dma_host_pool(entry.host_pool):
                return None
            if entry.name == PoolName.MAMBA:
                if not fence._state_slots_stamped:
                    return None
                if has_dev:
                    dev_mamba_slots.update(
                        transfer.device_indices.reshape(-1).tolist()
                    )
                if has_host:
                    host_pages_by_pool.setdefault(id(entry.host_pool), set()).update(
                        entry.host_pool._to_page_ids(transfer.host_indices)
                    )
            else:
                kv_alloc = self._resolve_tracked_kv_allocator(entry.name)
                if kv_alloc is None or kv_alloc.page_size != entry.host_pool.page_size:
                    return None
                if has_dev:
                    dev_kv_pages_by_alloc.setdefault(id(kv_alloc), set()).update(
                        entry.host_pool._to_page_ids(transfer.device_indices)
                    )
                if has_host:
                    host_pages_by_pool.setdefault(id(entry.host_pool), set()).update(
                        entry.host_pool._to_page_ids(transfer.host_indices)
                    )

        return (
            {k: frozenset(v) for k, v in dev_kv_pages_by_alloc.items() if v},
            frozenset(dev_mamba_slots),
            {k: frozenset(v) for k, v in host_pages_by_pool.items() if v},
        )

    def _wait_pending_host_writes_for_op(self, op: CacheOperation) -> None:
        """Ensure no retired write-through backup is still writing any host
        page that ``op`` is about to read (H2D load) or overwrite (new D2H)."""
        fence = self.kv_free_fence
        if fence is None or not fence._host_write_owners:
            return
        anchor = self.mem_pool_host.anchor_entry
        if op.host_indices is not None and op.host_indices.numel() > 0:
            if self._is_tracked_dma_host_pool(anchor.host_pool):
                fence.wait_pending_host_writes(
                    id(anchor.host_pool),
                    anchor.host_pool._to_page_ids(op.host_indices),
                )
        for transfer in op.pool_transfers or ():
            entry = self.mem_pool_host.entry_map.get(transfer.name)
            if entry is None or entry is anchor:
                continue
            if transfer.host_indices is None or transfer.host_indices.numel() == 0:
                continue
            if self._is_tracked_dma_host_pool(entry.host_pool):
                fence.wait_pending_host_writes(
                    id(entry.host_pool),
                    entry.host_pool._to_page_ids(transfer.host_indices),
                )

    def _prune_stale_write_footprints(self) -> None:
        if len(self._ack_write_footprints) <= len(self.ack_write_queue):
            return
        live_ids = {id(a) for a in self.ack_write_queue}
        for ack_id in list(self._ack_write_footprints):
            if ack_id not in live_ids:
                del self._ack_write_footprints[ack_id]

    def retire_write_ack_async(self, ack: HiCacheAck) -> bool:
        """Retire a write-through ack without blocking when all its pools are
        covered by ``KVFreeFence`` hazard guards. Returns False if the caller
        must fall back to synchronous ``ack.finish_event.synchronize()``."""
        footprint = self._ack_write_footprints.pop(id(ack), None)
        fence = self.kv_free_fence
        if ack.finish_event.query():
            if fence is not None:
                fence.prune_deferred_writes()
            return True
        if (
            footprint is None
            or fence is None
            or self.decode_dram_extension is not None
        ):
            return False
        dev_kv_pages_by_alloc, dev_mamba_slots, host_pages_by_pool = footprint
        fence.register_deferred_write(
            ack.finish_event,
            dev_kv_pages_by_alloc=dev_kv_pages_by_alloc,
            dev_mamba_slots=dev_mamba_slots,
            host_pages_by_pool=host_pages_by_pool,
        )
        return True

    def prune_deferred_write_acks(self) -> None:
        self._prune_stale_write_footprints()
        if self.kv_free_fence is not None:
            self.kv_free_fence.prune_deferred_writes()

    def drain_deferred_write_acks(self) -> None:
        self._prune_stale_write_footprints()
        if self.kv_free_fence is not None:
            self.kv_free_fence.drain_deferred_writes()

    def start_writing(self) -> None:
        if not self.write_queue:
            return
        op = CacheOperation.merge_ops(self.write_queue)
        self.write_queue.clear()

        self._wait_pending_host_writes_for_op(op)
        footprint = self._extract_write_footprint(op)

        finish_event = deferred_dma_read(
            self.kv_free_fence,
            lambda: CombinedFutureEvent(self._issue_pool_dmas(op, load=False)),
        )
        ack = HiCacheAck(
            start_event=NOOP_EVENT,
            finish_event=finish_event,
            node_ids=op.node_ids,
            num_tokens=len(op.device_indices),
            num_tokens_by_pool=self._num_tokens_by_pool(op),
            num_bytes=self._transfer_num_bytes(op),
        )
        self.ack_write_queue.append(ack)
        self._ack_write_footprints[id(ack)] = footprint
        self._prune_stale_write_footprints()

    def start_loading(self) -> int:
        if not self.load_queue:
            return -1
        producer_id = self.layer_done_counter.update_producer()
        op = CacheOperation.merge_ops(self.load_queue)
        self.load_queue.clear()
        self._wait_pending_host_writes_for_op(op)
        # A request that finished one step ago may still be writing its freed
        # state slot in the in-flight forward, and that slot can be this load's
        # target. The fence stamps every freed state slot with the forward that
        # may still write it; wait only when a target slot carries a stamp of a
        # forward that has not finished. Slots come back FIFO, so with free
        # slots to spare a target was almost always freed long ago.
        if self.kv_free_fence is not None:
            state_slot_targets = [
                t.device_indices
                for t in op.pool_transfers or ()
                if t.name in _STATE_SLOT_POOLS
            ]
            if (
                state_slot_targets
                and self.kv_free_fence.state_slot_load_needs_sync(state_slot_targets)
            ):
                self.kv_free_fence.wait_for_in_flight()

        # All pools' H2d; each future-event comes back before its DMA lands.
        # The consuming forward's CompiledForwardShim wait() polls the combined
        # event through the whole-batch gate (poll-only; never Await), so the
        # DMAs overlap whatever the scheduler runs before that forward.
        finish_event = CombinedFutureEvent(self._issue_pool_dmas(op, load=True))
        self.layer_done_counter.set_event(producer_id, finish_event)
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
