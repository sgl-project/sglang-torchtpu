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

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Callable, List, Optional

import torch

from sglang.srt.managers.cache_controller import (
    BatchDoneCounter,
    HiCacheAck,
    HiCacheController,
)
from sglang.srt.mem_cache.hicache_storage import (
    STORAGE_BATCH_SIZE,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    CacheOperation,
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.pool_host.base import uses_shared_host_layout
from sglang_tpu.hicache.gcs.storage_backend import HiCacheGCS
from sglang_tpu.kv_free_fence import (
    KVFreeFence,
    assert_not_forward_write_target,
    deferred_dma_read,
)
from sglang_tpu.tpu_dma_hicache import NOOP_EVENT, CombinedFutureEvent, TransferEvent

logger = logging.getLogger(__name__)

# Reader threads of the chunked GCS read; the native client's shared read budget, not this
# count, bounds the reads in flight. Measured only at 4 threads x 32 pages.
# Pages per chunk of the FULL read: a finished chunk is copied into the host pool while
# later chunks are read. Measured at 32.
GCS_READ_PIPELINE_PAGES = 32
GCS_READ_PIPELINE_THREADS = 4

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


class TpuDMAHybridCacheController(HybridCacheController):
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

    def _page_transfer_with_stable_layout(self, operation: PrefetchOperation) -> None:
        backend = self.storage_backend
        if isinstance(backend, HiCacheGCS) and backend.gcs_overlap_swa_reads:
            transfer = self._speculative_swa_transfer(operation)
            if transfer is not None:
                # The worker fills detached pages, or this operation's own unpublished SWA pages when
                # read in place. Join before releasing the layout lease.
                with ThreadPoolExecutor(max_workers=1) as worker:
                    future = worker.submit(backend.stage_swa_read, transfer)
                    pages = HiCacheController._page_transfer(self, operation)
                # The sidecar read below asks the backend for this transfer and gets the staged one.
                backend.staged_swa = (transfer, future, operation.is_terminated)
                try:
                    self._page_transfer_sidecar(operation, pages)
                finally:
                    backend.staged_swa = None
                return
        super()._page_transfer_with_stable_layout(operation)

    def _page_backup_with_stable_layout(self, operation):
        super()._page_backup_with_stable_layout(operation)
        if not isinstance(self.storage_backend, HiCacheGCS):
            return
        # Core counts the FULL pages alone. A node end whose SWA window is not in the
        # bucket cannot be restored, so a page counts only if its window page is stored
        # too. The ack then reports the rest as failed instead of as backed up.
        stored = operation.pool_storage_result.extra_pool_hit_pages
        for transfer in operation.pool_transfers or []:
            if transfer.name == PoolName.SWA and transfer.keys:
                pages = len(operation.hash_value) - len(transfer.keys)
                pages += stored.get(transfer.name, 0)
                operation.completed_tokens = min(
                    operation.completed_tokens, pages * self.page_size
                )

    def attach_storage_backend(self, *args, **kwargs):
        was_attached = self.enable_storage
        try:
            super().attach_storage_backend(*args, **kwargs)
        except Exception:
            # A sidecar pool the backend rejects arrives after the storage workers started.
            if not was_attached and self.enable_storage:
                try:
                    self.detach_storage_backend()
                except Exception:
                    logger.exception("Detach after a failed storage attach failed.")
            raise

    def _generic_page_get(self, operation, hash_values, host_indices, extra_info=None):
        """Reads FULL pages in chunks, several at a time.

        Staged chunks overlap the host copy of a finished chunk with the reads of later ones
        (the copy holds the GIL, the native read does not). Chunks the backend can read in
        place need no copy; they still gain from four native batches running side by side.

        Returns the length of the leading run of pages that are valid in the host pool.
        A failed chunk stops the loop; chunks not yet started are cancelled and the running
        ones are joined before return, so no reader outlives its staging pages. Pages of
        later chunks may already hold data, but they are never counted.
        """
        chunk_pages = GCS_READ_PIPELINE_PAGES
        backend = self.storage_backend
        if not isinstance(backend, HiCacheGCS):
            return super()._generic_page_get(
                operation, hash_values, host_indices, extra_info
            )
        pool = self.storage_host_pool
        # Allocated here, on the long-lived IO thread, so its scratch slab is reused; reader
        # threads are new for every call. Unwritten pages cost no memory.
        staging = backend.staging_pages(pool, len(hash_values))

        def read_chunk(start, stop):
            """(per-page success flags, staged pages or None when read in place)"""
            flags = backend.batch_get_direct(
                pool,
                hash_values[start:stop],
                host_indices[start * self.page_size : stop * self.page_size],
            )
            if flags is not None:
                return flags, None
            pages = backend.batch_get(hash_values[start:stop], staging[start:stop])
            return [page is not None for page in pages], pages

        chunks = [
            (start, min(start + chunk_pages, len(hash_values)))
            for start in range(0, len(hash_values), chunk_pages)
        ]
        copied = 0
        readers = ThreadPoolExecutor(max_workers=GCS_READ_PIPELINE_THREADS)
        try:
            reads = [readers.submit(read_chunk, a, b) for a, b in chunks]
            for (start, _), read in zip(chunks, reads):
                flags, staged = read.result()
                for i, ok in enumerate(flags):
                    if not ok or operation.is_terminated():
                        if not ok:
                            logger.warning(
                                "Prefetch operation %s failed to retrieve page %s.",
                                operation.request_id,
                                hash_values[start + i],
                            )
                        return copied
                    if staged is not None:
                        pool.set_from_flat_data_page(
                            host_indices[(start + i) * self.page_size], staged[i]
                        )
                    copied += 1
            return copied
        finally:
            # Also on an exception: queued chunks must not keep reading.
            readers.shutdown(wait=True, cancel_futures=True)

    def _speculative_swa_transfer(self, operation: PrefetchOperation):
        max_full_pages = STORAGE_BATCH_SIZE
        transfers = operation.pool_transfers or []
        if (
            operation.is_terminated()
            or getattr(operation, "is_pp_broadcast", False)
            or operation.sidecar_hash_values is not None
            or not 0 < len(operation.hash_value) <= max_full_pages
            or len(transfers) != 1
        ):
            return None
        transfer = transfers[0]
        if (
            transfer.name != PoolName.SWA
            or transfer.indices_from_pool is not None
            or transfer.hit_policy != PoolHitPolicy.TRAILING_PAGES
            or not transfer.keys
        ):
            return None
        keys = operation.hash_value[-len(transfer.keys) :]
        pool = self.storage_backend.registered_pools[PoolName.SWA]
        bytes_per_token = getattr(pool, "size_per_token", 0)
        staging_bytes = len(keys) * pool.page_size * bytes_per_token
        if (
            transfer.host_indices is None
            or transfer.host_indices.device.type != "cpu"
            or transfer.host_indices.numel() != len(keys) * pool.page_size
            or not 0 < staging_bytes <= 64 * 1024 * 1024
        ):
            return None
        return replace(transfer, keys=keys)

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
    ) -> Optional[torch.Tensor]:
        assert_not_forward_write_target(self.mem_pool_device_allocator)
        device_indices = super().load(
            host_indices=host_indices,
            priority=priority,
            node_id=node_id,
            extra_pools=extra_pools,
        )
        if device_indices is None:
            return None
        # Keep every index tensor host-resident (node.value / prefix_indices
        # stay on CPU under the host-resident req_to_token). The tree-owned
        # PoolTransfer objects were populated in place by
        # _resolve_pool_transfers_allocation, so their device indices are
        # rewritten in place too — the SWA component's commit slices these
        # same tensors.
        device_indices = device_indices.cpu()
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

        finish_event = deferred_dma_read(
            self.kv_free_fence,
            lambda: CombinedFutureEvent(self._issue_pool_dmas(op, load=False)),
        )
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
