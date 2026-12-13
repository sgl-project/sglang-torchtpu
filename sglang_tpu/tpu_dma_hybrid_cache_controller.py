"""Coordinate TPU DMA and GCS restores for FULL and SWA pages.

For hybrid sliding-window models, the unified cache groups two host pools
in a ``HostPoolGroup``. The full-attention pool (``PoolName.KV``) anchors
the group. The sliding-window pool (``PoolName.SWA``) has its own page IDs.
Each ``TpuDMAHostKVPool`` mirrors its device pool and uses a separate
``TpuDMAKVTransfer`` engine to copy all its layers in one call.

The controller batches queued transfers and publishes acknowledgements.
Indices stay on the host. The forward pass waits for one DMA event that
covers every pool in the batch. With GCS, the controller also checks page
availability while requests wait and schedules restores into host memory.
"""

from __future__ import annotations

import logging
import time
from functools import cached_property
from typing import Any, Callable, Optional

import torch
from typing_extensions import override

from sglang.srt.managers.cache_controller import (
    BatchDoneCounter,
    CacheOperation,
    HiCacheAck,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.l2_transfer import TransferCompletion
from sglang.srt.mem_cache.pool_host.base import uses_shared_host_layout
from sglang_tpu.hicache.dma_transfer import TpuDMATransferEngine
from sglang_tpu.hicache.gcs.backend import HiCacheGCS
from sglang_tpu.hicache.gcs.restore import GcsPrefetchOperation, GcsRestore
from sglang_tpu.hicache.restore_scheduler import RestoreScheduler
from sglang_tpu.kv_free_fence import KVFreeFence, assert_not_forward_write_target

logger = logging.getLogger(__name__)

# Pools indexed by KV allocator pages, which the KV free fence keeps from loads
# while a forward may still write them.
_KV_PAGE_POOLS = frozenset(
    (PoolName.KV, PoolName.SWA, PoolName.DRAFT, PoolName.DRAFT_SWA)
)


def _check_kv_page_pool(name: PoolName) -> None:
    if name not in _KV_PAGE_POOLS and name != PoolName.MAMBA:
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

    @cached_property
    def _dma_engine(self) -> TpuDMATransferEngine:
        return TpuDMATransferEngine(self.mem_pool_host, self.io_backend)

    def _transfer_ack(
        self, op: CacheOperation, completion: TransferCompletion
    ) -> HiCacheAck:
        return HiCacheAck(
            start_event=completion.start_event,
            finish_event=completion.finish_event,
            node_ids=op.node_ids,
            num_tokens=len(op.device_indices),
            timing_enabled=completion.timing_enabled,
            num_tokens_by_pool=self._num_tokens_by_pool(op),
            num_bytes=self._transfer_num_bytes(op),
        )

    def start_writing(self) -> None:
        if not self.write_queue:
            return
        op = CacheOperation.merge_ops(self.write_queue)
        self.write_queue.clear()
        completion = self._dma_engine.submit_device_to_host(op, self.kv_free_fence)
        self.ack_write_queue.append(self._transfer_ack(op, completion))

    def start_loading(self) -> int:
        if not self.load_queue:
            return -1
        producer_id = self.layer_done_counter.update_producer()
        op = CacheOperation.merge_ops(self.load_queue)
        self.load_queue.clear()
        completion = self._dma_engine.submit_host_to_device(op, self.kv_free_fence)
        self.layer_done_counter.set_event(producer_id, completion.finish_event)
        self.ack_load_queue.append(self._transfer_ack(op, completion))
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

    # ----- storage restores --------------------------------------------------

    @override
    def attach_storage_backend(self, *args, **kwargs):
        # Upstream starts workers before registering sidecars. Only roll back
        # workers started by this call, never a previously attached backend.
        was_enabled = self.enable_storage
        try:
            return super().attach_storage_backend(*args, **kwargs)
        except Exception:
            if not was_enabled and self.enable_storage:
                try:
                    self.detach_storage_backend()
                except Exception:
                    logger.exception(
                        "Failed to detach storage after pool registration failed"
                    )
            raise

    @override
    def prefetch(
        self,
        handle: CacheRequestHandle,
        new_input_tokens: list[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[list[str]] = None,
        extra_pools: Optional[list[PoolTransfer]] = None,
        assume_stored: bool = False,
    ) -> PrefetchOperation:
        if (
            not extra_pools
            or assume_stored
            or not isinstance(self.storage_backend, HiCacheGCS)
        ):
            return super().prefetch(
                handle,
                new_input_tokens,
                last_hash,
                prefix_keys,
                extra_pools,
                assume_stored,
            )
        operation = GcsPrefetchOperation(
            handle, new_input_tokens, last_hash, prefix_keys, extra_pools
        )
        operation.start_exists_check(self.storage_backend, self.page_size)
        self.prefetch_queue.put(operation)
        return operation

    @override
    def _storage_hit_query(self, operation) -> tuple[list[str], int]:
        if isinstance(operation, GcsPrefetchOperation):
            return operation.storage_hit_query(self.storage_backend, self.page_size)
        return super()._storage_hit_query(operation)

    @override
    def _start_storage_worker_threads(self) -> None:
        self._restore_scheduler = None
        if isinstance(self.storage_backend, HiCacheGCS):
            self._restore_scheduler = RestoreScheduler.configure_queues(
                self, self.storage_backend
            )
        super()._start_storage_worker_threads()

    @override
    def prefetch_io_aux_func(self):
        if self._restore_scheduler is None:
            return super().prefetch_io_aux_func()
        self._restore_scheduler.run(self.prefetch_buffer, self._io_thread_should_run)

    @override
    def _reduce_prefetch_ack(self, ack) -> None:
        super()._reduce_prefetch_ack(ack)
        # The completion ack follows all FULL and sidecar reductions in FIFO order.
        if ack.completed_req:
            backend = self.storage_backend
            if isinstance(backend, HiCacheGCS) and backend.metrics is not None:
                backend.metrics.restore_duration.observe(
                    time.monotonic() - ack.operation.start_time
                )

    @override
    def _page_transfer_with_stable_layout(self, operation: PrefetchOperation) -> None:
        if isinstance(self.storage_backend, HiCacheGCS):
            if GcsRestore(self, operation).try_restore():
                return
        super()._page_transfer_with_stable_layout(operation)
