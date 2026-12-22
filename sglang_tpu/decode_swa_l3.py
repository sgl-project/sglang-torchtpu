"""Publish finished target-model pages from a TPU decode replica to shared L3."""

from __future__ import annotations

import secrets
import struct
import threading

import torch

from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
    DecodeKVCacheOffloadManager,
)
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _swa_layer_mappings,
    build_hybrid_swa_stack,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_memory, get_parallel, get_serving
from sglang_tpu.kv_free_fence import (
    fence_hicache_backups,
    synchronize_launched_dma_read,
)
from sglang_tpu.tpu_dma_hicache import tpu_dma_hicache_supports_storage

_PUBLICATION_ID = struct.Struct("<8H")


class TpuSwaDecodeOffloadManager(DecodeKVCacheOffloadManager):
    def bind_kv_free_fence(self, fence) -> None:
        fence_hicache_backups(self.cache_controller, fence)

    def _init_host_pools(self, storage_config):
        # This backend gets a single chance to publish at request finish.
        self.offload_stride = self.page_size
        pool = self.kv_cache
        memory = get_memory()
        parallel = get_parallel()
        if (
            not isinstance(pool, SWAKVPool)
            or pool.swa_req_ring_size is not None
            or pool.request_window is not None
            or self.token_to_kv_pool_allocator.hands_out_virtual_ids
            or parallel.pp_size != 1
            or not tpu_dma_hicache_supports_storage(memory.hicache_io_backend)
        ):
            raise ValueError(
                "TPU decode publication requires paged FULL and SWA target pools, PP1 and a DMA backend with host page access"
            )
        full_mapping, swa_mapping = _swa_layer_mappings(pool)
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            page_size=self.page_size,
            tp_cache_group=self.tp_group,
            attn_cp_cache_group=parallel.attn_cp_group.cpu_group,
            attn_tp_cache_group=parallel.attn_tp_group.cpu_group,
        )
        self.decode_host_mem_pool, self.cache_controller = build_hybrid_swa_stack(
            params=params,
            full_kv_pool=pool.full_kv_pool,
            swa_kv_pool=pool.swa_kv_pool,
            full_layer_mapping=full_mapping,
            swa_layer_mapping=swa_mapping,
            load_cache_event=threading.Event(),
            storage_backend=memory.hicache_storage_backend,
            model_name=get_serving().served_model_name,
            storage_backend_extra_config=storage_config,
        )

    def _prefill_offloaded_len(self, req):
        # A reader of this publication must be able to restore from the root.
        return 0

    def offload_kv_cache(self, req):
        if (
            req.skip_radix_cache_insert
            or not req.finished()
            or isinstance(req.finished_reason, FINISH_ABORT)
        ):
            return False
        row = req.kv.req_pool_idx
        rows = self.req_to_token_pool.req_to_token
        available = min(
            req.owned_kv_len(), len(req.origin_input_ids) + len(req.output_ids) - 1
        )
        if (
            row is None
            or not 0 <= row < rows.shape[0]
            or not req.output_ids
            or not self.page_size <= available <= rows.shape[1]
        ):
            # A peer may own enough rows for a whole page. Participate in the
            # same admission vote without reserving host memory.
            self._agree_publication(False, 0, 0)
            return False
        return super().offload_kv_cache(req)

    def _valid_pages(self, rows, capacity):
        # DMA consumes just the first row of each logical page. A hole, stale
        # row or repeated page must never be hidden by that conversion.
        if (
            rows.device.type != "cpu"
            or not rows.numel()
            or rows.numel() % self.page_size
        ):
            return False
        pages = rows.reshape(-1, self.page_size)
        starts = pages[:, 0]
        return (
            bool(
                (
                    (starts > 0) & (starts <= capacity) & (starts % self.page_size == 0)
                ).all()
            )
            and starts.unique().numel() == starts.numel()
            and torch.equal(
                pages, starts[:, None] + torch.arange(self.page_size, device="cpu")
            )
        )

    def _resolve_offload_transfers(self, full_indices):
        allocator = self.token_to_kv_pool_allocator
        if not self._valid_pages(full_indices, allocator.size_full):
            return full_indices, []
        swa = allocator.translate_loc_from_full_to_swa(full_indices)
        if swa.shape != full_indices.shape:
            return full_indices, []
        # Eviction recycles the old window rows. A trailing suffix can be
        # restored from the hashes of exactly those final pages.
        pages = swa.reshape(-1, self.page_size)
        absent = torch.where((pages <= 0).any(dim=1))[0]
        start = (int(absent[-1]) + 1) * self.page_size if absent.numel() else 0
        if not self._valid_pages(swa[start:], allocator.size_swa):
            return full_indices, []
        return full_indices, [
            PoolTransfer(
                name=PoolName.SWA,
                device_indices=swa[start:].to(torch.int64),
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        ]

    def _agree_publication(self, allocated: bool, full: int, swa: int) -> bytes | None:
        if self.tp_world_size == 1:
            return secrets.token_bytes(_PUBLICATION_ID.size) if allocated else None
        # The MIN vote carries rank zero's ID. All other ranks contribute
        # the largest unsigned 16-bit value to each limb.
        limbs = (
            _PUBLICATION_ID.unpack(secrets.token_bytes(_PUBLICATION_ID.size))
            if torch.distributed.get_rank(self.tp_group) == 0
            else (0xFFFF,) * 8
        )
        vote = torch.tensor(
            [int(allocated), full, -full, swa, -swa, *limbs],
            dtype=torch.int64,
            device="cpu",
        )
        torch.distributed.all_reduce(
            vote, op=torch.distributed.ReduceOp.MIN, group=self.tp_group
        )
        accepted, min_full, neg_full, min_swa, neg_swa, *agreed = vote.tolist()
        if not accepted or min_full != -neg_full or min_swa != -neg_swa:
            return None
        return _PUBLICATION_ID.pack(*agreed)

    def _write_pages(self, device_indices, ack_id, pool_transfers):
        cc = self.cache_controller
        allocation = (
            cc.allocate_host_transfers(device_indices, pool_transfers)
            if pool_transfers
            else None
        )
        swa_length = len(pool_transfers[0].device_indices) if pool_transfers else 0
        publication_id = self._agree_publication(
            allocation is not None, len(device_indices), swa_length
        )
        if publication_id is None:
            if allocation is not None:
                host, sides = allocation
                self.decode_host_mem_pool.release_transfers(sides)
                self.decode_host_mem_pool.free(host)
            return None
        host, sides = allocation
        cc.enqueue_host_write(device_indices, host, sides, ack_id)
        return host, publication_id

    def _ready_writes(self):
        # A queued read can still be waiting for an overlapping forward to launch.
        # Poll in order before entering the shared acknowledgement-count reduction.
        for i, ack in enumerate(self.cache_controller.ack_write_queue):
            if not ack.finish_event.query():
                return i
        return len(self.cache_controller.ack_write_queue)

    def drain_before_retraction(self):
        # KV pressure is checked before the next batch is formed. Pause drains
        # the previous result first. Both can wait for already launched writes.
        for ack in self.cache_controller.ack_write_queue:
            if not synchronize_launched_dma_read(ack.finish_event):
                break
        # The common MIN vote now covers completed DMA on every rank. Missing
        # acknowledgements or an unlaunched forward still fail the pending vote.
        super().drain_before_retraction()

    def release_host_resources(self):
        if self.ongoing_offload:
            raise RuntimeError(
                "Cannot destroy decode staging pools during a device-to-host copy"
            )
        self.cache_controller.detach_storage_backend()
        super().release_host_resources()
