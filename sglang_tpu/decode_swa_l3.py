"""Publish finished target-model pages from a TPU decode replica to shared L3."""

from __future__ import annotations

import threading

import torch

from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
    DecodeKVCacheOffloadManager,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _swa_layer_mappings,
    build_hybrid_swa_stack,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_memory, get_parallel, get_serving
from sglang_tpu.tpu_dma_hicache import tpu_dma_hicache_supports_storage


class TpuSwaDecodeOffloadManager(DecodeKVCacheOffloadManager):
    def bind_kv_free_fence(self, fence) -> None:
        from sglang_tpu.kv_free_fence import fence_hicache_backups

        fence_hicache_backups(self.cache_controller, fence)

    def _init_host_pools(self, storage_config):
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

    def offload_kv_cache(self, req):
        # While the request runs, sliding-window eviction may recycle its older rows.
        if not req.finished():
            return False
        return super().offload_kv_cache(req)

    def _resolve_offload_transfers(self, full_indices):
        # This controller reads the static SWA pool directly, using its own row IDs.
        swa = self.token_to_kv_pool_allocator.translate_loc_from_full_to_swa(
            full_indices
        )
        pages = swa.reshape(-1, self.page_size)
        absent = torch.where((pages <= 0).any(dim=1))[0]
        start = (int(absent[-1]) + 1) * self.page_size if absent.numel() else 0
        if start == len(swa):
            return full_indices, []
        return full_indices, [
            PoolTransfer(
                name=PoolName.SWA,
                device_indices=swa[start:].to(torch.int64),
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        ]

    def _write_pages(self, device_indices, ack_id, pool_transfers):
        cc = self.cache_controller
        allocation = cc.allocate_host_transfers(device_indices, pool_transfers)
        if self.tp_world_size > 1:
            # All replicas of the request must enter the same offload/release queues.
            # Also agree on the suffix before assigning its hashes to host pages.
            swa_length = len(pool_transfers[0].device_indices) if pool_transfers else 0
            vote = torch.tensor(
                [int(allocation is not None), swa_length, -swa_length],
                dtype=torch.int64,
                device="cpu",
            )
            torch.distributed.all_reduce(
                vote, op=torch.distributed.ReduceOp.MIN, group=self.tp_group
            )
            accepted, minimum, negative_maximum = vote.tolist()
            if not accepted or minimum != -negative_maximum:
                if allocation is not None:
                    host, sides = allocation
                    self.decode_host_mem_pool.release_transfers(sides)
                    self.decode_host_mem_pool.free(host)
                return None
        if allocation is None:
            return None
        host, sides = allocation
        cc.enqueue_host_write(device_indices, host, sides, ack_id)
        return host

    def _ready_writes(self):
        # A queued read can still be waiting for an overlapping forward to launch.
        # Poll in order before entering the shared acknowledgement-count reduction.
        for i, ack in enumerate(self.cache_controller.ack_write_queue):
            if not ack.finish_event.query():
                return i
        return len(self.cache_controller.ack_write_queue)

    def release_host_resources(self):
        if self.ongoing_offload:
            raise RuntimeError(
                "Cannot destroy decode staging pools during a device-to-host copy"
            )
        self.cache_controller.detach_storage_backend()
        super().release_host_resources()
