# SPDX-License-Identifier: Apache-2.0
"""HiCache host stack for a plain sparse-MLA model (split pool, no recurrent state) on a TPU DMA engine.

The upstream plain-KV stack builds ``MLATokenToKVPoolHost``, which reads a flat
``kv_buffer`` the split pool does not have. This strategy, registered ahead of the
built-in ones, builds the same single KV entry on a TPU DMA host pool: the engine
copies every page buffer of a page (NoPE, RoPE, index keys) as raw bytes.
Opt-in: ``SGLANG_TPU_SPLIT_MLA_KV_OFFLOAD=1``.
"""

from __future__ import annotations

from typing import Any

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.pool_host import HostPoolGroup
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_memory
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.tpu_dma_hicache import is_tpu_dma_hicache_backend

_is_installed = False


class TpuDmaSplitMlaStrategy(hybrid_pool_assembler.StackStrategy):
    """KV-only host stack of a ``TpuSplitMLATokenToKVPool`` under a DMA
    ``--hicache-io-backend``."""

    def matches(self, kvcache: Any, components: set[ComponentType]) -> bool:
        from sglang_tpu.kv_pool import TpuSplitMLATokenToKVPool

        return (
            tpu_envs.SGLANG_TPU_SPLIT_MLA_KV_OFFLOAD.get()
            and is_tpu_dma_hicache_backend(get_memory().hicache_io_backend)
            and isinstance(kvcache, TpuSplitMLATokenToKVPool)
            and components == {ComponentType.FULL}
        )

    def build(
        self,
        *,
        cache,
        kvcache,
        params,
        server_args,
        load_cache_event,
        storage_backend=None,
        storage_backend_extra_config=None,
        prefetch_threshold=256,
        model_name=None,
        enable_storage_metrics=False,
    ):
        from sglang_tpu.kv_pool_host import tpu_dma_host_kv_pool_cls

        memory = get_memory()
        drafts = tuple(params.mtp_draft_device_pools)
        layer_mapping = {i: i for i in range(kvcache.layer_num)}
        transfer_layer_id_max = len(layer_mapping)
        host_pool = tpu_dma_host_kv_pool_cls(memory.hicache_io_backend)(
            kvcache,
            memory.hicache_ratio,
            memory.hicache_size,
            params.page_size,
            memory.hicache_mem_layout,
            mtp_draft_device_pools=drafts,
        )
        if drafts:
            # Packed draft layers follow the target's in the transfer layer ids.
            layer_mapping = hybrid_pool_assembler.with_packed_draft_layer_mapping(
                layer_mapping,
                transfer_layer_start=transfer_layer_id_max,
                target_device_layer_num=kvcache.layer_num,
                draft_layer_num=len(drafts),
            )
        host_pool_group = HostPoolGroup(
            [
                hybrid_pool_assembler.build_pool_entry(
                    name=PoolName.KV,
                    host_pool=host_pool,
                    device_pool=kvcache,
                    layer_mapping=layer_mapping,
                    transfer_layer_id_max=transfer_layer_id_max + len(drafts),
                    is_anchor=True,
                    packed_draft_device_pools=drafts,
                )
            ]
        )
        cache_controller = HybridCacheController.create_for_backend(
            params.token_to_kv_pool_allocator,
            host_pool_group,
            params.page_size,
            params.tp_cache_group,
            load_cache_event=load_cache_event,
            attn_cp_group=params.attn_cp_cache_group,
            attn_tp_group=params.attn_tp_cache_group,
            pp_group=params.pp_cache_group,
            write_policy=memory.hicache_write_policy,
            io_backend=memory.hicache_io_backend,
            storage_backend=storage_backend,
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            transfer_layer_id_max=transfer_layer_id_max,
            enable_storage_metrics=enable_storage_metrics,
            host_memory_mode=memory.hicache_host_memory_mode,
        )
        return hybrid_pool_assembler.StackBuildResult(
            host_pool_group=host_pool_group,
            cache_controller=cache_controller,
            component_host_pools={ComponentType.FULL: host_pool},
            pools_desc="KV",
        )


def install() -> None:
    """Register the strategy ahead of the built-in ones, once per process."""
    global _is_installed
    if _is_installed:
        return
    _is_installed = True
    hybrid_pool_assembler.register_stack_strategy(TpuDmaSplitMlaStrategy())
