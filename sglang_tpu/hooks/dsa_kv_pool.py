# SPDX-License-Identifier: Apache-2.0
"""The KV pool budget counts the TPU split DSA pool's real bytes per token.

size_tpu_dsa_kv_pool
  Why: DefaultPoolConfigurator sizes a DSA pool with the GPU layout (an
       FP8-scaled MLA latent and a 132-byte index key per layer). The TPU split
       pool stores a rope row padded to one lane (none for a model without
       rope dims), a 256-byte index-key record
       and, for a pooled indexer, a bf16 key + gate per token. Sized from free
       memory, the pool then oversubscribes HBM (2.1x for GLM-5.3-Flash) and the
       first compile runs out of memory.
  How: AFTER DefaultPoolConfigurator.__init__: when the platform's DSA pool is
       TpuSplitMLATokenToKVPool, recount the cell size from the pool's own
       bytes_per_token for the layers this runner allocates, plus the EAGLE /
       MTP draft's layers the target reserves for on the stage that hosts the
       draft (the last PP stage; every stage when pp_size == 1), plus a DFLASH /
       DSPARK draft's KV per target token, charged as the configurator charges it
       (its draft pool holds one slot per target token).
  Upstream PR or issue: sgl-project/sglang-torchtpu#1072.
  Remove when: the configurator asks the platform pool for its bytes per token.
"""

from __future__ import annotations


def _qk_rope_head_dim(model_config) -> int:
    rope_dim = getattr(model_config, "qk_rope_head_dim", None)
    if rope_dim is None:
        hf_config = getattr(model_config, "hf_config", None)
        rope_dim = getattr(hf_config, "qk_rope_head_dim", None)
        if rope_dim is None:
            text_config = getattr(hf_config, "text_config", None)
            rope_dim = getattr(text_config, "qk_rope_head_dim", None)
    # Default to a positive dim (budget the RoPE lane) if unspecified.
    return 64 if rope_dim is None else int(rope_dim)


def _split_pool_bytes(
    kvc,
    *,
    layer_ids,
    all_index_layers: bool,
    index_dcp: int | None = None,
) -> int:
    from sglang.srt.configs.model_config import (
        dsa_layer_skips_topk,
        get_dsa_index_head_dim,
        get_dsa_index_kpool,
    )
    from sglang.srt.platforms import current_platform
    from sglang_tpu.kv_pool import TpuSplitMLATokenToKVPool, kpool_raw_ring_pages

    hf_config = kvc.model_config.hf_config
    kpool = get_dsa_index_kpool(hf_config)
    if index_dcp is None:
        index_dcp = current_platform.get_dsa_kv_pool_cls().index_dcp_size()
    return TpuSplitMLATokenToKVPool.bytes_per_token(
        index_head_dim=get_dsa_index_head_dim(hf_config),
        # As the pool builders: a draft computes its own top-k.
        index_key_layers=[
            all_index_layers or not dsa_layer_skips_topk(hf_config, layer_id)
            for layer_id in layer_ids
        ],
        index_kpool=kpool,
        raw_ring=kpool_raw_ring_pages(page_size=1, kpool=kpool) > 0,
        qk_rope_head_dim=_qk_rope_head_dim(kvc.model_config),
        index_dcp=index_dcp,
    )


def _attention_layer_ids(kvc):
    """The layers the pool allocates: every layer, or a hybrid model's
    full-attention layers (HybridLinearKVPool), as DefaultPoolConfigurator counts."""
    from sglang.srt.configs.hybrid_arch import mambaish_config

    layers = kvc.layer_info
    owned = range(layers.start_layer, layers.end_layer)
    if mambaish := mambaish_config(kvc.model_config):
        return [i for i in mambaish.full_attention_layer_ids if i in owned]
    return owned


def _hosts_draft(kvc) -> bool:
    """Whether this runner's PP stage builds the draft worker and its KV pool.

    Only the last stage does (EAGLEWorkerV2._hosts_draft; TpuPipelineStageWorker
    serves the earlier stages of a PD prefill without a draft), so an earlier
    stage must not charge the draft's bytes: the PP stages agree on the
    smallest token count, and a phantom draft layer shrinks every stage.
    """
    return kvc.pp_size <= 1 or kvc.pp_group.is_last_rank


def _with_dflash_draft(configurator, kvc, cell_size: int) -> int:
    """cell_size plus the DFLASH / DSPARK draft's KV bytes per target token, the
    same charge DefaultPoolConfigurator adds (none where no draft is built, or for
    a draft KV ring, core's or the TPU spec worker's, charged as a fixed pool)."""
    from sglang.srt.model_executor.pool_configurator import (
        _charges_dflash_draft_kv_per_token,
        _dflash_draft_cell_size,
    )
    from sglang.srt.speculative.dflash_utils import (
        scale_kv_cell_size_per_token_for_dflash,
    )
    from sglang_tpu.envs import envs as tpu_envs

    draft_layers = kvc.spec_aux_config.dflash_draft_num_layers
    if (
        not draft_layers
        or not _charges_dflash_draft_kv_per_token(kvc)
        or tpu_envs.SGLANG_TPU_DFLASH_DRAFT_KV_RING.get()
    ):
        return cell_size
    return scale_kv_cell_size_per_token_for_dflash(
        target_cell_size_per_token=cell_size,
        target_num_layers=len(_attention_layer_ids(kvc)),
        draft_num_layers=int(draft_layers) * kvc.dflash_draft_loc_space_scale,
        draft_cell_size_per_token=_dflash_draft_cell_size(configurator, kvc) or None,
    )


def size_tpu_dsa_kv_pool(result: None, configurator, kvc, *args, **kwargs) -> None:
    from sglang.srt.configs.model_config import is_deepseek_dsa
    from sglang.srt.mem_cache.kv_cache_configurator import draft_loc_space_scale
    from sglang.srt.platforms import current_platform
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.kv_pool import TpuSplitMLATokenToKVPool

    if (
        not is_deepseek_dsa(kvc.model_config.hf_config)
        or kvc.kv_cache_dtype_str == "mxint8"
        or not issubclass(
            current_platform.get_dsa_kv_pool_cls(), TpuSplitMLATokenToKVPool
        )
    ):
        return result
    cell_size = _split_pool_bytes(
        kvc,
        layer_ids=_attention_layer_ids(kvc),
        all_index_layers=kvc.is_draft_worker,
        index_dcp=1 if kvc.is_draft_worker and kvc.loc_space_scale > 1 else None,
    )
    draft_layers = kvc.spec_aux_config.eagle_draft_num_layers
    if (
        (kvc.spec_algorithm.is_eagle() or kvc.spec_algorithm.is_standalone())
        and not kvc.is_draft_worker
        and draft_layers
        and _hosts_draft(kvc)
    ):
        # An unsharded draft pool spans the target allocator's widened
        # location space (dcp_size tokens per rank per target token).
        draft_scale = draft_loc_space_scale(
            hf_config=kvc.model_config.hf_config,
            use_mla_backend=kvc.use_mla_backend,
            dcp_size=get_parallel().attn_dcp_size,
        )
        cell_size += draft_scale * _split_pool_bytes(
            kvc,
            layer_ids=range(int(draft_layers)),
            all_index_layers=True,
            index_dcp=1 if draft_scale > 1 else None,
        )
    configurator._cell_size = _with_dflash_draft(configurator, kvc, cell_size)
    return result
