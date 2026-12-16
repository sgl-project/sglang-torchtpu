# SPDX-License-Identifier: Apache-2.0
"""Torch bindings of the DFlash2 draft megakernel and the fused draft KV writer.

Each op hands torch tensors to one jitted ``shard_map`` program over the TP mesh,
the way ``muse_megakernel/ops.py`` binds the target megakernel, and is meant to be
called inside a compiled step program. The fp8 projections are the draft's own
``fp8_w8k`` buffers; only the norms, conv bases and scales are packed, once, by
``DFlashMegakernel.from_model``.
"""

from __future__ import annotations

import functools
import math

import jax
import msgspec
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.rotary_embedding import MRotaryEmbedding
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.models.dflash import DFlash2DraftModel, DFlashAttention
from sglang_tpu.dflash_draft_kv_write import get_contiguous_slot_spans
from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool, TpuSeqAlongLaneKVPool
from sglang_tpu.megakernels.dflash_megakernel.config import (
    DFLASH_SMALL,
    DFLASH_SMALL_ROWS,
    DFlashMKConfig,
)
from sglang_tpu.megakernels.dflash_megakernel.kv_writer import dflash_kv_writer_jax
from sglang_tpu.megakernels.dflash_megakernel.ops import dflash_draft_block
from sglang_tpu.megakernels.dflash_megakernel.weights import (
    LAYER_WEIGHT_NAMES,
    DFlashPackedWeights,
)
from sglang_tpu.twoshot_all_reduce import TwoShotAllReduceLinear

_OP_NS = "sglang_tpu_pallas"
# Batch buckets the draft megakernel is built for (total block rows <= 64).
MAX_DRAFT_ROWS = 64
MAX_DRAFT_REQUESTS = 16
SUPPORTED_BLOCK_SIZES = (4, 8)


def max_draft_requests(block_size: int) -> int:
    """Maximum requests per step bucket for block_size (keeps total block rows <= 64)."""
    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise NotImplementedError(
            "the DFlash draft megakernel supports block_size in "
            f"{SUPPORTED_BLOCK_SIZES}, got {block_size}"
        )
    return MAX_DRAFT_ROWS // block_size


# Step inputs ahead of the weights in the draft op's operand list.
_N_DRAFT_STEP_ARGS = 9
# Operands ahead of the per-layer lists in the writer op's operand list.
_N_WRITER_STEP_ARGS = 9


class DraftGeometry(msgspec.Struct, frozen=True):
    """Static shape contract between a draft model and the two kernels.

    Attributes:
      tp: Tensor-parallel world size.
      num_layers: Draft layers.
      q_size: Q columns of this rank's qkv projection.
      kv_size: K (and V) columns of this rank's qkv projection.
      head_dim: Attention head dimension.
      rms_eps: RMSNorm epsilon of every draft norm.
      window: Sliding window of the draft layers, in tokens.
      page_size: Draft KV page size, in tokens.
      pages_per_req: Window pages the megakernel reads per request.
      aux_start: First column of this rank's slice of the target aux hidden.
      aux_width: Width of that slice, the row-parallel fc's local input.
      block_size: Tokens per DFlash block (4 or 8).
    """

    tp: int
    num_layers: int
    q_size: int
    kv_size: int
    head_dim: int
    rms_eps: float
    window: int
    page_size: int
    pages_per_req: int
    aux_start: int
    aux_width: int
    block_size: int = 4


def draft_config(
    *, n_req: int, tp: int, kv_dtype: torch.dtype, block_size: int = 4
) -> DFlashMKConfig:
    """The megakernel variant of a batch bucket; raises past the largest built one."""
    max_reqs = max_draft_requests(block_size)
    if not 1 <= n_req <= max_reqs:
        raise NotImplementedError(
            f"the DFlash draft megakernel is built for 1..{max_reqs} "
            f"requests at block_size={block_size}, got {n_req}"
        )
    return DFlashMKConfig.for_muse_spark(
        b=n_req,
        block_size=block_size,
        tp=tp,
        kv_dtype="fp8_e4m3" if kv_dtype == torch.float8_e4m3fn else "bfloat16",
    )


def draft_window_plan(
    *,
    req_to_token: torch.Tensor,
    full_to_swa: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    window: int,
    page_size: int,
    pages_per_req: int,
    num_pool_pages: int,
) -> torch.Tensor:
    """Host page table of each request's draft window, for one upload.

    The megakernel addresses a request's context from token 0 of its own page
    table, so the table starts at the page holding the oldest token the window
    can still reach. seq_lens is the host's committed length, which the device
    length may lead; a lower bound only moves the start earlier, and the
    megakernel masks by the device length.

    Args:
      req_to_token: Host [request rows, max context] full-pool slot per position.
      full_to_swa: Host full-pool slot to draft SWA slot map.
      req_pool_indices: Host [bs] request rows.
      seq_lens: Host [bs] committed lengths, at most the device lengths.
      window: Draft sliding window, in tokens.
      page_size: Draft KV page size, in tokens.
      pages_per_req: Table width per request, in pages.
      num_pool_pages: Pages of the draft SWA pool; entries are clamped below it.

    Returns:
      [bs, pages_per_req + 1] int32: SWA pool page per table entry, then the
      position of the table's first token.
    """
    seq_lens = seq_lens.to(torch.int64)
    first_page = (seq_lens - window + 1).clamp_min(0) // page_size
    page_starts = (
        first_page[:, None] + torch.arange(pages_per_req, dtype=torch.int64)
    ) * page_size
    # Entries past the request's allocation are masked by length; keep them in range.
    page_starts = page_starts.clamp_max(req_to_token.shape[1] - 1)
    full_slots = req_to_token[req_pool_indices.to(torch.int64)[:, None], page_starts]
    pages = full_to_swa[full_slots.to(torch.int64)].to(torch.int64) // page_size
    # A slot out of the window maps to no SWA slot; any in-pool page is masked.
    pages = pages.clamp(0, num_pool_pages - 1)
    return torch.cat([pages, (first_page * page_size)[:, None]], dim=1).to(torch.int32)


def window_plan_slack(*, window: int, page_size: int, pages_per_req: int) -> int:
    """Tokens the device length may lead draft_window_plan's seq_lens by.

    The table starts up to page_size - 1 tokens before the window, which is
    window - 1 context tokens long; the rest of the table is headroom.
    """
    return pages_per_req * page_size - (window - 1) - (page_size - 1)


class DFlashMegakernel(torch.nn.Module):
    """Packed draft weights of the megakernel, a submodule of the draft model.

    Registered buffers, so the direct tracer lifts them as graph inputs next to
    the draft's fp8 weights.
    """

    def __init__(
        self,
        *,
        smalls: torch.Tensor,
        final_norm: torch.Tensor,
        geometry: DraftGeometry,
    ) -> None:
        super().__init__()
        self.register_buffer("smalls", smalls, persistent=False)
        self.register_buffer("final_norm", final_norm, persistent=False)
        self.geometry = geometry

    @classmethod
    def from_model(
        cls,
        draft_model: DFlash2DraftModel,
        *,
        kv_pool: TpuFusedMHATokenToKVPool,
        host_len_slack: int,
    ) -> DFlashMegakernel:
        """Validate the draft against the kernels and pack its small weights.

        Runs once, after the fp8 linears are installed and the target head is
        attached. host_len_slack is how far the device length may lead the host
        length the window plan is built from.
        """
        geometry = check_draft_model(
            draft_model, kv_pool=kv_pool, host_len_slack=host_len_slack
        )
        cfg = draft_config(
            n_req=1,
            tp=geometry.tp,
            kv_dtype=kv_pool.store_dtype,
            block_size=geometry.block_size,
        )
        smalls, final_norm = pack_draft_smalls(draft_model, cfg)
        _register_ops()
        return cls(smalls=smalls, final_norm=final_norm, geometry=geometry)


def pack_draft_smalls(
    draft_model: DFlash2DraftModel, cfg: DFlashMKConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Norm weights, conv base kernels and fp8 scales in the megakernel's slab layout.

    Returns (smalls [layers, DFLASH_SMALL_ROWS, hidden] f32, final_norm [8, hidden]
    f32) on the model's device. Built on the host and uploaded: a tensor built in
    place on the device is re-materialized by an eager program every step.
    """
    hidden = cfg.hidden
    smalls = torch.zeros((cfg.n_layers, DFLASH_SMALL_ROWS, hidden), dtype=torch.float32)

    def put(layer_idx: int, name: str, values: torch.Tensor) -> None:
        flat = values.detach().reshape(-1).to(torch.float32).cpu()
        smalls[layer_idx, DFLASH_SMALL[name], : flat.shape[0]] = flat

    for layer_idx, layer in enumerate(draft_model.layers):
        attn = layer.self_attn
        linears = _layer_linears(layer)
        put(layer_idx, "input_norm_w", layer.input_layernorm.weight)
        put(layer_idx, "post_attn_norm_w", layer.post_attention_layernorm.weight)
        put(layer_idx, "q_norm_w", attn.q_norm.weight)
        put(layer_idx, "k_norm_w", attn.k_norm.weight)
        # base_kernel is [input / output, tap, channel].
        for prefix, conv in (
            ("aconv", layer.attention_conv),
            ("mconv", layer.mlp_conv),
        ):
            for side, side_name in enumerate(("in", "out")):
                for tap in range(cfg.conv_taps):
                    put(
                        layer_idx,
                        f"{prefix}_base_{side_name}_t{tap}",
                        conv.base_kernel[side, tap],
                    )
        for name in LAYER_WEIGHT_NAMES:
            put(layer_idx, f"{name}_s", linears[name].fp8_scale)
    final_norm = torch.zeros((8, hidden), dtype=torch.float32)
    final_norm[0] = draft_model.norm.weight.detach().to(torch.float32).cpu()
    device = draft_model.norm.weight.device
    return smalls.to(device), final_norm.to(device)


def _layer_linears(layer: torch.nn.Module) -> dict[str, torch.nn.Module]:
    """A draft layer's fp8 projections by LAYER_WEIGHT_NAMES: the modules that hold
    fp8_w8k and fp8_scale."""
    return {
        "aconv": layer.attention_conv.kernel_projection,
        "mconv": layer.mlp_conv.kernel_projection,
        "qkv": layer.self_attn.qkv_proj,
        "o": _reducing_linear(layer.self_attn.o_proj),
        "gate_up": layer.mlp.gate_up_proj,
        "down": _reducing_linear(layer.mlp.down_proj),
    }


def _reducing_linear(module: torch.nn.Module) -> torch.nn.Module:
    """The row-parallel linear itself: the draft's two-shot all-reduce install wraps
    o_proj and down_proj, and the fp8 buffers stay on the wrapped layer."""
    return module.linear if isinstance(module, TwoShotAllReduceLinear) else module


def _layer_weights(draft_model: DFlash2DraftModel) -> list[torch.Tensor]:
    """The per-layer fp8 projections, grouped by LAYER_WEIGHT_NAMES then by layer."""
    linears = [_layer_linears(layer) for layer in draft_model.layers]
    return [
        layer_linears[name].fp8_w8k
        for name in LAYER_WEIGHT_NAMES
        for layer_linears in linears
    ]


def _rope_tables(
    draft_model: DFlash2DraftModel, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Neox cos and sin rows of positions, each [num_tokens, head_dim // 2]."""
    rotary = draft_model.layers[0].self_attn.rotary_emb
    rows = rotary.cos_sin_cache.index_select(0, positions.to(torch.int64))
    cos, sin = rows.chunk(2, dim=-1)
    return cos, sin


def _embedding_table(
    draft_model: DFlash2DraftModel,
) -> tuple[VocabParallelEmbedding, float | None]:
    """The target's embedding table under the draft's embed_tokens, and the eps of
    the weightless input norm Muse Spark applies on top of it (None without one)."""
    from sglang_tpu.models.muse_spark_omni import _NormalizedEmbedding

    embedding = draft_model.embed_tokens
    eps = None
    if isinstance(embedding, _NormalizedEmbedding):
        embedding, eps = embedding._embedding, embedding.eps
    if not isinstance(embedding, VocabParallelEmbedding):
        raise NotImplementedError(
            "the DFlash draft megakernel embeds through the target's "
            f"VocabParallelEmbedding, got {type(embedding).__name__}"
        )
    return embedding, eps


def _local_block_embedding(
    draft_model: DFlash2DraftModel, input_ids: torch.Tensor
) -> torch.Tensor:
    """This rank's share of the block embedding; the megakernel's first collective
    sums the ranks' shares.

    A token's row is nonzero on the one rank that holds it, and the weightless
    norm of a zero row is zero, so normalizing each rank's share sums to the
    normalized embedding the draft forward takes.
    """
    from sglang_tpu.models.muse_spark import _rms_normalize

    table, norm_eps = _embedding_table(draft_model)
    local = table._embed_local_shard(input_ids)
    if norm_eps is None:
        return local
    return _rms_normalize(local, norm_eps).to(local.dtype)


def draft_block(
    draft_model: DFlash2DraftModel,
    *,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    post_block_lens: torch.Tensor,
    window_plan: torch.Tensor,
    kv_bufs: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One draft block forward through the megakernel; traced into the draft step.

    Args:
      draft_model: The draft, holding its DFlashMegakernel as dflash_megakernel.
      input_ids: [pbs * block] block tokens [r, m, ..., m].
      positions: [pbs * block] positions of the block rows.
      post_block_lens: [pbs] request length with the block, 0 on padded rows.
      window_plan: [pbs, pages + 1] int32 device copy of draft_window_plan.
      kv_bufs: The draft SWA pool's layer buffers, read only.

    Returns:
      (candidate ids [pbs * gamma, K] int32, unary logits [pbs * gamma, K] f32
      after the output multiplier and soft cap, final-normed draft hidden
      [pbs * gamma, H]).
    """
    megakernel = draft_model.dflash_megakernel
    n_req = post_block_lens.shape[0]
    emb = _local_block_embedding(draft_model, input_ids)
    cos, sin = _rope_tables(draft_model, positions)
    # Padded rows hold length 0 and table start 0, so they read no context.
    kv_lens = post_block_lens.to(torch.int32) - window_plan[:, -1]
    return torch.ops.sglang_tpu_pallas.dflash_draft_block(
        kv_lens,
        window_plan[:, :-1].reshape(-1),
        emb,
        cos,
        sin,
        megakernel.smalls,
        megakernel.final_norm,
        draft_model.lm_head.fp8_w8k,
        draft_model.lm_head.fp8_scale,
        _layer_weights(draft_model),
        kv_bufs,
        n_req,
        megakernel.geometry.tp,
        megakernel.geometry.block_size,
    )


def write_draft_kv(
    draft_model: DFlash2DraftModel,
    *,
    target_hidden: torch.Tensor,
    positions: torch.Tensor,
    cache_loc_2d: torch.Tensor,
    commit_lens: torch.Tensor,
    kv_pool: TpuFusedMHATokenToKVPool,
) -> torch.Tensor:
    """Write the committed verify rows' draft KV through the fused writer.

    Same slots, layout and dtype as dflash_write_draft_kv on the verify path.

    Args:
      draft_model: The draft, holding its DFlashMegakernel as dflash_megakernel.
      target_hidden: [pbs * width, aux features] concatenated target aux hidden.
      positions: [pbs * width] positions of the verify rows.
      cache_loc_2d: [pbs, width] draft SWA slots of the verify rows.
      commit_lens: [pbs] committed rows per request, 0 on padded rows.
      kv_pool: The draft SWA pool, written in place.

    Returns:
      The kv_fence_tail, an output of the last pool write.
    """
    geometry = draft_model.dflash_megakernel.geometry
    dst_starts, src_starts, span_lens, max_span_len = get_contiguous_slot_spans(
        page_size=int(kv_pool.page_size),
        cache_loc=cache_loc_2d.reshape(-1),
        cache_loc_2d=cache_loc_2d,
        commit_lens=commit_lens,
        max_num_reqs=cache_loc_2d.shape[0],
    )
    cos, sin = _rope_tables(draft_model, positions)
    # The row-parallel fc reads this rank's columns of the full-width features.
    aux = target_hidden[:, geometry.aux_start : geometry.aux_start + geometry.aux_width]
    attns = [layer.self_attn for layer in draft_model.layers]
    return torch.ops.sglang_tpu_pallas.dflash_kv_writer(
        aux,
        dst_starts,
        src_starts,
        span_lens,
        cos,
        sin,
        draft_model.fc.fp8_w8k,
        draft_model.fc.fp8_scale,
        draft_model.hidden_norm.weight,
        [attn.qkv_proj.fp8_w8k for attn in attns],
        [attn.qkv_proj.fp8_scale for attn in attns],
        [attn.k_norm.weight for attn in attns],
        kv_pool.kv_buffer,
        max_span_len,
        geometry.q_size,
        geometry.kv_size,
        geometry.head_dim,
        geometry.rms_eps,
        geometry.tp,
    )


def check_draft_model(
    draft_model: DFlash2DraftModel,
    *,
    kv_pool: TpuFusedMHATokenToKVPool,
    host_len_slack: int,
) -> DraftGeometry:
    """Raise unless draft_model is the Muse Spark DFlash2 shape the kernels are built for."""
    if not isinstance(draft_model, DFlash2DraftModel):
        raise NotImplementedError(
            f"the DFlash draft megakernel needs a DFlash2 draft, got {type(draft_model)}"
        )
    fc = draft_model.fc
    if not isinstance(fc, RowParallelLinear):
        raise NotImplementedError(
            "the DFlash draft megakernel needs a row-parallel fc "
            f"(SGLANG_DFLASH_ROW_PARALLEL_FC), got {type(fc).__name__}"
        )
    tp_rank, tp = get_group_rank_size(fc.tp_group)
    if tp != 8:
        raise NotImplementedError(f"the DFlash draft megakernel needs TP 8, got {tp}")
    if kv_pool.store_dtype != torch.float8_e4m3fn:
        raise NotImplementedError(
            f"the DFlash draft megakernel needs an fp8 draft KV pool, got {kv_pool.store_dtype}"
        )
    if isinstance(kv_pool, TpuSeqAlongLaneKVPool):
        raise NotImplementedError(
            "the DFlash draft megakernel reads token-major draft KV pools "
            "(pallas_tpu_rpa_v3), not SEQ_ALONG_LANE pools"
        )
    # One request's config carries every per-rank width.
    block_size = int(draft_model.block_size)
    max_draft_requests(block_size)
    cfg = draft_config(
        n_req=1, tp=tp, kv_dtype=kv_pool.store_dtype, block_size=block_size
    )
    if kv_pool.kv_pack_heads > 1:
        raise NotImplementedError(
            "the DFlash draft megakernel does not read a packed KV pool "
            "(SGLANG_TPU_KV_PACK_HEADS)"
        )
    lm_head = draft_model.lm_head
    if lm_head is None or draft_model.embed_tokens is None:
        raise ValueError(
            "the draft megakernel needs the target embedding and lm_head attached"
        )
    _embedding_table(draft_model)
    # Core reports the keys left of the query, the checkpoint's window minus one;
    # the kernel's window counts the query's own position, as the checkpoint's does.
    window_left = draft_model.get_attention_sliding_window_size()
    if (
        window_left is None
        or window_left + 1 != cfg.sliding_window
        or any(t != "sliding_attention" for t in draft_model.config.layer_types)
        or draft_model.draft_config.is_mla
    ):
        raise NotImplementedError(
            f"the DFlash draft megakernel needs {cfg.sliding_window}-token "
            f"sliding-window MHA layers, got {window_left} keys left of the query, "
            f"layer_types={draft_model.config.layer_types}"
        )
    attn0 = draft_model.layers[0].self_attn
    expected = {
        "layers": (len(draft_model.layers), cfg.n_layers),
        "hidden_size": (int(draft_model.config.hidden_size), cfg.hidden),
        "block_size": (draft_model.block_size, cfg.block_size),
        "page_size": (int(kv_pool.page_size), cfg.page_size),
        "rms_norm_eps": (draft_model.rms_norm_eps, cfg.rms_eps),
        "q_size": (attn0.q_size, cfg.q_dim),
        "kv_size": (attn0.kv_size, cfg.kv_dim),
        "head_dim": (attn0.head_dim, cfg.head_dim),
        "selector_top_k": (draft_model.candidate_selector.top_k, cfg.top_k),
        "output_multiplier": (
            draft_model.draft_config.output_multiplier,
            cfg.output_multiplier,
        ),
        "final_logit_softcapping": (
            draft_model.draft_config.final_logit_softcapping,
            cfg.final_logit_softcapping,
        ),
        "lm_head fp8 shape": (
            tuple(_fp8_weight(lm_head, "lm_head").shape),
            (cfg.hidden, cfg.v_pad),
        ),
        "lm_head vocab rows": (int(lm_head.num_embeddings_per_partition), cfg.v_local),
        "fc fp8 shape": (
            tuple(_fp8_weight(fc, "fc").shape),
            (fc.input_size_per_partition, cfg.hidden),
        ),
        # [pages, tokens per page, packed KV heads, K/V lanes per head, head_dim].
        "KV page layout": (
            tuple(kv_pool.kv_buffer[0].shape[1:]),
            (cfg.page_size, cfg.kv_heads_packed, cfg.kv_packing, cfg.head_dim),
        ),
    }
    for layer_idx, layer in enumerate(draft_model.layers):
        _check_layer(layer, layer_idx, cfg)
    mismatched = {
        name: pair for name, pair in expected.items() if _differs(pair[0], pair[1])
    }
    if mismatched:
        raise NotImplementedError(
            "the DFlash draft megakernel is built for Muse Spark DFlash2; "
            f"(model, kernel) differ in {mismatched}"
        )
    slack = window_plan_slack(
        window=cfg.sliding_window,
        page_size=cfg.page_size,
        pages_per_req=cfg.max_pages_per_req,
    )
    if host_len_slack > slack:
        raise NotImplementedError(
            f"the draft window table has {slack} tokens of headroom for the "
            f"host length, the worker needs {host_len_slack}"
        )
    return DraftGeometry(
        tp=tp,
        num_layers=cfg.n_layers,
        q_size=cfg.q_dim,
        kv_size=cfg.kv_dim,
        head_dim=cfg.head_dim,
        rms_eps=cfg.rms_eps,
        window=cfg.sliding_window,
        page_size=cfg.page_size,
        pages_per_req=cfg.max_pages_per_req,
        aux_start=tp_rank * fc.input_size_per_partition,
        aux_width=fc.input_size_per_partition,
        block_size=cfg.block_size,
    )


def _differs(model_value: object, kernel_value: object) -> bool:
    """Whether a model value differs from the kernel's; floats compare to 1e-6 relative,
    since a checkpoint may round a constant the kernel spells out."""
    if isinstance(kernel_value, float) and isinstance(model_value, (int, float)):
        return not math.isclose(model_value, kernel_value, rel_tol=1e-6)
    return model_value != kernel_value


def _fp8_weight(layer: torch.nn.Module, name: str) -> torch.Tensor:
    weight = layer._buffers.get("fp8_w8k")
    if weight is None or weight.dtype != torch.float8_e4m3fn:
        raise NotImplementedError(
            f"the DFlash draft megakernel needs fp8 weight-only draft linears "
            f"(SGLANG_TPU_DFLASH_FP8_DRAFT) and an fp8 lm_head; {name} has none"
        )
    return weight


def _check_layer(layer: torch.nn.Module, layer_idx: int, cfg: DFlashMKConfig) -> None:
    attn = layer.self_attn
    rotary = attn.rotary_emb
    if (
        type(attn) is not DFlashAttention
        or attn.v_scale is not None
        or attn.attention_sink_bias is not None
        or attn.use_gemma_norm
        or isinstance(rotary, MRotaryEmbedding)
        or not rotary.is_neox_style
        or rotary.rotary_dim != attn.head_dim
        or int(rotary.cos_sin_cache.shape[-1]) != attn.head_dim
    ):
        raise NotImplementedError(
            f"draft layer {layer_idx}: the megakernel runs plain DFlashAttention "
            "with neox rope over the head and no V scale, sink bias or Gemma norm"
        )
    if layer.attention_conv is None or layer.mlp_conv is None:
        raise NotImplementedError(
            f"draft layer {layer_idx}: the megakernel needs both grouped convolutions"
        )
    linears = _layer_linears(layer)
    shapes = {
        "aconv": (cfg.hidden, cfg.conv_proj_out),
        "mconv": (cfg.hidden, cfg.conv_proj_out),
        "qkv": (cfg.hidden, cfg.qkv_dim),
        "o": (cfg.q_dim, cfg.hidden),
        "gate_up": (cfg.hidden, cfg.gate_up_dim),
        "down": (cfg.inter_local, cfg.hidden),
    }
    for name, shape in shapes.items():
        got = tuple(_fp8_weight(linears[name], f"layers.{layer_idx} {name}").shape)
        if got != shape:
            raise NotImplementedError(
                f"draft layer {layer_idx} {name}: fp8 weight {got}, the megakernel "
                f"reads {shape}"
            )
    for conv in (layer.attention_conv, layer.mlp_conv):
        if (
            conv.taps != cfg.conv_taps
            or conv.num_groups != cfg.conv_groups
            or conv.group_size != cfg.conv_group_size
        ):
            raise NotImplementedError(
                f"draft layer {layer_idx}: grouped convolution "
                f"({conv.taps} taps, {conv.num_groups} x {conv.group_size}) differs "
                "from the megakernel's"
            )


def _export_program(
    body,
    *,
    tp: int,
    n_args: int,
    n_kv: int,
    n_out: int,
    tag: str,
    key_meta: dict[str, object] | None = None,
):
    """body as one jitted shard_map program over the TP mesh, exported for torch.

    Args:
      body: Per-device function of n_args arrays returning n_out arrays.
      tp: Tensor-parallel world size of the mesh.
      n_args: Operand count; every operand and output is split along "model".
      n_kv: Trailing operands that are KV pool buffers, donated and aliased to the
        last n_kv outputs. 0 for a program that only reads its operands.
      n_out: Output count.
      tag: Stable program name, unique per compiled variant across ranks and restarts.
      key_meta: Additional static variant metadata included in trace_key.
    """
    from torch_tpu._internal.pallas import pallas as pallas_impl

    from sglang_tpu.oneshot_collectives import _get_mesh
    from sglang_tpu.pallas_jax_op import _CpuExportJaxCallable

    mesh = _get_mesh(tp)
    sharded = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(P("model"),) * n_args,
        out_specs=(P("model"),) * n_out,
        check_vma=False,
    )

    def fn(*xs: jax.Array) -> tuple:
        return tuple(sharded(*xs))

    kv0 = n_args - n_kv
    donate = tuple(range(kv0, n_args))
    out_shardings = tuple(NamedSharding(mesh, P("model")) for _ in range(n_out))
    jit_fn = jax.jit(
        fn, donate_argnums=donate, keep_unused=True, out_shardings=out_shardings
    )
    meta: dict[str, object] = {"donate": donate}
    if key_meta:
        meta.update(key_meta)
    # Stable across TP ranks and server restarts so persistent compile caches hit.
    trace_key = pallas_impl._get_kernel_invocation_key(tag, [], meta)
    callable_ = _CpuExportJaxCallable(
        name=f"jax_{tag}",
        jit_fn=jit_fn,
        trace_key=trace_key,
        mesh=mesh,
        input_partition_specs=(P("model"),) * n_args,
        static_argnums=(),
        donate_argnums=donate,
        input_output_aliases={kv0 + i: n_out - n_kv + i for i in range(n_kv)},
    )
    callable_.sglang_output_shardings = out_shardings
    return callable_


@functools.lru_cache(maxsize=None)
def _draft_callable(cfg: DFlashMKConfig):
    """The draft megakernel of one batch bucket; the pools are read-only operands."""
    num_layers = cfg.n_layers
    n_weights = len(LAYER_WEIGHT_NAMES) * num_layers

    def body(
        kv_lens, page_indices, emb, cos, sin, smalls, final_norm, head_w, head_s, *rest
    ):
        by_name = {
            name: tuple(rest[i * num_layers : (i + 1) * num_layers])
            for i, name in enumerate(LAYER_WEIGHT_NAMES)
        }
        packed = DFlashPackedWeights(
            smalls=smalls,
            final_norm=final_norm,
            aconv_w=by_name["aconv"],
            mconv_w=by_name["mconv"],
            qkv_w=by_name["qkv"],
            o_w=by_name["o"],
            gate_up_w=by_name["gate_up"],
            down_w=by_name["down"],
            head_w=head_w,
            head_s=head_s,
        )
        step = {
            "emb": emb,
            "cos": cos,
            "sin": sin,
            "kv_lens": kv_lens,
            "page_indices": page_indices,
        }
        outs, _ = dflash_draft_block(
            packed,
            step,
            rest[n_weights:],
            b=cfg.n_req,
            conv_slice=cfg.conv_slice,
            tp=cfg.tp,
            cfg=cfg,
        )
        return outs

    return _export_program(
        body,
        tp=cfg.tp,
        n_args=_N_DRAFT_STEP_ARGS + n_weights + num_layers,
        n_kv=0,
        n_out=3,
        tag=(
            f"dflash_draft_block_b{cfg.n_req}_bs{cfg.block_size}_r{cfg.rows}_tp{cfg.tp}"
            f"_{cfg.kv_dtype}_cs{int(cfg.conv_slice)}"
        ),
        key_meta={
            "n_req": cfg.n_req,
            "block_size": cfg.block_size,
            "rows": cfg.rows,
            "tp": cfg.tp,
            "kv_dtype": cfg.kv_dtype,
            "conv_slice": cfg.conv_slice,
        },
    )


@functools.lru_cache(maxsize=None)
def _writer_callable(
    *,
    rows: int,
    num_layers: int,
    max_span_len: int,
    q_size: int,
    kv_size: int,
    head_dim: int,
    rms_eps: float,
    tp: int,
):
    """The fused KV writer for one row count; the pools are donated and aliased."""

    def body(
        aux,
        dst_starts,
        src_starts,
        span_lens,
        cos,
        sin,
        fc_w,
        fc_s,
        hidden_norm_w,
        *rest,
    ):
        qkv_w = rest[:num_layers]
        qkv_s = rest[num_layers : 2 * num_layers]
        k_norm_w = rest[2 * num_layers : 3 * num_layers]
        new_kv, fence_tail = dflash_kv_writer_jax(
            aux=aux,
            dst_starts=dst_starts,
            src_starts=src_starts,
            span_lens=span_lens,
            cos=cos,
            sin=sin,
            fc_w=fc_w,
            fc_s=fc_s,
            hidden_norm_w=hidden_norm_w,
            qkv_w=list(qkv_w),
            qkv_s=list(qkv_s),
            k_norm_w=list(k_norm_w),
            kv_bufs=list(rest[3 * num_layers :]),
            max_span_len=max_span_len,
            q_size=q_size,
            kv_size=kv_size,
            head_dim=head_dim,
            rms_eps=rms_eps,
            tp=tp,
            return_fence_tail=True,
        )
        return (fence_tail, *new_kv)

    eps_tag = f"{rms_eps:g}".replace("-", "m").replace(".", "p")
    return _export_program(
        body,
        tp=tp,
        n_args=_N_WRITER_STEP_ARGS + 4 * num_layers,
        n_kv=num_layers,
        n_out=1 + num_layers,
        tag=(
            f"dflash_kv_writer_r{rows}_l{num_layers}_s{max_span_len}"
            f"_q{q_size}_kv{kv_size}_hd{head_dim}_eps{eps_tag}_tp{tp}"
        ),
        key_meta={
            "rows": rows,
            "num_layers": num_layers,
            "max_span_len": max_span_len,
            "q_size": q_size,
            "kv_size": kv_size,
            "head_dim": head_dim,
            "rms_eps": repr(rms_eps),
            "tp": tp,
        },
    )


_REGISTERED: list = []


def _register_ops() -> None:
    """Register both ops once; shapes and the Python ints select the compiled program."""
    if _REGISTERED:
        return

    @torch.library.custom_op(
        f"{_OP_NS}::dflash_draft_block", mutates_args=(), device_types=["tpu"]
    )
    def draft_op(
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        smalls: torch.Tensor,
        final_norm: torch.Tensor,
        head_w: torch.Tensor,
        head_s: torch.Tensor,
        layer_weights: list[torch.Tensor],
        kv: list[torch.Tensor],
        n_req: int,
        tp: int,
        block_size: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        cfg = draft_config(
            n_req=n_req, tp=tp, kv_dtype=kv[0].dtype, block_size=block_size
        )
        callable_ = _draft_callable(cfg)
        with tpu_info_for_cpu_export():
            outs = callable_(
                kv_lens,
                page_indices,
                emb,
                cos,
                sin,
                smalls,
                final_norm,
                head_w,
                head_s,
                *layer_weights,
                *kv,
            )
        return outs[0], outs[1], outs[2]

    @draft_op.register_fake
    def _(
        kv_lens,
        page_indices,
        emb,
        cos,
        sin,
        smalls,
        final_norm,
        head_w,
        head_s,
        layer_weights,
        kv,
        n_req,
        tp,
        block_size=4,
    ):
        cfg = draft_config(
            n_req=n_req, tp=tp, kv_dtype=kv[0].dtype, block_size=block_size
        )
        rows = cfg.draft_rows
        return (
            emb.new_empty((rows, cfg.top_k), dtype=torch.int32),
            emb.new_empty((rows, cfg.top_k), dtype=torch.float32),
            emb.new_empty((rows, cfg.hidden), dtype=torch.bfloat16),
        )

    @torch.library.custom_op(
        f"{_OP_NS}::dflash_kv_writer", mutates_args=("kv",), device_types=["tpu"]
    )
    def writer_op(
        aux: torch.Tensor,
        dst_starts: torch.Tensor,
        src_starts: torch.Tensor,
        span_lens: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        fc_w: torch.Tensor,
        fc_s: torch.Tensor,
        hidden_norm_w: torch.Tensor,
        qkv_w: list[torch.Tensor],
        qkv_s: list[torch.Tensor],
        k_norm_w: list[torch.Tensor],
        kv: list[torch.Tensor],
        max_span_len: int,
        q_size: int,
        kv_size: int,
        head_dim: int,
        rms_eps: float,
        tp: int,
    ) -> torch.Tensor:
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        callable_ = _writer_callable(
            rows=aux.shape[0],
            num_layers=len(kv),
            max_span_len=max_span_len,
            q_size=q_size,
            kv_size=kv_size,
            head_dim=head_dim,
            rms_eps=rms_eps,
            tp=tp,
        )
        with tpu_info_for_cpu_export():
            outs = callable_(
                aux,
                dst_starts,
                src_starts,
                span_lens,
                cos,
                sin,
                fc_w,
                fc_s,
                hidden_norm_w,
                *qkv_w,
                *qkv_s,
                *k_norm_w,
                *kv,
            )
        return outs[0]

    @writer_op.register_fake
    def _(
        aux,
        dst_starts,
        src_starts,
        span_lens,
        cos,
        sin,
        fc_w,
        fc_s,
        hidden_norm_w,
        qkv_w,
        qkv_s,
        k_norm_w,
        kv,
        max_span_len,
        q_size,
        kv_size,
        head_dim,
        rms_eps,
        tp,
    ):
        return aux.new_empty((1,), dtype=torch.float32)

    _REGISTERED.append(True)
