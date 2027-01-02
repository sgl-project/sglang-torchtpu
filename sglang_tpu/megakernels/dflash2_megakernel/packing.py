# SPDX-License-Identifier: Apache-2.0
"""Weight quantization, layout packing, and model extraction for the DFlash2 megakernel.

All quantization and packing functions are pure PyTorch so they can be verified on CPU
against ``DFlash2DraftModel`` and ``MuseSparkForConditionalGeneration`` without a TPU.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from sglang_tpu.megakernels.dflash2_megakernel.config import (
    LM_TILE_COLS,
    NVFP4_PACK,
    NVFP4_QBLOCK,
    SC_HEADER_ROWS,
    TPU_SUBLANES,
    WGU_HALF_COLS,
    sc_layer_row,
    sc_total_rows,
)

# Exact FP4 E2M1 representable non-negative magnitudes (codes 0..7; codes 8..15 negate).
_E2M1_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MAX = 6.0
_FP8_E4M3_MAX = 448.0
_LM_QUANT_ROWS = 4096


def peer_order_host(tp_rank: int, tp_size: int = 8) -> tuple[int, ...]:
    """Diagonal-first XOR peer list on a 2x2x1 TP=8 mesh ending with ``tp_rank``.

    Must stay bit-identical to ``_peer_order`` inside ``kernel.py`` so pre-permuted
    ``wo`` and ``wd`` slabs send each peer's output slice to the matching remote rank.

    Args:
      tp_rank: Local TP rank in ``[0, tp_size)``.
      tp_size: TP world size (must be 8).

    Returns:
      8-tuple of peer rank IDs, ending with ``tp_rank``.
    """
    if tp_size != 8:
        raise NotImplementedError(f"peer_order_host requires tp_size=8, got {tp_size}")
    is_c1 = (tp_rank & 1) != 0
    m_a0 = 2 if is_c1 else 4
    m_b0 = 4 if is_c1 else 2
    m_a1 = 3 if is_c1 else 5
    m_b1 = 5 if is_c1 else 3
    return tuple(tp_rank ^ d for d in (6, 7, m_a0, m_b0, m_a1, m_b1, 1)) + (tp_rank,)


def quantize_fp8_channelwise(w_kn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a K-major ``[K, N]`` matrix to FP8 E4M3 with per-column scales.

    Args:
      w_kn: Weight tensor of shape ``[K, N]`` (any floating dtype).

    Returns:
      Tuple ``(w_fp8 [K, N], scale [N] float32)`` where ``w_fp8.float() * scale ~= w_kn``.
    """
    w = w_kn.detach().float()
    scale = (w.abs().amax(dim=0) / _FP8_E4M3_MAX).clamp_min(1e-12)
    q = (w / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def quantize_nvfp4_block(
    w_kn: torch.Tensor, qblock: int = NVFP4_QBLOCK
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize K-major ``[K, N]`` to packed NVFP4 E2M1 ``[K // 8, N]`` uint32 + bf16 scales.

    Packs 8 consecutive K rows into one uint32 word (nibble ``i`` at bit shift ``4 * i``),
    matching TPU Mosaic's ``pltpu.bitcast(..., jnp.float4_e2m1fn)`` layout.

    Args:
      w_kn: Weight tensor of shape ``[K, N]`` with ``K % qblock == 0`` and ``qblock % 8 == 0``.
      qblock: Number of consecutive K elements sharing one bf16 scale per column.

    Returns:
      Tuple ``(packed [K // 8, N] int32, scales [K // qblock, N] bfloat16)``.
      ``packed`` stores raw 32-bit nibble bit-patterns as ``torch.int32`` so PyTorch and
      ``torch_tpu`` pass it without unsigned-int bridging; ``kernel.py`` bitcasts to
      ``jnp.uint32`` before unpacking to ``jnp.float4_e2m1fn``.
    """
    k_dim, n_dim = w_kn.shape
    if k_dim % qblock != 0 or qblock % NVFP4_PACK != 0:
        raise ValueError(
            f"K={k_dim} must be divisible by qblock={qblock} (multiple of {NVFP4_PACK})"
        )
    device = w_kn.device
    w = w_kn.detach().float().view(k_dim // qblock, qblock, n_dim)
    scales_f32 = (w.abs().amax(dim=1) / _E2M1_MAX).clamp_min(1e-12)
    scales_bf16 = scales_f32.to(torch.bfloat16)
    inv_scale = 1.0 / scales_bf16.float().clamp_min(1e-12)
    normed = (w * inv_scale[:, None, :]).reshape(k_dim, n_dim)

    sign = (normed < 0).to(torch.int32) << 3
    abs_v = normed.abs()
    # Nearest E2M1 magnitude code in 0..7 via midpoints between adjacent levels:
    # levels: 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 -> midpoints: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    thresholds = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device=device
    )
    mag_code = (abs_v.unsqueeze(-1) >= thresholds).sum(dim=-1, dtype=torch.int32)
    codes = (sign | mag_code).view(k_dim // NVFP4_PACK, NVFP4_PACK, n_dim)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=device).view(
        1, NVFP4_PACK, 1
    )
    # Pack 8 nibbles into 32-bit words via int64 to avoid signed shift UB on bit 31,
    # then wrap to int32 (exact low 32 bits preserved).
    packed_i64 = ((codes.to(torch.int64) & 0xF) << shifts.to(torch.int64)).sum(dim=1)
    packed = packed_i64.to(torch.int32).contiguous()
    return packed, scales_bf16.contiguous()


def dequantize_nvfp4_block(
    packed_u32: torch.Tensor, scales_bf16: torch.Tensor, qblock: int = NVFP4_QBLOCK
) -> torch.Tensor:
    """Inverse of ``quantize_nvfp4_block`` for CPU reference tests.

    Args:
      packed_u32: Packed nibbles of shape ``[K // 8, N]`` uint32 (or int32).
      scales_bf16: Block scales of shape ``[K // qblock, N]`` bfloat16.
      qblock: K elements per scale block.

    Returns:
      Dequantized ``[K, N]`` float32 tensor.
    """
    kw, n_dim = packed_u32.shape
    k_dim = kw * NVFP4_PACK
    device = packed_u32.device
    words = packed_u32.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=device).view(
        1, NVFP4_PACK, 1
    )
    codes = ((words.unsqueeze(1) >> shifts) & 0xF).reshape(k_dim, n_dim)
    mags = torch.tensor(_E2M1_MAGS, dtype=torch.float32, device=device)
    vals = torch.where(codes >= 8, -1.0, 1.0) * mags[codes & 7]
    sc = scales_bf16[: k_dim // qblock].float().repeat_interleave(qblock, dim=0)
    return vals * sc


def build_conv_expand_matrix(
    conv_group_size: int = 16, *, device: torch.device
) -> torch.Tensor:
    """Build the 0/1 group-expansion matrix ``[128, 128 * conv_group_size]`` in FP8.

    Row ``i`` has 1.0 over columns ``[i * conv_group_size, (i + 1) * conv_group_size)``
    so multiplying ``[R, 128] @ expand`` expands both taps of 64 local groups into
    ``[R, 2 * HL]`` in one MXU matmul.

    Args:
      conv_group_size: Channels per grouped-conv group (16 for Muse DFlash2).
      device: Target torch device.

    Returns:
      Fresh leaf FP8 tensor of shape ``[128, 128 * conv_group_size]``.
    """
    cols = torch.arange(128 * conv_group_size, device=device)
    rows = torch.arange(128, device=device)[:, None]
    expand = ((cols[None, :] // conv_group_size) == rows).to(torch.float8_e4m3fn)
    return expand.contiguous().clone()


def _extract_linear_weight_bf16(module: nn.Module) -> torch.Tensor:
    """Extract a dense ``[out_features, in_features]`` bf16 weight, dequantizing FP8 wrappers if needed."""
    if hasattr(module, "fp8_w8k") and hasattr(module, "fp8_scale"):
        # TpuFp8WeightLinear stores K-major [K, N_pad] fp8 and [1, N_pad] f32 scales.
        w_kn = module.fp8_w8k.float() * module.fp8_scale.float()
        out_cols = getattr(
            module, "out_features", getattr(module, "output_size", w_kn.shape[1])
        )
        return w_kn[:, :out_cols].t().to(torch.bfloat16).contiguous()
    if hasattr(module, "weight_fp8") and hasattr(module, "weight_scale"):
        w = module.weight_fp8.float() * module.weight_scale.float()
        return w.to(torch.bfloat16).contiguous()
    return module.weight.detach().to(torch.bfloat16).contiguous()


def pack_fc_weight_local(
    draft_model: nn.Module,
    *,
    tp_rank: int,
    tp_size: int,
    all_gather_fn=None,
) -> torch.Tensor:
    """Extract this TP rank's output-sharded ``fc`` weight ``[n_caps, H, HL]`` bf16 (K-major).

    Handles all four ``DFlashDraftModel.fc`` layouts:
      1. ``RowParallelLinear`` (input-sharded): all-gathers along input dim, then slices output ``HL``.
      2. ``ColumnParallelLinear`` (output-sharded): already ``[HL, n_caps * H]``.
      3. ``nn.Linear`` with ``draft_model.fc_tp_columns`` (output-sharded): already ``[HL, n_caps * H]``.
      4. Replicated ``nn.Linear`` / ``ReplicatedLinear``: slices output rows ``[tp_rank * HL : (tp_rank + 1) * HL]``.

    Args:
      draft_model: ``DFlash2DraftModel`` instance.
      tp_rank: Local TP rank.
      tp_size: TP world size.
      all_gather_fn: Optional ``(tensor, dim) -> tensor`` collective (defaults to SGLang TP all-gather).

    Returns:
      K-major bf16 tensor of shape ``[n_caps, H, HL]``.
    """
    from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear

    fc = draft_model.fc
    hidden = int(draft_model.config.hidden_size)
    hl = hidden // tp_size
    n_caps = int(draft_model.num_context_features)
    w_raw = _extract_linear_weight_bf16(fc)

    if isinstance(fc, RowParallelLinear):
        if all_gather_fn is None:
            from sglang.srt.distributed import tensor_model_parallel_all_gather

            all_gather_fn = tensor_model_parallel_all_gather
        w_full = all_gather_fn(w_raw.contiguous(), dim=1) if tp_size > 1 else w_raw
        w_local = w_full[tp_rank * hl : (tp_rank + 1) * hl, :]
    elif (
        isinstance(fc, ColumnParallelLinear)
        or getattr(draft_model, "fc_tp_columns", None) is not None
    ):
        w_local = w_raw
    else:
        w_local = w_raw[tp_rank * hl : (tp_rank + 1) * hl, :]

    if tuple(w_local.shape) != (hl, n_caps * hidden):
        raise ValueError(
            f"Unexpected local fc weight shape {tuple(w_local.shape)}, "
            f"expected {(hl, n_caps * hidden)}"
        )
    # [HL, n_caps * H] -> [HL, n_caps, H] -> [n_caps, H, HL] (K-major per capture)
    return w_local.view(hl, n_caps, hidden).permute(1, 2, 0).contiguous()


def pack_grouped_conv_weights(
    conv: nn.Module,
    *,
    tp_rank: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack one ``DFlashGroupedConv`` module into K-major ``wkp`` and base kernels.

    ``DFlashGroupedConv.kernel_projection`` outputs ``[T, 2 * taps * num_groups]``
    reshaped to ``[T, 2, taps, num_groups]`` (side 0 = input conv, side 1 = output conv).
    Each TP rank owns ``g_local = num_groups // tp_size`` consecutive groups, producing
    ``d0 [R, taps * g_local]`` (side 0) and ``d1 [R, taps * g_local]`` (side 1).

    Args:
      conv: ``DFlashGroupedConv`` module with ``taps == 2`` and ``group_size == 16``.
      tp_rank: Local TP rank.
      tp_size: TP world size.

    Returns:
      Tuple ``(wkp_kn [H, 256] bf16, base0 [2, H] bf16, base1 [2, HL] bf16)``.
    """
    taps = int(conv.taps)
    num_groups = int(conv.num_groups)
    group_size = int(conv.group_size)
    hidden = num_groups * group_size
    if num_groups % tp_size != 0:
        raise ValueError(
            f"num_groups={num_groups} must be divisible by tp_size={tp_size}"
        )
    g_local = num_groups // tp_size
    hl = hidden // tp_size

    w_proj = _extract_linear_weight_bf16(conv.kernel_projection)
    w_4d = w_proj.view(2, taps, num_groups, hidden)
    g0, g1 = tp_rank * g_local, (tp_rank + 1) * g_local
    # Columns 0..127: side=0 (tap=0 groups g0..g1, then tap=1 groups g0..g1)
    # Columns 128..255: side=1 (tap=0 groups g0..g1, then tap=1 groups g0..g1)
    w_d0 = w_4d[0, :, g0:g1, :].reshape(taps * g_local, hidden)
    w_d1 = w_4d[1, :, g0:g1, :].reshape(taps * g_local, hidden)
    wkp_kn = torch.cat([w_d0, w_d1], dim=0).t().contiguous()

    base = conv.base_kernel.detach().to(torch.bfloat16)  # [2, taps, H]
    base0 = base[0].contiguous()  # [taps, H]
    base1 = base[1, :, tp_rank * hl : (tp_rank + 1) * hl].contiguous()  # [taps, HL]
    return wkp_kn, base0, base1


def resolve_target_lm_dtype(lm_head: nn.Module, requested: str) -> str:
    """Resolve the target verify head precision; ``"auto"`` keeps the target's own.

    Verify must score with the head the target serves, or close greedy decisions can
    flip: a target with ``TpuFp8LmHeadMethod`` buffers verifies in FP8, a BF16 target
    in BF16. ``"fp8"`` / ``"bf16"`` override.
    """
    if requested != "auto":
        return requested
    has_fp8 = hasattr(lm_head, "fp8_w8k") and hasattr(lm_head, "fp8_scale")
    return "fp8" if has_fp8 else "bf16"


def pack_lm_head_weights(
    lm_head: nn.Module,
    *,
    target_lm_dtype: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int, int]:
    """Pack a ``ParallelLMHead`` shard into chunked ``[LM_CHUNKS, H, 1024]`` FP8 (+ optional BF16).

    Reuses ``TpuFp8LmHeadMethod``'s pre-quantized ``fp8_w8k`` / ``fp8_scale`` when present;
    otherwise quantizes ``lm_head.weight`` in bounded chunks. Columns beyond
    ``num_org_vocab`` are zero-padded so padded lanes never contribute NaNs.

    Args:
      lm_head: Target ``ParallelLMHead`` (already unwrapped from LoRA).
      target_lm_dtype: ``"fp8"`` or ``"bf16"`` (for Stage 1 target projection; Stage 4
        draft projection uses the FP8 table unless ``draft_lm_dtype="nvfp4"``).

    Returns:
      Tuple ``(lm_fp8 [C, H, 1024], lm_fp8_s [S_rows, 1024], lm_bf16 [C, 2, H//2, 1024] | None,
      vocab_start, num_org_vocab, vocab_pad)``.
    """
    shard = getattr(lm_head, "shard_indices", None)
    w_param = getattr(lm_head, "weight", None)
    has_fp8 = hasattr(lm_head, "fp8_w8k") and hasattr(lm_head, "fp8_scale")
    if w_param is not None:
        w_bf16 = w_param.detach()
        v_rows, hidden = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        device = w_bf16.device
    elif has_fp8:
        w_bf16 = None
        hidden, v_rows = int(lm_head.fp8_w8k.shape[0]), int(lm_head.fp8_w8k.shape[1])
        device = lm_head.fp8_w8k.device
    else:
        raise AttributeError(
            "lm_head must expose either 'weight' or ('fp8_w8k', 'fp8_scale')"
        )
    if target_lm_dtype == "bf16" and w_bf16 is None:
        raise ValueError(
            "target_lm_dtype='bf16' requires lm_head.weight, but only FP8 buffers "
            "(fp8_w8k, fp8_scale) are present"
        )
    if shard is not None:
        vocab_start = int(shard.org_vocab_start_index)
        num_org_vocab = int(shard.num_org_elements)
    else:
        vocab_start = 0
        num_org_vocab = v_rows

    lm_chunks = math.ceil(num_org_vocab / LM_TILE_COLS)
    vocab_pad = lm_chunks * LM_TILE_COLS
    lm_s_rows = ((lm_chunks + TPU_SUBLANES - 1) // TPU_SUBLANES) * TPU_SUBLANES

    if has_fp8:
        w8k_src = lm_head.fp8_w8k[:, :num_org_vocab]
        sc_src = lm_head.fp8_scale[:, :num_org_vocab].float()
        if vocab_pad > num_org_vocab:
            pad_c = vocab_pad - num_org_vocab
            w8k = torch.cat(
                [
                    w8k_src,
                    torch.zeros(
                        (hidden, pad_c), dtype=torch.float8_e4m3fn, device=device
                    ),
                ],
                dim=1,
            )
            sc = torch.cat(
                [sc_src, torch.zeros((1, pad_c), dtype=torch.float32, device=device)],
                dim=1,
            )
        else:
            w8k = w8k_src.contiguous()
            sc = sc_src.contiguous()
    else:
        cols, scales = [], []
        for v0 in range(0, num_org_vocab, _LM_QUANT_ROWS):
            v1 = min(v0 + _LM_QUANT_ROWS, num_org_vocab)
            wk = w_bf16[v0:v1].t().float()
            s = (wk.abs().amax(dim=0) / _FP8_E4M3_MAX).clamp_min(1e-12)
            cols.append(
                (wk / s).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            )
            scales.append(s)
        if vocab_pad > num_org_vocab:
            pad_c = vocab_pad - num_org_vocab
            cols.append(
                torch.zeros((hidden, pad_c), dtype=torch.float8_e4m3fn, device=device)
            )
            scales.append(torch.zeros((pad_c,), dtype=torch.float32, device=device))
        w8k = torch.cat(cols, dim=1)
        sc = torch.cat(scales, dim=0).unsqueeze(0)

    # Fresh leaf tensors (torch_tpu 0.2 avoids re-materialization on leaf PJRT buffers).
    lm_fp8 = (
        w8k.view(hidden, lm_chunks, LM_TILE_COLS).permute(1, 0, 2).contiguous().clone()
    )
    sc_chunks = sc.view(lm_chunks, LM_TILE_COLS)
    if lm_s_rows > lm_chunks:
        sc_chunks = torch.cat(
            [
                sc_chunks,
                torch.zeros(
                    (lm_s_rows - lm_chunks, LM_TILE_COLS),
                    dtype=torch.float32,
                    device=device,
                ),
            ],
            dim=0,
        )
    lm_fp8_s = sc_chunks.contiguous().clone()

    lm_bf16 = None
    if target_lm_dtype == "bf16":
        wk_bf = w_bf16[:num_org_vocab].to(torch.bfloat16).t().contiguous()
        if vocab_pad > num_org_vocab:
            wk_bf = torch.cat(
                [
                    wk_bf,
                    torch.zeros(
                        (hidden, vocab_pad - num_org_vocab),
                        dtype=torch.bfloat16,
                        device=device,
                    ),
                ],
                dim=1,
            )
        # [H, C * 1024] -> [2, H//2, C, 1024] -> [C, 2, H//2, 1024]
        lm_bf16 = (
            wk_bf.view(2, hidden // 2, lm_chunks, LM_TILE_COLS)
            .permute(2, 0, 1, 3)
            .contiguous()
            .clone()
        )

    return lm_fp8, lm_fp8_s, lm_bf16, vocab_start, num_org_vocab, vocab_pad


def pack_draft_lm_head_nvfp4(
    lm_head: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a ``ParallelLMHead`` shard into chunked NVFP4 for Stage-4 draft logits.

    Quantizes each ``LM_TILE_COLS`` (1024) vocab column slab along ``K = hidden`` with
    ``qblock = 256`` (matching ``_dot_fp4`` in ``kernel.py``). Padded tail columns in
    ``[num_org_vocab, vocab_pad)`` are explicitly zero-filled in both nibbles and scales.

    Args:
      lm_head: Target ``ParallelLMHead`` (already unwrapped from LoRA).

    Returns:
      Tuple ``(lm_fp4 [LM_CHUNKS, hidden // 8, 1024] int32,
      lm_fp4_s [LM_CHUNKS, hidden // 256, 1024] bfloat16)``.
    """
    shard = getattr(lm_head, "shard_indices", None)
    w_param = getattr(lm_head, "weight", None)
    if w_param is not None:
        w_bf16 = w_param.detach()
        v_rows, hidden = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        device = w_bf16.device
    elif hasattr(lm_head, "fp8_w8k") and hasattr(lm_head, "fp8_scale"):
        w_bf16 = None
        hidden, v_rows = int(lm_head.fp8_w8k.shape[0]), int(lm_head.fp8_w8k.shape[1])
        device = lm_head.fp8_w8k.device
    else:
        raise AttributeError(
            "lm_head must expose either 'weight' or ('fp8_w8k', 'fp8_scale')"
        )
    num_org_vocab = int(shard.num_org_elements) if shard is not None else v_rows
    lm_chunks = math.ceil(num_org_vocab / LM_TILE_COLS)

    q_chunks: list[torch.Tensor] = []
    s_chunks: list[torch.Tensor] = []
    for c in range(lm_chunks):
        v0 = c * LM_TILE_COLS
        v1 = min(v0 + LM_TILE_COLS, num_org_vocab)
        n_valid = v1 - v0
        if w_bf16 is not None:
            w_kn = w_bf16[v0:v1].t().contiguous()
        else:
            w_kn = (
                lm_head.fp8_w8k[:, v0:v1].float() * lm_head.fp8_scale[:, v0:v1].float()
            ).contiguous()
        if not bool(torch.isfinite(w_kn).all()):
            raise ValueError(
                f"Non-finite values in lm_head weights while packing NVFP4 chunk {c}"
            )
        qc, sc = quantize_nvfp4_block(w_kn, qblock=NVFP4_QBLOCK)
        if n_valid < LM_TILE_COLS:
            pad_c = LM_TILE_COLS - n_valid
            qc = torch.cat(
                [
                    qc,
                    torch.zeros(
                        (hidden // NVFP4_PACK, pad_c),
                        dtype=torch.int32,
                        device=device,
                    ),
                ],
                dim=1,
            )
            sc = torch.cat(
                [
                    sc,
                    torch.zeros(
                        (hidden // NVFP4_QBLOCK, pad_c),
                        dtype=torch.bfloat16,
                        device=device,
                    ),
                ],
                dim=1,
            )
        q_chunks.append(qc)
        s_chunks.append(sc)

    lm_fp4 = (
        torch.stack(q_chunks, dim=0)
        .contiguous()
        .clone(memory_format=torch.contiguous_format)
    )
    lm_fp4_s = (
        torch.stack(s_chunks, dim=0)
        .contiguous()
        .clone(memory_format=torch.contiguous_format)
    )
    return lm_fp4, lm_fp4_s


def pack_embed_weights(
    embed_module: nn.Module,
    *,
    mask_token_id: int,
    tp_rank: int,
    tp_size: int,
    all_reduce_fn=None,
) -> tuple[torch.Tensor, torch.Tensor, int, int, float]:
    """Prepare zero-copy vocab-sharded embedding weights and pre-gathered mask embedding.

    Keeps ``embed_tokens.weight`` vocab-sharded (avoiding a 395 MiB/rank reshard copy).
    If ``V_local`` is already divisible by 8 (25256 for Muse Spark at TP=8), the returned
    embedding tensor aliases ``embed_module.weight`` directly. Transparently unwraps
    Muse Spark Omni's ``_NormalizedEmbedding`` wrapper (weightless RMS norm on lookups)
    and returns its ``embed_norm_eps`` so the kernel applies the identical norm.

    Args:
      embed_module: ``VocabParallelEmbedding``, ``nn.Embedding``, or ``_NormalizedEmbedding``.
      mask_token_id: Draft mask token ID.
      tp_rank: Local TP rank.
      tp_size: TP world size.
      all_reduce_fn: Optional collective sum over TP (defaults to SGLang TP all-reduce).

    Returns:
      Tuple ``(embed_w [V_pad8, H] bf16, mask_emb [8, H] bf16, emb_start, emb_num, embed_norm_eps)``.
    """
    if hasattr(embed_module, "embed_norm"):
        raise NotImplementedError(
            "DFlash2 megakernel does not support weighted embedding norms (embed_norm)."
        )
    inner = getattr(embed_module, "_embedding", None)
    if inner is not None and hasattr(embed_module, "eps"):
        raw_embed = inner
        embed_norm_eps = float(embed_module.eps)
    else:
        raw_embed = embed_module
        embed_norm_eps = 0.0

    w = raw_embed.weight.detach()
    v_rows, hidden = int(w.shape[0]), int(w.shape[1])
    device = w.device
    shard = getattr(raw_embed, "shard_indices", None)
    if shard is not None:
        emb_start = int(shard.org_vocab_start_index)
        emb_num = int(shard.num_org_elements)
    elif tp_size > 1:
        # Replicated nn.Embedding: only rank 0 owns the range so AR sums exactly once.
        emb_start = 0
        emb_num = v_rows if tp_rank == 0 else 0
    else:
        emb_start = 0
        emb_num = v_rows

    if v_rows % TPU_SUBLANES == 0 and w.dtype == torch.bfloat16:
        embed_w = w
    else:
        pad = (TPU_SUBLANES - (v_rows % TPU_SUBLANES)) % TPU_SUBLANES
        w_bf = w.to(torch.bfloat16)
        embed_w = (
            torch.cat(
                [w_bf, torch.zeros((pad, hidden), dtype=torch.bfloat16, device=device)],
                dim=0,
            )
            .contiguous()
            .clone()
            if pad
            else w_bf.contiguous().clone()
        )

    # Pre-gather the single mask token embedding [1, H] across TP once at load time.
    mask_local = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
    if emb_start <= mask_token_id < emb_start + emb_num:
        mask_local[0].copy_(w[mask_token_id - emb_start].to(torch.bfloat16))
    if tp_size > 1:
        if all_reduce_fn is None:
            from sglang.srt.distributed import tensor_model_parallel_all_reduce

            all_reduce_fn = tensor_model_parallel_all_reduce
        mask_full = all_reduce_fn(mask_local)
    else:
        mask_full = mask_local

    if embed_norm_eps > 0.0:
        mf = mask_full.float()
        mask_full = (
            mf * torch.rsqrt(mf.pow(2).mean(dim=-1, keepdim=True) + embed_norm_eps)
        ).to(torch.bfloat16)

    # Tile to [8, H] so HBM->VMEM DMA reads a valid 8-sublane block.
    mask_emb = mask_full.expand(TPU_SUBLANES, hidden).contiguous().clone()
    return embed_w, mask_emb, emb_start, emb_num, embed_norm_eps


def pack_dflash2_weights(
    draft_model: nn.Module,
    target_model: nn.Module,
    *,
    mask_token_id: int,
    weight_dtype: str = "fp8",
    target_lm_dtype: str = "auto",
    draft_lm_dtype: str = "fp8",
    tp_rank: int = 0,
    tp_size: int = 8,
    all_gather_fn=None,
    all_reduce_fn=None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Extract and pack every weight tensor needed by the DFlash2 megakernel.

    Args:
      draft_model: Loaded ``DFlash2DraftModel`` with ``lm_head`` and ``embed_tokens`` attached.
      target_model: Loaded ``MuseSparkForConditionalGeneration`` target model.
      mask_token_id: Resolved DFlash mask token ID.
      weight_dtype: Draft projection quantization: ``"fp8"`` or ``"nvfp4"``.
      target_lm_dtype: Target LM head precision: ``"fp8"``, ``"bf16"``, or ``"auto"``
        (the target head's own; see ``resolve_target_lm_dtype``).
      draft_lm_dtype: Stage-4 draft LM head precision: ``"fp8"`` or ``"nvfp4"``.
      tp_rank: Local TP rank.
      tp_size: TP world size (must be 8 for serving).
      all_gather_fn: Optional TP all-gather hook for CPU tests.
      all_reduce_fn: Optional TP all-reduce hook for CPU tests.

    Returns:
      Tuple ``(weights_dict, meta_dict)`` where ``weights_dict`` holds fresh leaf tensors
      matching ``kernel.py``'s expected keys/shapes and ``meta_dict`` holds model geometry
      scalars for constructing ``DFlash2MKConfig`` and per-rank SMEM metadata.
    """
    from sglang.srt.layers.radix_attention import AttentionType
    from sglang.srt.lora.layers import unwrap_lora_layer

    if weight_dtype not in ("fp8", "nvfp4"):
        raise ValueError(f"Unsupported weight_dtype={weight_dtype!r}")
    if target_lm_dtype not in ("fp8", "bf16", "auto"):
        raise ValueError(f"Unsupported target_lm_dtype={target_lm_dtype!r}")
    if draft_lm_dtype not in ("fp8", "nvfp4"):
        raise ValueError(f"Unsupported draft_lm_dtype={draft_lm_dtype!r}")

    cfg = draft_model.config
    n_layers = len(draft_model.layers)
    hidden = int(cfg.hidden_size)
    hl = hidden // tp_size
    layer0 = draft_model.layers[0]
    attn0 = layer0.self_attn
    head_dim = int(attn0.head_dim)
    q_heads = int(attn0.num_heads)
    kv_heads = int(attn0.num_kv_heads)
    q_dim = int(attn0.q_size)
    kv_dim = int(attn0.kv_size)
    inter = int(cfg.intermediate_size)
    il = inter // tp_size
    n_wgu = il // WGU_HALF_COLS
    n_caps = int(draft_model.num_context_features)
    device = draft_model.norm.weight.device

    # Validate assumptions that cannot be silently bypassed.
    if getattr(cfg, "use_gemma_norm", False):
        raise NotImplementedError("DFlash2 megakernel does not support GemmaRMSNorm.")
    for l_idx, layer in enumerate(draft_model.layers):
        if layer.attention_conv is None or layer.mlp_conv is None:
            raise NotImplementedError(
                f"DFlash2 megakernel requires grouped convolutions on layer {l_idx}."
            )
        if layer.self_attn.attention_sink_bias is not None:
            raise NotImplementedError(
                f"DFlash2 megakernel does not support attention_sink_bias (layer {l_idx})."
            )
        if layer.self_attn.sliding_window_size <= 0:
            raise NotImplementedError(
                f"DFlash2 megakernel requires all-SWA draft layers, layer {l_idx} has "
                f"sliding_window_size={layer.self_attn.sliding_window_size}."
            )

    rotary = attn0.rotary_emb
    if not (
        getattr(rotary, "is_neox_style", False)
        and getattr(rotary, "rotary_dim", None) == head_dim
        and hasattr(rotary, "cos_sin_cache")
        and int(rotary.cos_sin_cache.shape[-1]) == head_dim
    ):
        raise NotImplementedError(
            f"DFlash2 megakernel requires NeoX RoPE over full head_dim, got {type(rotary).__name__}"
        )

    lm_head = unwrap_lora_layer(target_model.lm_head)
    target_lm_dtype = resolve_target_lm_dtype(lm_head, target_lm_dtype)
    lm_fp8, lm_fp8_s, lm_bf16, vocab_start, num_org_vocab, vocab_pad = (
        pack_lm_head_weights(lm_head, target_lm_dtype=target_lm_dtype)
    )
    lm_fp4, lm_fp4_s = (
        pack_draft_lm_head_nvfp4(lm_head) if draft_lm_dtype == "nvfp4" else (None, None)
    )
    embed_w, mask_emb, emb_start, emb_num, embed_norm_eps = pack_embed_weights(
        draft_model.embed_tokens,
        mask_token_id=mask_token_id,
        tp_rank=tp_rank,
        tp_size=tp_size,
        all_reduce_fn=all_reduce_fn,
    )

    # Norms [16, H] and qk_norms [16, D] (concatenated fresh, never mutated in place).
    norm_rows = (
        [
            layer.input_layernorm.weight.detach().to(torch.bfloat16)
            for layer in draft_model.layers
        ]
        + [
            layer.post_attention_layernorm.weight.detach().to(torch.bfloat16)
            for layer in draft_model.layers
        ]
        + [
            draft_model.norm.weight.detach().to(torch.bfloat16),
            draft_model.hidden_norm.weight.detach().to(torch.bfloat16),
        ]
    )
    norm_pad = (
        (len(norm_rows) + TPU_SUBLANES - 1) // TPU_SUBLANES
    ) * TPU_SUBLANES - len(norm_rows)
    if norm_pad:
        norm_rows.extend(
            [torch.zeros((hidden,), dtype=torch.bfloat16, device=device)] * norm_pad
        )
    norms = torch.stack(norm_rows, dim=0).contiguous().clone()

    qkn_rows = [
        layer.self_attn.q_norm.weight.detach().to(torch.bfloat16)
        for layer in draft_model.layers
    ] + [
        layer.self_attn.k_norm.weight.detach().to(torch.bfloat16)
        for layer in draft_model.layers
    ]
    qkn_pad = ((len(qkn_rows) + TPU_SUBLANES - 1) // TPU_SUBLANES) * TPU_SUBLANES - len(
        qkn_rows
    )
    if qkn_pad:
        qkn_rows.extend(
            [torch.zeros((head_dim,), dtype=torch.bfloat16, device=device)] * qkn_pad
        )
    qk_norms = torch.stack(qkn_rows, dim=0).contiguous().clone()

    # RoPE cos_sin_cache [max_position + 16, head_dim] float32 (16-row safety tail for DMA).
    cos_sin = rotary.cos_sin_cache.detach().to(torch.float32)
    max_position = int(cos_sin.shape[0])
    rope = (
        torch.cat(
            [cos_sin, torch.zeros((16, head_dim), dtype=torch.float32, device=device)],
            dim=0,
        )
        .contiguous()
        .clone()
    )

    # CandidateSelector weights (predecessor/successor codebooks are zero-copy when aligned to 16).
    selector = draft_model.candidate_selector
    sel_rank = int(selector.predecessor_codebook.shape[1])
    sel_topk = int(selector.top_k)
    sel_proj_w = (
        _extract_linear_weight_bf16(selector.hidden_projection).t().contiguous()
    )
    sel_proj = sel_proj_w.view(2, hidden // 2, sel_rank).contiguous().clone()

    def _pad_codebook(cb: torch.Tensor) -> torch.Tensor:
        cb_bf = cb.detach()
        rows = int(cb_bf.shape[0])
        pad = (16 - (rows % 16)) % 16
        if pad == 0 and cb_bf.dtype == torch.bfloat16 and cb_bf.is_contiguous():
            return cb_bf
        cb_bf = cb_bf.to(torch.bfloat16)
        if pad:
            cb_bf = torch.cat(
                [
                    cb_bf,
                    torch.zeros(
                        (pad, cb_bf.shape[1]), dtype=torch.bfloat16, device=device
                    ),
                ],
                dim=0,
            )
        return cb_bf.contiguous().clone()

    sel_pred = _pad_codebook(selector.predecessor_codebook)
    sel_succ = _pad_codebook(selector.successor_codebook)

    # Context feature projection fc: [n_caps, H, HL] bf16 K-major
    wfc_bf = pack_fc_weight_local(
        draft_model, tp_rank=tp_rank, tp_size=tp_size, all_gather_fn=all_gather_fn
    )

    # Per-layer weights in K-major bf16 before quantization.
    peers = peer_order_host(tp_rank, tp_size)
    base0_rows: list[torch.Tensor] = []
    base1_rows: list[torch.Tensor] = []
    wkp_bf_list: list[list[torch.Tensor]] = []
    wq_bf_list: list[torch.Tensor] = []
    wkv_bf_list: list[torch.Tensor] = []
    wo_peer_bf_list: list[list[torch.Tensor]] = []
    wgu_bf_list: list[list[torch.Tensor]] = []
    wd_peer_bf_list: list[list[torch.Tensor]] = []

    for layer in draft_model.layers:
        attn = layer.self_attn
        mlp = layer.mlp

        # Grouped convs: attention_conv (sublayer 0) then mlp_conv (sublayer 1).
        wkp_a, b0_a, b1_a = pack_grouped_conv_weights(
            layer.attention_conv, tp_rank=tp_rank, tp_size=tp_size
        )
        wkp_m, b0_m, b1_m = pack_grouped_conv_weights(
            layer.mlp_conv, tp_rank=tp_rank, tp_size=tp_size
        )
        wkp_bf_list.append([wkp_a, wkp_m])
        base0_rows.extend([b0_a[0], b0_a[1], b0_m[0], b0_m[1]])
        base1_rows.extend([b1_a[0], b1_a[1], b1_m[0], b1_m[1]])

        # QKV projection: [q_dim + 2 * kv_dim, H] -> K-major wq [H, q_dim], wkv [H, 2 * kv_dim]
        qkv_w = _extract_linear_weight_bf16(attn.qkv_proj)
        wq_kn = qkv_w[:q_dim].t().contiguous()
        wk_kn = qkv_w[q_dim : q_dim + kv_dim].t().contiguous()
        wv_kn = qkv_w[q_dim + kv_dim : q_dim + 2 * kv_dim].t().contiguous()
        if attn.v_scale is not None:
            wv_kn = (
                (wv_kn.float() * float(attn.v_scale)).to(torch.bfloat16).contiguous()
            )
        wq_bf_list.append(wq_kn)
        wkv_bf_list.append(torch.cat([wk_kn, wv_kn], dim=1).contiguous())

        # o_proj: [H, q_dim] -> K-major [q_dim, H] -> split by TP peers in diagonal-first order
        wo_kn = _extract_linear_weight_bf16(attn.o_proj).t().contiguous()  # [q_dim, H]
        wo_peers = [wo_kn[:, p * hl : (p + 1) * hl].contiguous() for p in peers]
        wo_peer_bf_list.append(wo_peers)

        # gate_up_proj: [2 * IL, H] -> n_wgu chunks of [H, 512 gate | 512 up]
        gu_w = _extract_linear_weight_bf16(mlp.gate_up_proj)
        gate_w, up_w = gu_w[:il], gu_w[il : 2 * il]
        chunks = [
            torch.cat(
                [
                    gate_w[c * WGU_HALF_COLS : (c + 1) * WGU_HALF_COLS],
                    up_w[c * WGU_HALF_COLS : (c + 1) * WGU_HALF_COLS],
                ],
                dim=0,
            )
            .t()
            .contiguous()
            for c in range(n_wgu)
        ]
        wgu_bf_list.append(chunks)

        # down_proj: [H, IL] -> K-major [IL, H] -> split by TP peers in diagonal-first order
        wd_kn = _extract_linear_weight_bf16(mlp.down_proj).t().contiguous()  # [IL, H]
        wd_peers = [wd_kn[:, p * hl : (p + 1) * hl].contiguous() for p in peers]
        wd_peer_bf_list.append(wd_peers)

    # Pad base0 / base1 to 32 rows (matches 16-row block indexing in kernel.py).
    base_pad = 32 - len(base0_rows)
    if base_pad < 0:
        raise ValueError(f"base kernel rows {len(base0_rows)} exceed 32")
    if base_pad:
        base0_rows.extend(
            [torch.zeros((hidden,), dtype=torch.bfloat16, device=device)] * base_pad
        )
        base1_rows.extend(
            [torch.zeros((hl,), dtype=torch.bfloat16, device=device)] * base_pad
        )
    base0 = torch.stack(base0_rows, dim=0).contiguous().clone()
    base1 = torch.stack(base1_rows, dim=0).contiguous().clone()

    # Stacked context KV projections: layers 0..3 -> [H, 1024], layer 4 -> [H, 256].
    wkv_ctx_q_bf = torch.cat(wkv_bf_list[:4], dim=1).contiguous()
    wkv_ctx_tail_bf = wkv_bf_list[4].contiguous()

    weights: dict[str, torch.Tensor] = {
        "lm_fp8": lm_fp8,
        "lm_fp8_s": lm_fp8_s,
        "norms": norms,
        "qk_norms": qk_norms,
        "base0": base0,
        "base1": base1,
        "embed": embed_w,
        "mask_emb": mask_emb,
        "rope": rope,
        "expand_128": build_conv_expand_matrix(
            int(layer0.attention_conv.group_size), device=device
        ),
        "sel_proj": sel_proj,
        "sel_pred": sel_pred,
        "sel_succ": sel_succ,
    }
    if lm_bf16 is not None:
        weights["lm_bf16"] = lm_bf16
    if lm_fp4 is not None and lm_fp4_s is not None:
        weights["lm_fp4"] = lm_fp4
        weights["lm_fp4_s"] = lm_fp4_s

    if weight_dtype == "fp8":
        sc_rows = sc_total_rows(n_layers, n_wgu, tp_size)
        sc_list = [
            torch.zeros((hl,), dtype=torch.float32, device=device)
            for _ in range(sc_rows)
        ]

        def _set_sc(row_idx: int, s: torch.Tensor) -> None:
            if s.numel() == hl:
                sc_list[row_idx] = s
            else:
                sc_list[row_idx] = torch.cat(
                    [
                        s,
                        torch.zeros(
                            (hl - s.numel(),), dtype=torch.float32, device=device
                        ),
                    ],
                    dim=0,
                )

        wfc_q = []
        for k in range(n_caps):
            q, s = quantize_fp8_channelwise(wfc_bf[k])
            wfc_q.append(q)
            _set_sc(k, s)
        weights["wfc"] = torch.stack(wfc_q, dim=0).contiguous().clone()

        q_ctx_q, s_ctx_q = quantize_fp8_channelwise(wkv_ctx_q_bf)
        q_ctx_t, s_ctx_t = quantize_fp8_channelwise(wkv_ctx_tail_bf)
        weights["wkv_ctx_q"] = q_ctx_q.clone()
        weights["wkv_ctx_tail"] = q_ctx_t.clone()
        _set_sc(SC_HEADER_ROWS - 3, s_ctx_q)  # row 5
        _set_sc(SC_HEADER_ROWS - 2, s_ctx_t)  # row 6

        wkp_all, wq_all, wkv_all, wo_all, wgu_all, wd_all = [], [], [], [], [], []
        for l_idx in range(n_layers):
            q_kp0, s_kp0 = quantize_fp8_channelwise(wkp_bf_list[l_idx][0])
            q_kp1, s_kp1 = quantize_fp8_channelwise(wkp_bf_list[l_idx][1])
            wkp_all.append(torch.stack([q_kp0, q_kp1], dim=0))
            _set_sc(sc_layer_row(l_idx, 0, n_wgu, tp_size), s_kp0)
            _set_sc(sc_layer_row(l_idx, 1, n_wgu, tp_size), s_kp1)

            q_q, s_q = quantize_fp8_channelwise(wq_bf_list[l_idx])
            wq_all.append(q_q)
            _set_sc(sc_layer_row(l_idx, 2, n_wgu, tp_size), s_q)

            q_kv, s_kv = quantize_fp8_channelwise(wkv_bf_list[l_idx])
            wkv_all.append(q_kv)
            _set_sc(sc_layer_row(l_idx, 3, n_wgu, tp_size), s_kv)

            # Coalesced wo: 2 halves x 4 peers -> [2, 4 * Q_DIM, HL]
            wo_p_q = []
            for p_i in range(tp_size):
                qp, sp = quantize_fp8_channelwise(wo_peer_bf_list[l_idx][p_i])
                wo_p_q.append(qp)
                _set_sc(sc_layer_row(l_idx, 4 + p_i, n_wgu, tp_size), sp)
            wo_all.append(
                torch.stack(
                    [torch.cat(wo_p_q[:4], dim=0), torch.cat(wo_p_q[4:], dim=0)], dim=0
                )
            )

            # wgu: n_wgu chunks -> [n_wgu, H, 1024]
            wgu_l = []
            for c in range(n_wgu):
                qc, sc = quantize_fp8_channelwise(wgu_bf_list[l_idx][c])
                wgu_l.append(qc)
                _set_sc(sc_layer_row(l_idx, 4 + tp_size + c, n_wgu, tp_size), sc)
            wgu_all.append(torch.stack(wgu_l, dim=0))

            # Coalesced wd: 4 pairs x 2 peers -> [4, 2 * IL, HL]
            wd_p_q = []
            for p_i in range(tp_size):
                qp, sp = quantize_fp8_channelwise(wd_peer_bf_list[l_idx][p_i])
                wd_p_q.append(qp)
                _set_sc(
                    sc_layer_row(l_idx, 4 + tp_size + n_wgu + p_i, n_wgu, tp_size), sp
                )
            wd_all.append(
                torch.stack(
                    [torch.cat(wd_p_q[2 * i : 2 * i + 2], dim=0) for i in range(4)],
                    dim=0,
                )
            )

        weights["wkp"] = torch.stack(wkp_all, dim=0).contiguous().clone()
        weights["wq"] = torch.stack(wq_all, dim=0).contiguous().clone()
        weights["wkv"] = torch.stack(wkv_all, dim=0).contiguous().clone()
        weights["wo"] = torch.stack(wo_all, dim=0).contiguous().clone()
        weights["wgu"] = torch.stack(wgu_all, dim=0).contiguous().clone()
        weights["wd"] = torch.stack(wd_all, dim=0).contiguous().clone()
        weights["sc_fp8"] = torch.stack(sc_list, dim=0).contiguous().clone()
    else:
        # NVFP4 block-256 quantization.
        wfc_q, s_wfc = [], []
        for k in range(n_caps):
            q, s = quantize_nvfp4_block(wfc_bf[k])
            wfc_q.append(q)
            s_wfc.append(s)
        weights["wfc"] = torch.stack(wfc_q, dim=0).contiguous().clone()
        weights["s_wfc"] = torch.stack(s_wfc, dim=0).contiguous().clone()

        q_ctx_q, s_ctx_q = quantize_nvfp4_block(wkv_ctx_q_bf)
        q_ctx_t, s_ctx_t = quantize_nvfp4_block(wkv_ctx_tail_bf)
        weights["wkv_ctx_q"] = q_ctx_q.clone()
        weights["s_wkv_ctx_q"] = s_ctx_q.clone()
        weights["wkv_ctx_tail"] = q_ctx_t.clone()
        weights["s_wkv_ctx_tail"] = s_ctx_t.clone()

        wkp_all, s_wkp_all = [], []
        wq_all, s_wq_all = [], []
        wkv_all, s_wkv_all = [], []
        wo_all, s_wo_all = [], []
        wgu_all, s_wgu_all = [], []
        wd_all, s_wd_all = [], []

        for l_idx in range(n_layers):
            q0, s0 = quantize_nvfp4_block(wkp_bf_list[l_idx][0])
            q1, s1 = quantize_nvfp4_block(wkp_bf_list[l_idx][1])
            wkp_all.append(torch.stack([q0, q1], dim=0))
            s_wkp_all.append(torch.stack([s0, s1], dim=0))

            qq, sq = quantize_nvfp4_block(wq_bf_list[l_idx])
            wq_all.append(qq)
            s_wq_all.append(sq)

            qkv, skv = quantize_nvfp4_block(wkv_bf_list[l_idx])
            wkv_all.append(qkv)
            s_wkv_all.append(skv)

            wo_pq, wo_ps = zip(
                *(quantize_nvfp4_block(w) for w in wo_peer_bf_list[l_idx])
            )
            wo_all.append(
                torch.stack(
                    [torch.cat(wo_pq[:4], dim=0), torch.cat(wo_pq[4:], dim=0)], dim=0
                )
            )
            # 4 peers x (Q_DIM // 256 = 4) qblocks = 16 rows (multiple of 8).
            s_wo_all.append(
                torch.stack(
                    [torch.cat(wo_ps[:4], dim=0), torch.cat(wo_ps[4:], dim=0)], dim=0
                )
            )

            wgu_lq, wgu_ls = zip(*(quantize_nvfp4_block(w) for w in wgu_bf_list[l_idx]))
            wgu_all.append(torch.stack(wgu_lq, dim=0))
            s_wgu_all.append(torch.stack(wgu_ls, dim=0))

            wd_pq, wd_ps = zip(
                *(quantize_nvfp4_block(w) for w in wd_peer_bf_list[l_idx])
            )
            wd_all.append(
                torch.stack(
                    [torch.cat(wd_pq[2 * i : 2 * i + 2], dim=0) for i in range(4)],
                    dim=0,
                )
            )
            # 2 peers x (IL // 256) qblocks -> pad rows up to 32 (multiple of 8) for DMA.
            pair_s = []
            for i in range(4):
                ps = torch.cat(wd_ps[2 * i : 2 * i + 2], dim=0)
                if ps.shape[0] < 32:
                    ps = torch.cat(
                        [
                            ps,
                            torch.zeros(
                                (32 - ps.shape[0], hl),
                                dtype=torch.bfloat16,
                                device=device,
                            ),
                        ],
                        dim=0,
                    )
                pair_s.append(ps)
            s_wd_all.append(torch.stack(pair_s, dim=0))

        weights["wkp"] = torch.stack(wkp_all, dim=0).contiguous().clone()
        weights["s_wkp"] = torch.stack(s_wkp_all, dim=0).contiguous().clone()
        weights["wq"] = torch.stack(wq_all, dim=0).contiguous().clone()
        weights["s_wq"] = torch.stack(s_wq_all, dim=0).contiguous().clone()
        weights["wkv"] = torch.stack(wkv_all, dim=0).contiguous().clone()
        weights["s_wkv"] = torch.stack(s_wkv_all, dim=0).contiguous().clone()
        weights["wo"] = torch.stack(wo_all, dim=0).contiguous().clone()
        weights["s_wo"] = torch.stack(s_wo_all, dim=0).contiguous().clone()
        weights["wgu"] = torch.stack(wgu_all, dim=0).contiguous().clone()
        weights["s_wgu"] = torch.stack(s_wgu_all, dim=0).contiguous().clone()
        weights["wd"] = torch.stack(wd_all, dim=0).contiguous().clone()
        weights["s_wd"] = torch.stack(s_wd_all, dim=0).contiguous().clone()

    # Read target and draft logit scaling / softcap parameters.
    target_text_cfg = getattr(
        target_model, "text_config", getattr(target_model, "config", None)
    )
    target_output_mult = float(
        getattr(target_text_cfg, "output_multiplier", 1.0) or 1.0
    )
    target_softcap = float(
        getattr(target_text_cfg, "final_logit_softcapping", 0.0) or 0.0
    )
    draft_cfg = draft_model.draft_config
    draft_output_mult = float(getattr(draft_cfg, "output_multiplier", 1.0) or 1.0)
    draft_softcap = float(getattr(draft_cfg, "final_logit_softcapping", 0.0) or 0.0)

    # SWA window size: sliding_window_size = window - 1 on RadixAttention (e.g., 2047 -> 2048).
    swa_window = int(getattr(cfg, "sliding_window", attn0.sliding_window_size + 1))

    meta: dict[str, Any] = {
        "n_layers": n_layers,
        "hidden": hidden,
        "inter": inter,
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "n_caps": n_caps,
        "window": swa_window,
        "vocab_size": int(getattr(lm_head, "org_vocab_size", cfg.vocab_size)),
        "vocab_pad": vocab_pad,
        "embed_rows": int(embed_w.shape[0]),
        "max_position": max_position,
        "mask_token_id": int(mask_token_id),
        "conv_taps": int(layer0.attention_conv.taps),
        "conv_group_size": int(layer0.attention_conv.group_size),
        "sel_rank": sel_rank,
        "sel_topk": sel_topk,
        "is_causal": attn0.attn_type == AttentionType.DECODER,
        "rms_eps": float(getattr(cfg, "rms_norm_eps", 1e-6)),
        "embed_norm_eps": float(embed_norm_eps),
        "target_output_mult": target_output_mult,
        "target_softcap": target_softcap,
        "draft_output_mult": draft_output_mult,
        "draft_softcap": draft_softcap,
        "weight_dtype": weight_dtype,
        "target_lm_dtype": target_lm_dtype,
        "draft_lm_dtype": draft_lm_dtype,
        # Per-rank SMEM scalars (may differ across TP ranks under uneven vocab shards).
        "tp_rank": tp_rank,
        "tp_size": tp_size,
        "vocab_start": vocab_start,
        "num_org_vocab": num_org_vocab,
        "emb_start": emb_start,
        "emb_num": emb_num,
    }
    return weights, meta
