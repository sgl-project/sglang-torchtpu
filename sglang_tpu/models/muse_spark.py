# SPDX-License-Identifier: Apache-2.0
"""Muse Spark text decoder on TPU.

Each layer is ``pre-norm -> gated attention -> post-norm -> gated residual``, then
the same around a compressed MoE: ``pre_expert_proj`` maps the hidden state to
``moe_hidden_size``, experts run in that space, each expert output is
RMS-normalized before the router-weighted sum, and ``post_expert_proj`` maps the
result back. The residual stream is kept in fp32.

NVFP4 experts run through the Pallas fused-RS kernel, which applies the
post-expert norm, the weighted combine and the cross-rank reduction. The BF16
experts of the first and last layer are quantized to FP8 on host at load and take
the FP8 fused-RS kernel. The opt-in
``SGLANG_TPU_ENABLE_MUSE_BF16_FIRST_LAST_LAYER_EXPERTS`` keeps them BF16 on
fused-RS when supported, otherwise the BF16 grouped GEMM and
``_combine_slots`` do those steps. This module is the text decoder; ``muse_spark_omni`` adds
the vision tower on top of it and is the registered architecture. Audio tower
weights are skipped.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import os
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.configs.muse_spark import MuseSparkConfig, MuseSparkTextConfig
from sglang.srt.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.layers.aux_hidden_states import AUX_HIDDEN_STATES_PROXY_KEY
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod, fp8_dtype
from sglang.srt.layers.quantization.modelopt_quant import ModelOptQuantConfig
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.utils import PPMissingLayer, copy_or_rebind_param
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
    PPProxyTensors,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_disagg, get_parallel, process_model_config
from sglang_tpu.decode_qkv_epilogue_tpu import (
    can_use_muse_decode_qkv_epilogue,
    can_use_muse_decode_rope_step,
    get_decode_rope_step_op,
    muse_decode_fused_qkv_attn,
    warm_decode_qkv_epilogue_ops,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.expert_loading import _wait_for
from sglang_tpu.fp8_moe import (
    _free_replaced_storage,
    has_kn_weight,
    resolve_kn_weight,
)
from sglang_tpu.fp8_moe_fused_rs import apply_fp8_fused_rs, prepare_fp8_fused_rs

logger = logging.getLogger(__name__)

# Everything else in the checkpoint belongs to the vision and audio towers.
_TEXT_PREFIX = "model.language_model."
# Static activation scales; the NVFP4 experts run weight-only (W4A16) on TPU.
_UNUSED_SUFFIXES = (".gate_up_proj_input_scale", ".down_proj_input_scale")
# Checkpoint suffix -> parameter suffix, first match wins.
_RENAMES = (
    (".experts.gate_up_proj_weight_scale_2", ".experts.w13_weight_scale_2"),
    (".experts.gate_up_proj_weight_scale", ".experts.w13_weight_scale"),
    (".experts.gate_up_proj", ".experts.w13_weight"),
    (".experts.down_proj_weight_scale_2", ".experts.w2_weight_scale_2"),
    (".experts.down_proj_weight_scale", ".experts.w2_weight_scale"),
    (".experts.down_proj", ".experts.w2_weight"),
    (".experts.post_expert_norm.weight", ".post_expert_norm.weight"),
    (".gate.e_score_correction_bias", ".e_score_correction_bias"),
)
_QKV_SHARDS = ((".q_proj.", "q"), (".k_proj.", "k"), (".v_proj.", "v"))
# The fused-RS kernels apply ``rms_norm((w + 1) * x, 1e-8)`` per expert slot.
_FUSED_RS_POST_EXPERT_NORM_EPS = 1e-8
# Sigmoid router scores are renormalized over the top-k with this epsilon.
_ROUTE_EPS = 1e-15


def _env_get(name: str, default):
    """Read an optional env descriptor from ``tpu_envs`` (tolerant of minimal test mocks)."""
    field = getattr(tpu_envs, name, None)
    return default if field is None else field.get()


def _free_param_storage(module: nn.Module, attr: str = "weight") -> None:
    """Replace ``module.<attr>`` with a zero-row parameter and drop its storage."""
    param = getattr(module, attr, None)
    if not isinstance(param, nn.Parameter):
        return
    old = param.data
    if old.shape[0] == 0 or old.device.type == "meta":
        return
    empty = torch.empty((0, *old.shape[1:]), dtype=old.dtype, device=old.device)
    setattr(module, attr, nn.Parameter(empty, requires_grad=False))
    _free_replaced_storage(old, getattr(module, attr).data)


def _decode_max_tokens() -> int:
    """Return max decode/verify token rows eligible for fused decode paths (256, 384, or 512)."""
    if bool(_env_get("SGLANG_TPU_MUSE_DECODE_B512", False)):
        return 512
    if bool(_env_get("SGLANG_TPU_MUSE_DECODE_B384", False)) or bool(
        _env_get("SGLANG_TPU_MUSE_VERIFY_BRIDGE_LIFT", False)
    ):
        return 384
    return 256


def _decode_pre_exp_fp4_scale() -> float:
    """Return validated Wave-AM-Dec Stage-5 FP4 activation scale (0.0 disables)."""
    raw = getattr(tpu_envs, "SGLANG_TPU_MUSE_DECODE_PRE_EXP_FP4_SCALE", None)
    val = float(raw.get() or 0.0) if raw is not None else 0.0
    if val < 0.0 or val > 6.0:
        raise ValueError(
            f"SGLANG_TPU_MUSE_DECODE_PRE_EXP_FP4_SCALE must be in [0.0, 6.0], got {val}"
        )
    return val


def _decode_bridge_max_tokens() -> int:
    """Return max token rows eligible for Wave-7/8 decode collective bridges."""
    max_dec = _decode_max_tokens()
    cap = max(384, max_dec)
    explicit = int(_env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS", 0) or 0)
    if explicit > 0:
        return min(explicit, cap)
    if max_dec >= 512:
        return 512
    if bool(_env_get("SGLANG_TPU_MUSE_VERIFY_BRIDGE_LIFT", False)):
        return 384
    return min(max_dec, 320)


def _step_c_kn_r0_min_tokens(tp: int) -> int:
    """Return min decode ``n_tok`` where Step (c) K=N drops to ``R=0`` (0 = disabled)."""
    raw = int(_env_get("SGLANG_TPU_MUSE_DECODE_KN_R0_MIN_TOKENS", -1))
    if raw < 0:
        return 384 if int(tp) == 16 else 0
    return raw


def _chip_sharded_decode_batches(
    tp: int,
    *,
    allow_b384: bool,
    allow_b512: bool,
    has_small_tp8_b32: bool = True,
    superkernel: bool = True,
    include_tp16_b128: bool = True,
) -> tuple[int, ...]:
    """Return supported chip-sharded decode batch sizes for ``tp`` (`B=512` TP in (8, 16))."""
    if tp == 8:
        tp8_b512 = (512,) if (allow_b512 and allow_b384) else ()
        if has_small_tp8_b32 and superkernel:
            return (32, 64, 128, 256, 384, *tp8_b512) if allow_b384 else (32, 64, 128, 256)
        if has_small_tp8_b32:
            return (32, 64, 256)
        return (64, 128, 256, 384, *tp8_b512) if allow_b384 else (64, 128, 256)
    if tp == 16:
        if superkernel:
            base: tuple[int, ...] = (64, 128, 256)
        elif include_tp16_b128:
            base = (128, 256)
        else:
            base = (64, 256)
        if allow_b512:
            return (*base, 384, 512)
        if allow_b384 and (superkernel or include_tp16_b128):
            return (*base, 384)
        return base
    return ()


def _can_use_bridge_qkv_epi(
    n_tok: int,
    attn_mod: object,
    cos_sin_step: Optional[torch.Tensor],
    forward_batch: object,
    *,
    max_tok: Optional[int] = None,
) -> bool:
    """True when Bridge 2b / L0 can fuse QKV RMSNorm + RoPE/NoPE + FP8 KV quant in-VMEM."""
    if forward_batch is None or attn_mod is None:
        return False
    qkv_dim = attn_mod.q_size + 2 * attn_mod.kv_size
    if max_tok is None:
        max_dec = _decode_max_tokens()
        max_tok = max_dec if (qkv_dim in (640, 1280) or max_dec <= 384) else 384
    verify_ok = forward_batch.forward_mode.is_target_verify() and bool(
        _env_get("SGLANG_TPU_MUSE_KERNEL_VERIFY_RPA_FAST", False)
    )
    allow_small_qkv_epi = os.environ.get(
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI_SMALL", "1"
    ) not in ("0", "false", "False")
    valid_qkv_tok = (
        (n_tok == 8 or (16 <= n_tok <= max_tok and n_tok % 16 == 0))
        if allow_small_qkv_epi
        else (32 <= n_tok <= max_tok and n_tok % 32 == 0)
    )
    valid_qkv_geom = (qkv_dim == 1280 and attn_mod.q_size == 1024) or (
        qkv_dim == 640
        and attn_mod.q_size == 512
        and bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI.get())
    )
    if (
        not getattr(attn_mod, "decode_qkv_epilogue", False)
        or not (forward_batch.forward_mode.is_decode() or verify_ok)
        or not valid_qkv_geom
        or not valid_qkv_tok
    ):
        return False
    if getattr(attn_mod, "rotary_emb", None) is not None and cos_sin_step is None:
        return False
    from sglang_tpu.decode_qkv_epilogue_tpu import _resolve_decode_attn_backend

    backend = _resolve_decode_attn_backend(forward_batch)
    fn = getattr(backend, "can_forward_decode_prepared", None)
    return bool(fn is not None and fn(attn_mod.attn, forward_batch))


def _parse_duo_layer_ordinals(spec: str, num_full_layers: int) -> set[int]:
    """Parse Full-layer 0-based ordinals (supports ``+``, ``-``, ``.``, ``:``, and ``a..b`` ranges)."""
    out: set[int] = set()
    # Replace ``..`` temporarily with a range sentinel so single ``.`` acts as a separator.
    marked = spec.replace("..", "\x00")
    for ch in ("+", "-", ".", ":"):
        marked = marked.replace(ch, " ")
    for item in marked.split():
        if "\x00" in item:
            lo_s, hi_s = item.split("\x00", 1)
            if lo_s.isdigit() and hi_s.isdigit():
                lo, hi = int(lo_s), int(hi_s)
                if hi < lo:
                    lo, hi = hi, lo
                for idx in range(lo, hi + 1):
                    if num_full_layers <= 0 or 0 <= idx < num_full_layers:
                        out.add(idx)
        elif item.isdigit():
            idx = int(item)
            if num_full_layers <= 0 or 0 <= idx < num_full_layers:
                out.add(idx)
    return out


def _resolve_step_c_layer_rpa_mode(
    raw_mode_str: str,
    *,
    is_swa: bool,
    full_layer_ord: Optional[int],
    num_full_layers: int,
) -> str:
    """Resolve effective per-layer ``rpa_mode_str`` with opt-in DuoAttention layer selection.

    Preserves ``raw_mode_str`` verbatim when no Duo tokens appear. Supports
    ``dec-rpa-w55`` tokens (``duo2k``, ``duo1k``, ``duos<N>``, ``duow<N>``) plus
    optional Full-layer selectors (``duokeep=<indices>``, ``duodrop=<indices>``,
    ``duomid5``, ``duomid7``). SWA layers and kept-dense Full layers strip Duo
    tokens so they stay unchanged.
    """
    raw = str(raw_mode_str).strip()
    if not raw or "duo" not in raw.lower():
        return raw

    raw_parts: list[str] = []
    for comma_seg in raw.split(","):
        for seg in comma_seg.split("_"):
            s = seg.strip()
            if s:
                raw_parts.append(s)

    base_parts: list[str] = []
    duo_parts: list[str] = []
    keep_set: Optional[set[int]] = None
    drop_set: Optional[set[int]] = None
    mid_keep_count = 0

    for tok in raw_parts:
        tl = tok.lower()
        if tl in ("duomid5", "duonmid5"):
            mid_keep_count = 5
            continue
        if tl in ("duomid7", "duonmid7"):
            mid_keep_count = 7
            continue
        if tl.startswith("duokeep"):
            spec = tl[len("duokeep") :].lstrip("=:")
            parsed = _parse_duo_layer_ordinals(spec, num_full_layers)
            keep_set = parsed if keep_set is None else (keep_set | parsed)
            continue
        if tl.startswith("duodrop"):
            spec = tl[len("duodrop") :].lstrip("=:")
            parsed = _parse_duo_layer_ordinals(spec, num_full_layers)
            drop_set = parsed if drop_set is None else (drop_set | parsed)
            continue
        if (
            tl in ("duo2k", "duo1k")
            or (tl.startswith("duos") and tl[4:].isdigit())
            or (tl.startswith("duow") and tl[4:].isdigit())
        ):
            duo_parts.append(tok)
            continue
        base_parts.append(tok)

    if is_swa or not duo_parts:
        return ",".join(base_parts)

    use_duo = True
    if full_layer_ord is not None:
        if keep_set is not None and full_layer_ord in keep_set:
            use_duo = False
        if drop_set is not None and full_layer_ord not in drop_set:
            use_duo = False
        if mid_keep_count > 0 and num_full_layers > mid_keep_count:
            mid_lo = (num_full_layers - mid_keep_count) // 2
            mid_hi = mid_lo + mid_keep_count
            if mid_lo <= full_layer_ord < mid_hi:
                use_duo = False
    elif drop_set is not None:
        use_duo = False

    return ",".join([*base_parts, *duo_parts] if use_duo else base_parts)


def _as_1d_fp8_scale(scale: torch.Tensor) -> torch.Tensor:
    """Materialize FP8 weight scale as a fresh 1D ``(N,) float32`` storage-owned tensor.

    TorchTPU allocates 2D ``(1, N)`` tensors in HBM with ``{1,0:T(8,128)}`` (8 padded
    sublanes), whereas Pallas ``pltpu.VMEM`` expects ``{1,0:T(1,128)}``, forcing XLA to
    emit a synchronous ``copy`` op per scale (~290 ops / 0.41 ms per decode step).
    A storage-owned 1D ``(N,) float32`` tensor uses ``{0:T(1024)}`` and lowers
    ``s.reshape(1, N)`` inside ``shard_map`` with 0 synchronous ``copy`` ops.
    """
    if os.environ.get("SGLANG_TPU_MUSE_DECODE_1D_FP8_SCALES", "1").strip() in (
        "0",
        "false",
        "False",
    ):
        return scale
    from sglang_tpu.fp8_moe import _own_storage

    return _own_storage(scale.detach().reshape(-1).to(torch.float32).contiguous())


def _quest_step_c_k_summary(
    pool,
    layer_id: int,
    *,
    is_swa: bool,
    kv_layer_idx: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Return optional Quest ``k_summary`` buffer for Full layers when available."""
    if is_swa:
        return None
    from sglang_tpu import attention_pallas_rpa_base as _rpa_base

    q_fn = getattr(_rpa_base, "_fused_quest_k_summary_operand", None)
    return q_fn(pool, layer_id, kv_layer_idx) if q_fn is not None else None


def _kn_unarmed(reason: str) -> tuple[None, list]:
    """Log why ``SGLANG_TPU_MUSE_DECODE_STEP_C_KN`` stays off and return the off state."""
    logger.info("[STEP_C_KN] not armed: %s", reason)
    return None, []


def _quest_step_c_top_k() -> int:
    """Return configured Quest top-k threshold (0 if env flag missing or disabled)."""
    q_env = getattr(tpu_envs, "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K", None)
    return int(q_env.get()) if q_env is not None else 0


def _with_quest_rpa_mode(
    rpa_mode_str: str,
    *,
    is_swa: bool,
    quest_top_k: int,
    quest_subpage: Optional[bool] = None,
) -> str:
    """Append ``quest<K>`` or ``questsub<K>`` for Full layers when active and not overridden."""
    from sglang_tpu.attention_pallas_rpa_base import _with_quest_rpa_mode as _impl

    return _impl(
        rpa_mode_str,
        is_swa=is_swa,
        quest_top_k=quest_top_k,
        quest_subpage=quest_subpage,
    )


def _pair_weight_slice(w: torch.Tensor, *, expected_pair_cols: int) -> torch.Tensor:
    """Slice replicated full ``wpool``/``wunpool`` to this rank's pair half for W8 fallback callers."""
    if w.ndim != 2 or int(w.shape[1]) != 2 * expected_pair_cols:
        return w
    side = get_parallel().tp_rank & 1
    return w[:, side * expected_pair_cols : (side + 1) * expected_pair_cols].contiguous()


def _default_tpu7x_chipmate_xor() -> int:
    """Return the verified TPU7x intra-chip chipmate XOR bit (defaults to 1)."""
    try:
        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_ep_tp2 import (
            TPU7X_CHIPMATE_XOR,
        )

        return int(TPU7X_CHIPMATE_XOR)
    except ImportError:
        return 1


def _resolve_ep_tp2_coords(
    tp_rank: int, ep_size: int, *, chipmate_xor: Optional[int] = None
) -> Tuple[int, int]:
    """Map global ``tp_rank`` in ``[0, 2 * ep_size)`` to ``(chip_id, tp_half)``."""
    xor = _default_tpu7x_chipmate_xor() if chipmate_xor is None else int(chipmate_xor)
    if xor <= 0 or (xor & (xor - 1)) != 0:
        raise ValueError(f"chipmate_xor must be a positive power of two, got {xor}")
    bit = xor.bit_length() - 1
    tp_half = (tp_rank >> bit) & 1
    chip_id = ((tp_rank >> (bit + 1)) << bit) | (tp_rank & (xor - 1))
    if not (0 <= chip_id < ep_size):
        raise ValueError(
            f"tp_rank={tp_rank} with chipmate_xor={xor} maps outside ep_size={ep_size}"
        )
    return chip_id, tp_half


def _is_decode_ep_tp2_layout(parallel) -> bool:
    """Whether opt-in hybrid symmetric EP(P/2)xTP2 decode is enabled for this parallel layout."""
    return (
        bool(_env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_EP_TP2", False))
        and parallel.moe_tp_size == 2
        and parallel.moe_ep_size in (4, 8)
        and parallel.moe_ep_size * parallel.moe_tp_size == parallel.tp_size
        and getattr(parallel, "moe_dp_size", 1) == 1
    )


def _convert_gmm_v2_nvfp4_to_fused_rs_layout(layer: nn.Module) -> None:
    """Convert stock ``gmm_v2`` NVFP4 weights (``uint8`` + 4D scales) in place to
    fused-RS ``float4_e2m1fn_x2`` + 3D ``bfloat16`` scales for hybrid EPxTP2 decode."""
    from sglang_tpu.fp4_moe import (
        _materialize_packed_fp4,
        _transpose_packed_fp4,
    )
    from sglang_tpu.fp8_moe import _own_storage
    from sglang_tpu.fused_rs_sequence_parallel import (
        has_tpu_fused_rs_post_expert_norm,
        prepare_tpu_fused_rs_post_expert_norm,
    )

    if layer.w13_weight.dtype != torch.uint8:
        return
    if has_tpu_fused_rs_post_expert_norm(layer):
        prepare_tpu_fused_rs_post_expert_norm(layer)

    chunk_size = 4
    for name in ("w13_weight", "w2_weight"):
        old_w = getattr(layer, name).data
        old_s = getattr(layer, f"{name}_scale").data
        if old_w.dtype != torch.uint8 or old_w.ndim != 3:
            raise RuntimeError(
                f"Expected rank-3 uint8 gmm_v2 weight for {name}, "
                f"got {old_w.dtype} {tuple(old_w.shape)}"
            )
        w_chunks = []
        for e0 in range(0, old_w.shape[0], chunk_size):
            sub = old_w[e0 : e0 + chunk_size].permute(0, 2, 1).contiguous()
            w_chunks.append(_transpose_packed_fp4(sub))
        new_w_u8 = torch.cat(w_chunks, dim=0) if len(w_chunks) > 1 else w_chunks[0]
        del w_chunks
        new_w = _materialize_packed_fp4(new_w_u8)
        del new_w_u8
        s_3d = old_s.squeeze(2) if old_s.ndim == 4 and old_s.shape[2] == 1 else old_s
        if s_3d.ndim != 3:
            raise RuntimeError(
                f"Expected rank-3/4 scale for {name}_scale, got {tuple(old_s.shape)}"
            )
        new_s = _own_storage(s_3d.to(torch.bfloat16).contiguous())
        _wait_for(new_w, new_s)
        copy_or_rebind_param(layer, name, new_w)
        copy_or_rebind_param(layer, f"{name}_scale", new_s)
        _free_replaced_storage(old_w, getattr(layer, name).data)
        _free_replaced_storage(old_s, getattr(layer, f"{name}_scale").data)
        del old_w, old_s, new_w, new_s
    layer.__dict__["_tpu_ep_tp2_packed_fp4"] = True


def _format_nvfp4_replica_bank_from_raw(
    raw: dict[str, torch.Tensor],
    *,
    device: torch.device,
    compact_k256: bool = False,
    compact_block: Optional[int] = None,
    two_level_pow2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert raw checkpoint-format replica slices to fused-RS FP4 + bf16 scales."""
    from sglang_tpu.fp4_moe import (
        _fold_w13_global_scale,
        _materialize_packed_fp4,
        _transpose_packed_fp4,
    )
    from sglang_tpu.fp8_moe import _own_storage
    from sglang_tpu.moe.nvfp4_requant import (
        compact_nvfp4_blocks,
        compact_nvfp4_two_level_pow2,
    )

    eff_block = (
        int(compact_block)
        if compact_block is not None
        else (256 if compact_k256 else 0)
    )
    compact_fn = (
        compact_nvfp4_two_level_pow2
        if (two_level_pow2 and eff_block == 256)
        else compact_nvfp4_blocks
    )

    w13_w = raw["w13_weight"].to(device=device, copy=True)
    w13_s = raw["w13_weight_scale"].to(device=device, dtype=torch.float32, copy=True)
    if "w13_weight_scale_2" in raw:
        w13_s = _fold_w13_global_scale(
            w13_s, raw["w13_weight_scale_2"].to(device=device, copy=True)
        )
    w13_u8 = _transpose_packed_fp4(w13_w)
    w13_scale = _own_storage(w13_s.to(torch.bfloat16).permute(0, 2, 1).contiguous())
    if eff_block > 0:
        w13_u8, w13_scale, _, _ = compact_fn(w13_u8, w13_scale, eff_block)
    rep_w1 = _materialize_packed_fp4(w13_u8)

    w2_w = raw["w2_weight"].to(device=device, copy=True)
    w2_s = raw["w2_weight_scale"].to(device=device, dtype=torch.float32, copy=True)
    if "w2_weight_scale_2" in raw:
        w2_s = (
            w2_s
            * raw["w2_weight_scale_2"].to(
                device=device, dtype=torch.float32, copy=True
            )[:, None, None]
        )
    w2_u8 = _transpose_packed_fp4(w2_w)
    w2_scale = _own_storage(w2_s.to(torch.bfloat16).permute(0, 2, 1).contiguous())
    if eff_block > 0:
        w2_u8, w2_scale, _, _ = compact_fn(w2_u8, w2_scale, eff_block)
    rep_w2 = _materialize_packed_fp4(w2_u8)
    _wait_for(rep_w1, w13_scale, rep_w2, w2_scale)
    return rep_w1, w13_scale, rep_w2, w2_scale


def _format_fp8_replica_bank_from_raw(
    raw: dict[str, torch.Tensor],
    *,
    device: torch.device,
    scale_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize raw BF16 checkpoint replica slices ``[R, N, K]`` to per-expert FP8
    ``[R, K, N]`` + ``[R, 1, 1, N]`` scales matching ``_load_expert_stack`` + ``fp8_moe``."""
    from sglang_tpu.fp8_moe import _to_tpu_fp8_moe_scale_layout

    fp8_max = torch.finfo(fp8_dtype).max
    out_w: list[torch.Tensor] = []
    out_s: list[torch.Tensor] = []
    for key in ("w13_weight", "w2_weight"):
        src = raw[key].detach().cpu().to(torch.float32)
        scales = src.abs().amax(dim=(1, 2)).clamp(min=1e-12) / fp8_max
        q = (
            (src / scales[:, None, None])
            .clamp(min=-fp8_max, max=fp8_max)
            .to(fp8_dtype)
            .transpose(1, 2)
            .contiguous()
            .to(device=device, copy=True)
        )
        s = _to_tpu_fp8_moe_scale_layout(
            scales.to(device=device, dtype=scale_dtype, copy=True),
            int(q.shape[-1]),
        )
        out_w.append(q)
        out_s.append(s)
    _wait_for(out_w[0], out_s[0], out_w[1], out_s[1])
    return out_w[0], out_s[0], out_w[1], out_s[1]


def _format_fp8_raw_to_nvfp4_replica_bank(
    raw: dict[str, torch.Tensor],
    *,
    device: torch.device,
    block: int,
    two_level_pow2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize raw BF16 boundary replica slices ``[R, N, K]`` to NVFP4 ``block``."""
    from sglang_tpu.fp4_moe import _materialize_packed_fp4
    from sglang_tpu.moe.nvfp4_requant import (
        _quantize_wb_two_level_pow2,
        quantize_fp8_to_nvfp4_blocks,
    )

    fp8_w1, fp8_s1, fp8_w2, fp8_s2 = _format_fp8_replica_bank_from_raw(
        raw, device=device, scale_dtype=torch.float32
    )
    if two_level_pow2 and block == 256:
        e1, k1, n1 = fp8_w1.shape
        wf1 = fp8_w1.float() * fp8_s1.reshape(e1, 1, n1).float()
        c1, rep_s1, _ = _quantize_wb_two_level_pow2(wf1.reshape(e1, k1 // block, block, n1))
        e2, k2, n2 = fp8_w2.shape
        wf2 = fp8_w2.float() * fp8_s2.reshape(e2, 1, n2).float()
        c2, rep_s2, _ = _quantize_wb_two_level_pow2(wf2.reshape(e2, k2 // block, block, n2))
    else:
        c1, rep_s1, _, _ = quantize_fp8_to_nvfp4_blocks(fp8_w1, fp8_s1, block)
        c2, rep_s2, _, _ = quantize_fp8_to_nvfp4_blocks(fp8_w2, fp8_s2, block)
    rep_w1 = _materialize_packed_fp4(c1)
    rep_w2 = _materialize_packed_fp4(c2)
    _wait_for(rep_w1, rep_s1, rep_w2, rep_s2)
    return rep_w1, rep_s1, rep_w2, rep_s2


def _param_name(checkpoint_name: str) -> Optional[str]:
    """Model parameter for a checkpoint tensor, or None when the text decoder does not use it."""
    if checkpoint_name == "lm_head.weight":
        return checkpoint_name
    if not checkpoint_name.startswith(_TEXT_PREFIX):
        return None
    name = "model." + checkpoint_name.removeprefix(_TEXT_PREFIX)
    if name.endswith(_UNUSED_SUFFIXES):
        return None
    for old, new in _RENAMES:
        if name.endswith(old):
            return name.removesuffix(old) + new
    return name


def _layer_index(name: str) -> int:
    """Decoder layer index of a ``model.layers.<i>.`` parameter name, else -1."""
    if not name.startswith("model.layers."):
        return -1
    return int(name.split(".", 3)[2])


@functools.lru_cache(maxsize=None)
def _expert_placement(path: str) -> dict[int, torch.Tensor]:
    """Layer -> checkpoint expert id of each loaded expert (SGLANG_TPU_MUSE_KERNEL_EXPERT_PLACEMENT)."""
    if not path:
        return {}
    with open(path) as f:
        layers = json.load(f)["layers"]
    placement = {}
    for layer, ids in layers.items():
        order = torch.tensor(ids, dtype=torch.long)
        if not torch.equal(order.sort().values, torch.arange(order.numel())):
            raise ValueError(f"{path}: layer {layer} placement is not a permutation")
        placement[int(layer)] = order
    return placement


def _placed_expert_order(name: str, num_experts: int) -> Optional[torch.Tensor]:
    """Checkpoint expert id per loaded expert for this parameter's layer; None keeps the order."""
    if (
        tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_SKIP_EXPERT_PLACEMENT.get()
        and get_disagg().disaggregation_mode != "prefill"
    ):
        return None
    path = tpu_envs.SGLANG_TPU_MUSE_KERNEL_EXPERT_PLACEMENT.get()
    order = _expert_placement(path).get(_layer_index(name))
    if order is not None and order.numel() != num_experts:
        raise ValueError(
            f"{path}: {order.numel()} placed experts for {name} with {num_experts}"
        )
    return order


def _place_router_rows(name: str, loaded_weight: torch.Tensor) -> torch.Tensor:
    """Gate rows / score bias in the placed expert order, so routing picks the same experts."""
    if not name.endswith((".mlp.gate.weight", ".mlp.e_score_correction_bias")):
        return loaded_weight
    order = _placed_expert_order(name, loaded_weight.shape[0])
    if order is None:
        return loaded_weight
    return loaded_weight.index_select(0, order.to(loaded_weight.device))


def _to_interleaved_rope(weight: torch.Tensor, num_heads: int) -> torch.Tensor:
    """q/k projection rows from the checkpoint's half-split RoPE layout to interleaved pairs."""
    rows = weight.shape[0]
    return (
        weight.reshape(num_heads, 2, rows // num_heads // 2, *weight.shape[1:])
        .transpose(1, 2)
        .reshape(weight.shape)
        .contiguous()
    )


def _rms_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Weightless RMS normalization over the last dim, computed in fp32."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class MuseSparkRMSNorm(nn.Module):
    """RMSNorm with the checkpoint's gain conventions.

    ``gain_center`` is added to the stored weight (zero-centered gammas).
    ``scale_input`` applies the gain before normalizing, as the post-FFN and
    post-expert norms do; otherwise the gain scales the normalized output.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float,
        has_weight: bool = True,
        gain_center: float = 0.0,
        scale_input: bool = False,
    ):
        super().__init__()
        self.eps = eps
        self.gain_center = gain_center
        self.scale_input = scale_input
        self.weight = (
            nn.Parameter(torch.empty(hidden_size), requires_grad=False)
            if has_weight
            else None
        )
        # fp32 gain cached by precompute_gain() (SGLANG_TPU_MUSE_KERNEL_ENABLED).
        self.register_buffer("cached_gain", None, persistent=False)

    @torch.no_grad()
    def precompute_gain(self) -> None:
        """Caches gain() so decode stops recomputing `weight + center` every step."""
        if self.weight is not None:
            self.cached_gain = self.gain()

    def gain(self) -> Optional[torch.Tensor]:
        if self.cached_gain is not None:
            return self.cached_gain
        if self.weight is None:
            return None
        return self.weight.float() + self.gain_center

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gain = self.gain()
        if gain is not None and self.scale_input:
            return _rms_normalize(x.float() * gain, self.eps).to(x.dtype)
        out = _rms_normalize(x, self.eps)
        if gain is not None:
            out = out * gain
        return out.to(x.dtype)


class MuseSparkGatedResidual(nn.Module):
    """Norm-preserving gated residual: ``alpha * stream + beta * branch``.

    With ``s = gate / temperature``: ``beta = sigmoid(s)`` and
    ``alpha = sqrt(max(sigmoid(-s) * (1 + beta), eps))``, both per channel.
    """

    def __init__(self, dim: int, temperature: float, eps: float = 1e-3):
        super().__init__()
        self.temperature = temperature
        self.eps = eps
        self.gate = nn.Parameter(torch.empty(dim), requires_grad=False)
        self.register_buffer("alpha", torch.ones(dim), persistent=False)
        self.register_buffer("beta", torch.ones(dim), persistent=False)

    @torch.no_grad()
    def precompute_coefficients(self) -> None:
        scaled = self.gate.float() / self.temperature
        beta = torch.sigmoid(scaled)
        alpha = torch.sqrt(torch.clamp(torch.sigmoid(-scaled) * (1.0 + beta), self.eps))
        self.alpha = alpha.to(self.gate.device)
        self.beta = beta.to(self.gate.device)

    def forward(self, stream: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        return self.alpha * stream + self.beta * branch.to(stream.dtype)


class MuseSparkInterleavedRope(nn.Module):
    """GPT-J style (interleaved pairs) rotary embedding evaluated in fp32."""

    def __init__(self, head_dim: int, max_position: int, base: float):
        super().__init__()
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
        )
        angles = torch.arange(max_position, dtype=torch.float64)[:, None] * inv_freq
        # [max_position, head_dim // 2] each, fp32.
        self.register_buffer("cos", angles.cos().float(), persistent=False)
        self.register_buffer("sin", angles.sin().float(), persistent=False)
        self.head_dim = head_dim
        # SGLANG_TPU_MUSE_KERNEL_ENABLED: [ceil(N / 2), 2 * head_dim] rows of
        # [cos|sin of position 2i, cos|sin of 2i + 1]. The device keeps a [N, 32] f32
        # table position-minor, so a row gather relayouted both whole tables every step;
        # 128-lane rows (head_dim 64) are gathered in place.
        self.register_buffer("cos_sin_pairs", None, persistent=False)
        if tpu_envs.SGLANG_TPU_MUSE_KERNEL_ENABLED.get():
            # Built from fresh angles, not a view of cos/sin: a view buffer (even
            # cloned) is re-materialized on device every step (95 us).
            even = torch.arange(0, max_position, 2, dtype=torch.float64)
            odd = (even + 1).clamp(max=max_position - 1)
            even, odd = even[:, None] * inv_freq, odd[:, None] * inv_freq
            self.cos_sin_pairs = torch.cat(
                (even.cos(), even.sin(), odd.cos(), odd.sin()), dim=-1
            ).float()

    def _cos_sin_from_pairs(
        self, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Clamp keeps the old past-the-end behavior: such positions use the last row.
        positions = positions.clamp(max=self.cos.shape[0] - 1)
        rows = self.cos_sin_pairs.index_select(0, positions // 2)
        half = self.head_dim
        cos_sin = torch.where(
            (positions % 2 == 0)[:, None], rows[:, :half], rows[:, half:]
        ).unsqueeze(1)
        return cos_sin[..., : half // 2], cos_sin[..., half // 2 :]

    def _rotate(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = x.shape[0]
        pairs = x.float().view(num_tokens, -1, self.head_dim // 2, 2)
        even, odd = pairs[..., 0], pairs[..., 1]
        rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1)
        return rotated.view(x.shape).to(x.dtype)

    def forward(
        self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # [num_tokens, 1, head_dim // 2] broadcasts over heads.
        if self.cos_sin_pairs is not None:
            cos, sin = self._cos_sin_from_pairs(positions)
        else:
            cos = self.cos.index_select(0, positions).unsqueeze(1)
            sin = self.sin.index_select(0, positions).unsqueeze(1)
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin)


def _layer_tp_size(layer: nn.Module) -> int:
    """Return ``tp_size`` for a parallel linear layer or mock."""
    tp_size = getattr(layer, "tp_size", None)
    if tp_size is not None:
        return int(tp_size)
    tp_group = getattr(layer, "tp_group", None)
    if tp_group is not None:
        return int(get_group_rank_size(tp_group)[1])
    return int(get_parallel().attn_tp_size)


def _layer_tp_rank(layer: nn.Module) -> int:
    """Return ``tp_rank`` for a parallel linear layer or mock."""
    tp_rank = getattr(layer, "tp_rank", None)
    if tp_rank is not None:
        return int(tp_rank)
    tp_group = getattr(layer, "tp_group", None)
    if tp_group is not None:
        return int(get_group_rank_size(tp_group)[0])
    return int(get_parallel().attn_tp_rank)


class MuseSparkAttention(nn.Module):
    """QK-normed attention with a weightless output norm and a sigmoid output gate."""

    def __init__(
        self,
        config: MuseSparkTextConfig,
        layer_idx: int,
        rotary_emb: MuseSparkInterleavedRope,
        prefix: str,
    ):
        super().__init__()
        parallel = get_parallel()
        tp_size = parallel.attn_tp_size
        tp_rank = parallel.attn_tp_rank
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = max(1, config.num_key_value_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.norm_eps = config.rms_norm_eps
        self.decode_qkv_epilogue = tpu_envs.SGLANG_TPU_MUSE_DECODE_QKV_EPILOGUE.get()
        self.decode_attn_gate_fuse = bool(
            _env_get("SGLANG_TPU_MUSE_DECODE_ATTN_GATE_FUSE", False)
        )
        if self.decode_qkv_epilogue:
            warm_decode_qkv_epilogue_ops()
        self.query_scale = config.qk_scale_factor
        self.qkv_proj = QKVParallelLinear(
            hidden_size=config.hidden_size,
            head_size=self.head_dim,
            total_num_heads=config.num_attention_heads,
            total_num_kv_heads=config.num_key_value_heads,
            bias=False,
            quant_config=None,
            prefix=add_prefix("qkv_proj", prefix),
            parallel_group="attn_tp",
        )
        self.gate_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=config.num_attention_heads * self.head_dim,
            bias=False,
            gather_output=False,
            quant_config=None,
            prefix=add_prefix("gate_proj", prefix),
            parallel_group="attn_tp",
        )
        self.o_proj = RowParallelLinear(
            input_size=config.num_attention_heads * self.head_dim,
            output_size=config.hidden_size,
            bias=False,
            reduce_results=True,
            quant_config=None,
            prefix=add_prefix("o_proj", prefix),
            parallel_group="attn_tp",
        )
        # Shared across layers; NoPE layers (theta 0) skip it.
        self.rotary_emb = rotary_emb if config.layer_rope_theta[layer_idx] > 0 else None
        sliding = config.layer_types[layer_idx] == "sliding_attention"
        full_layers = [
            idx
            for idx, lt in enumerate(config.layer_types)
            if lt != "sliding_attention"
        ]
        self._w9_full_layer_ord: Optional[int] = (
            full_layers.index(layer_idx)
            if (not sliding and layer_idx in full_layers)
            else None
        )
        self._w9_num_full_layers: int = len(full_layers)
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_idx,
            sliding_window_size=config.sliding_window - 1 if sliding else -1,
            prefix=add_prefix("attn", prefix),
        )
        self.register_buffer("_qkvg_weight", None, persistent=False)
        self.register_buffer("_qkvg_w8k", None, persistent=False)
        self.register_buffer("_qkvg_scale", None, persistent=False)
        self.register_buffer("_o_proj_wk", None, persistent=False)
        self.register_buffer("_o_proj_w8k", None, persistent=False)
        self.register_buffer("_w9_wo_tp2_w8k", None, persistent=False)
        self.register_buffer("_o_proj_scale", None, persistent=False)
        self._fp8_attn_proj = bool(
            _env_get("SGLANG_TPU_MUSE_DECODE_FP8_ATTN_PROJ", False)
        )

    @torch.no_grad()
    def prepare_fused_qkvg(self, *, fp8_wo: bool = False) -> bool:
        """Concatenate matching column-TP ``[qkv_proj | gate_proj]`` weights (0 extra HBM)."""
        qp, gp = self.qkv_proj, self.gate_proj
        if (
            qp.bias is not None
            or gp.bias is not None
            or qp.weight.ndim != 2
            or gp.weight.ndim != 2
            or qp.weight.dtype != torch.bfloat16
            or gp.weight.dtype != torch.bfloat16
            or qp.weight.shape[1] != gp.weight.shape[1]
            or getattr(gp, "gather_output", False)
            or _layer_tp_size(qp) != _layer_tp_size(gp)
            or _layer_tp_rank(qp) != _layer_tp_rank(gp)
        ):
            return False
        qkv_dim = self.q_size + 2 * self.kv_size
        if qp.weight.shape[0] != qkv_dim or gp.weight.shape[0] != self.q_size:
            return False
        old_qkv = qp.weight.data
        old_gate = gp.weight.data
        # Fresh contiguous tensor (not a view) so TorchTPU never re-materializes per step.
        qkvg = torch.cat((old_qkv.detach(), old_gate.detach()), dim=0).contiguous()
        _wait_for(qkvg)
        self._qkvg_weight = qkvg
        if fp8_wo and qkvg.shape[0] % 128 == 0:
            from sglang_tpu.moe.pallas.fused_rs_muse.attn_ar_res_norm import (
                get_muse_decode_fp8_linear_bf16_op,
                quantize_fp8_k_major,
            )

            w8k, scale = quantize_fp8_k_major(qkvg)
            scale = _as_1d_fp8_scale(scale)
            _wait_for(w8k, scale)
            self._qkvg_w8k = w8k
            self._qkvg_scale = scale
            get_muse_decode_fp8_linear_bf16_op()
        if old_qkv.device.type != "meta":
            empty_qkv = torch.empty(
                (0, old_qkv.shape[1]), dtype=old_qkv.dtype, device=old_qkv.device
            )
            empty_gate = torch.empty(
                (0, old_gate.shape[1]), dtype=old_gate.dtype, device=old_gate.device
            )
            qp.weight = nn.Parameter(empty_qkv, requires_grad=False)
            gp.weight = nn.Parameter(empty_gate, requires_grad=False)
            _free_replaced_storage(old_qkv, qp.weight.data)
            _free_replaced_storage(old_gate, gp.weight.data)
        return True

    @torch.no_grad()
    def prepare_fused_o_proj_tail(self, *, fp8_wo: bool = False) -> bool:
        """Pre-transpose ``o_proj.weight`` to contiguous K-major ``[k_local, H]`` for mode=3."""
        op = self.o_proj
        if (
            op.bias is not None
            or op.weight.ndim != 2
            or op.weight.dtype != torch.bfloat16
            or op.weight.shape[0] % 128 != 0
            or op.weight.shape[1] % 128 != 0
        ):
            return False
        if fp8_wo:
            from sglang_tpu.moe.pallas.fused_rs_muse.attn_ar_res_norm import (
                get_muse_decode_fp8_linear_bf16_op,
                quantize_fp8_k_major,
            )

            w8k, scale = quantize_fp8_k_major(op.weight)
            scale = _as_1d_fp8_scale(scale)
            _wait_for(w8k, scale)
            self._o_proj_w8k = w8k
            self._o_proj_scale = scale
            get_muse_decode_fp8_linear_bf16_op()
        else:
            wk = op.weight.detach().t().contiguous()
            _wait_for(wk)
            self._o_proj_wk = wk
        return True

    @torch.no_grad()
    def prepare_w7_qkv_gate_fp8(self, *, free_bf16: bool = False) -> bool:
        """Prepare separate contiguous K-major FP8 ``qkv_proj`` and ``gate_proj`` weights."""
        import inspect

        from sglang_tpu.kernels.decode_collective_bridges import (
            quantize_weight_fp8_k_major,
        )

        qp, gp = self.qkv_proj, self.gate_proj
        supports_128_tail = (
            "allow_128_tail"
            in inspect.signature(quantize_weight_fp8_k_major).parameters
        )
        qkv_col_align = 128 if supports_128_tail else 256
        if (
            qp.bias is not None
            or gp.bias is not None
            or qp.weight.ndim != 2
            or gp.weight.ndim != 2
            or qp.weight.dtype != torch.bfloat16
            or gp.weight.dtype != torch.bfloat16
            or qp.weight.shape[0] == 0
            or gp.weight.shape[0] == 0
            or qp.weight.shape[1] != gp.weight.shape[1]
            or qp.weight.shape[0] % qkv_col_align != 0
            or gp.weight.shape[0] % 256 != 0
            or qp.weight.shape[1] % 128 != 0
        ):
            return False
        wq, sq = (
            quantize_weight_fp8_k_major(qp.weight, allow_128_tail=True)
            if qp.weight.shape[0] % 256 != 0
            else quantize_weight_fp8_k_major(qp.weight)
        )
        wg, sg = quantize_weight_fp8_k_major(gp.weight)
        sq = _as_1d_fp8_scale(sq)
        sg = _as_1d_fp8_scale(sg)
        _wait_for(wq, sq, wg, sg)
        self.register_buffer("_w7_wqkv_w8k", wq, persistent=False)
        self.register_buffer("_w7_sqkv", sq, persistent=False)
        self.register_buffer("_w7_wgate_w8k", wg, persistent=False)
        self.register_buffer("_w7_sgate", sg, persistent=False)
        if free_bf16 and qp.weight.device.type != "meta":
            old_q, old_g = qp.weight.data, gp.weight.data
            qp.weight = nn.Parameter(
                torch.empty(
                    (0, old_q.shape[1]), dtype=old_q.dtype, device=old_q.device
                ),
                requires_grad=False,
            )
            gp.weight = nn.Parameter(
                torch.empty(
                    (0, old_g.shape[1]), dtype=old_g.dtype, device=old_g.device
                ),
                requires_grad=False,
            )
            _free_replaced_storage(old_q, qp.weight.data)
            _free_replaced_storage(old_g, gp.weight.data)
        return True

    @torch.no_grad()
    def prepare_w7_o_proj_fp8(
        self, *, free_bf16: bool = False, tp2_wo: bool = False
    ) -> bool:
        """Prepare contiguous K-major FP8 ``o_proj`` weight (sharing ``_o_proj_w8k`` if set)."""
        from sglang_tpu.kernels.decode_collective_bridges import (
            quantize_weight_fp8_k_major,
        )

        def _quantize_with_scale(
            wk_t: torch.Tensor, scale_1d: torch.Tensor
        ) -> torch.Tensor:
            n_cols = int(wk_t.shape[1])
            parts = [
                (wk_t[:, c0 : c0 + 2048].float() / scale_1d[c0 : c0 + 2048])
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                for c0 in range(0, n_cols, 2048)
            ]
            return (
                parts[0].contiguous()
                if len(parts) == 1
                else torch.cat(parts, dim=1).contiguous()
            )

        op = self.o_proj
        can_dist_tp2 = bool(
            tp2_wo
            and self._w9_wo_tp2_w8k is None
            and torch.distributed.is_initialized()
        )
        tp_size = int(getattr(get_parallel(), "tp_size", 0)) if can_dist_tp2 else 0
        use_global_tp2_scale = can_dist_tp2 and tp_size in (8, 16)
        if self._o_proj_w8k is None:
            if (
                op.bias is not None
                or op.weight.ndim != 2
                or op.weight.dtype != torch.bfloat16
                or op.weight.shape[0] == 0
                or op.weight.shape[0] % 256 != 0
                or op.weight.shape[1] % 128 != 0
            ):
                return False
            if use_global_tp2_scale:
                wk = op.weight.detach().t().contiguous()
                n_cols = int(op.weight.shape[0])
                s_parts = [
                    (wk[:, c0 : c0 + 2048].float().abs().amax(dim=0) / 448.0).clamp_min(
                        1e-12
                    )
                    for c0 in range(0, n_cols, 2048)
                ]
                so_local = (
                    s_parts[0].contiguous()
                    if len(s_parts) == 1
                    else torch.cat(s_parts, dim=0).contiguous()
                )
                so = (
                    tensor_model_parallel_all_gather(
                        so_local.reshape(1, -1).contiguous(), dim=0
                    )
                    .amax(dim=0)
                    .contiguous()
                )
                wo = _quantize_with_scale(wk, so)
            else:
                wo, so = quantize_weight_fp8_k_major(op.weight)
                so = _as_1d_fp8_scale(so)
            _wait_for(wo, so)
            self._o_proj_w8k = wo
            self._o_proj_scale = so
        elif self._o_proj_scale is not None:
            so = _as_1d_fp8_scale(self._o_proj_scale)
            if so is not self._o_proj_scale:
                _wait_for(so)
                self._o_proj_scale = so
            if use_global_tp2_scale and int(self._o_proj_w8k.shape[1]) % 256 == 0:
                so_global = (
                    tensor_model_parallel_all_gather(
                        so.reshape(1, -1).contiguous(), dim=0
                    )
                    .amax(dim=0)
                    .contiguous()
                )
                if not torch.equal(so, so_global):
                    if (
                        op.weight.ndim == 2
                        and op.weight.shape[0] > 0
                        and op.weight.dtype == torch.bfloat16
                        and op.weight.device.type != "meta"
                    ):
                        wo_new = _quantize_with_scale(
                            op.weight.detach().t().contiguous(), so_global
                        )
                    else:
                        n_cols = int(self._o_proj_w8k.shape[1])
                        ratio = so / so_global
                        r_parts = [
                            (
                                self._o_proj_w8k[:, c0 : c0 + 2048].float()
                                * ratio[c0 : c0 + 2048]
                            )
                            .clamp(-448.0, 448.0)
                            .to(torch.float8_e4m3fn)
                            for c0 in range(0, n_cols, 2048)
                        ]
                        wo_new = (
                            r_parts[0].contiguous()
                            if len(r_parts) == 1
                            else torch.cat(r_parts, dim=1).contiguous()
                        )
                    _wait_for(wo_new, so_global)
                    self._o_proj_w8k = wo_new
                    self._o_proj_scale = so_global
        if (
            can_dist_tp2
            and self._o_proj_w8k is not None
        ):
            hidden = int(self._o_proj_w8k.shape[1])
            if tp_size in (8, 16) and hidden % 256 == 0:
                half = hidden // 2
                side = int(getattr(get_parallel(), "tp_rank", 0)) & 1
                full_wo = tensor_model_parallel_all_gather(
                    self._o_proj_w8k.contiguous(), dim=0
                )
                wo_tp2 = full_wo[:, side * half : (side + 1) * half].contiguous()
                _wait_for(wo_tp2)
                del full_wo
                self.register_buffer("_w9_wo_tp2_w8k", wo_tp2, persistent=False)
        if free_bf16 and op.weight.shape[0] > 0 and op.weight.device.type != "meta":
            old_o = op.weight.data
            op.weight = nn.Parameter(
                torch.empty(
                    (0, old_o.shape[1]), dtype=old_o.dtype, device=old_o.device
                ),
                requires_grad=False,
            )
            _free_replaced_storage(old_o, op.weight.data)
        return True

    def _per_head_normalize(self, x: torch.Tensor) -> torch.Tensor:
        num_tokens = x.shape[0]
        heads = x.view(num_tokens, -1, self.head_dim)
        return _rms_normalize(heads, self.norm_eps).view(x.shape)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        *,
        cos_sin_step: Optional[torch.Tensor] = None,
        skip_o_proj_all_reduce: bool = False,
        return_attn_and_gate: bool = False,
        precomputed_qkv_gate: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        precomputed_prepared_qkvg: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None,
        return_gated_attn: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        qkv_dim = self.q_size + 2 * self.kv_size
        max_dec_tok = _decode_max_tokens()
        max_qkv_gate_tok = min(max_dec_tok, 384)
        gate: Optional[torch.Tensor] = None
        prepared_qkv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        w7_wq = resolve_kn_weight(self, "_w7_wqkv_w8k")
        if w7_wq is not None and self.qkv_proj.weight.shape[0] > 0:
            from sglang.srt.runtime_context import get_forward

            if getattr(get_forward(), "sp_active", False):
                w7_wq = None
        if precomputed_prepared_qkvg is not None:
            q_5d_in, kv_m_in, gate = precomputed_prepared_qkvg
            prepared_qkv = (q_5d_in, kv_m_in)
            qkv = gate
        elif precomputed_qkv_gate is not None:
            qkv, gate = precomputed_qkv_gate
        elif (
            w7_wq is not None
            and hidden_states is not None
            and hidden_states.shape[0] >= 8
            and hidden_states.shape[0] % 8 == 0
            and (
                (
                    forward_batch.forward_mode != ForwardMode.EXTEND
                    and hidden_states.shape[0] <= max_dec_tok
                    and (
                        hidden_states.shape[0] <= max_qkv_gate_tok
                        or (
                            bool(self.__dict__.get("_w8_bridge_qkv_epi", False))
                            and _can_use_bridge_qkv_epi(
                                hidden_states.shape[0],
                                self,
                                cos_sin_step,
                                forward_batch,
                            )
                        )
                    )
                )
                or (
                    self.qkv_proj.weight.shape[0] == 0
                    and hidden_states.shape[0] <= max_qkv_gate_tok
                )
            )
        ):
            w7_wg = resolve_kn_weight(self, "_w7_wgate_w8k")
            use_l0_qkv_epi = bool(
                self.__dict__.get("_w8_bridge_qkv_epi", False)
            ) and _can_use_bridge_qkv_epi(
                hidden_states.shape[0],
                self,
                cos_sin_step,
                forward_batch,
            )
            use_direct_l0_epi = (
                not use_l0_qkv_epi
                and bool(
                    _env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE2_DIRECT_QKV_EPI", False)
                )
                and self.decode_qkv_epilogue
                and w7_wq.shape[1] == 1280
                and w7_wg.shape[1] == 1024
                and can_use_muse_decode_qkv_epilogue(
                    torch.empty(
                        (hidden_states.shape[0], 1280),
                        dtype=torch.bfloat16,
                        device=hidden_states.device,
                    ),
                    self.rotary_emb,
                    self.attn,
                    forward_batch,
                )
            )
            if use_l0_qkv_epi:
                from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                    get_fp8_dual_qkv_epi_gate_op,
                )

                k_sc = float(getattr(self.attn, "k_scale_float", None) or 1.0)
                v_sc = float(getattr(self.attn, "v_scale_float", None) or 1.0)
                if self.rotary_emb is not None:
                    q_5d_l0, kv_m_l0, gate = get_fp8_dual_qkv_epi_gate_op(True)(
                        hidden_states,
                        w7_wq,
                        self._buffers["_w7_sqkv"],
                        w7_wg,
                        self._buffers["_w7_sgate"],
                        cos_sin_step,
                        float(self.norm_eps),
                        float(self.query_scale),
                        k_sc,
                        v_sc,
                    )
                else:
                    q_5d_l0, kv_m_l0, gate = get_fp8_dual_qkv_epi_gate_op(False)(
                        hidden_states,
                        w7_wq,
                        self._buffers["_w7_sqkv"],
                        w7_wg,
                        self._buffers["_w7_sgate"],
                        float(self.norm_eps),
                        float(self.query_scale),
                        k_sc,
                        v_sc,
                    )
                prepared_qkv = (q_5d_l0, kv_m_l0)
                qkv = gate
            elif use_direct_l0_epi:
                from sglang_tpu.kernels.decode_collective_bridges_carb import (
                    get_fp8_dual_direct_qkv_epi_gate_op,
                )

                k_sc = float(getattr(self.attn, "k_scale_float", None) or 1.0)
                v_sc = float(getattr(self.attn, "v_scale_float", None) or 1.0)
                if self.rotary_emb is not None:
                    cs_l0 = (
                        cos_sin_step
                        if cos_sin_step is not None
                        else get_decode_rope_step_op()(
                            positions.to(torch.int32), self.rotary_emb.cos_sin_pairs
                        )
                    )
                    q_5d_l0, kv_m_l0, gate = get_fp8_dual_direct_qkv_epi_gate_op(
                        has_rope=True
                    )(
                        hidden_states,
                        w7_wq,
                        self._buffers["_w7_sqkv"],
                        w7_wg,
                        self._buffers["_w7_sgate"],
                        cs_l0,
                        float(self.norm_eps),
                        float(self.query_scale),
                        k_sc,
                        v_sc,
                    )
                else:
                    q_5d_l0, kv_m_l0, gate = get_fp8_dual_direct_qkv_epi_gate_op(
                        has_rope=False
                    )(
                        hidden_states,
                        w7_wq,
                        self._buffers["_w7_sqkv"],
                        w7_wg,
                        self._buffers["_w7_sgate"],
                        float(self.norm_eps),
                        float(self.query_scale),
                        k_sc,
                        v_sc,
                    )
                prepared_qkv = (q_5d_l0, kv_m_l0)
                qkv = gate
            else:
                from sglang_tpu.kernels.decode_collective_bridges import (
                    get_fp8_dual_qkv_gate_op,
                )

                qkv, gate = get_fp8_dual_qkv_gate_op()(
                    hidden_states,
                    w7_wq,
                    self._buffers["_w7_sqkv"],
                    w7_wg,
                    self._buffers["_w7_sgate"],
                )
        elif w7_wq is not None and self.qkv_proj.weight.shape[0] == 0:
            assert hidden_states is not None
            xf = hidden_states
            qkv = (
                torch.matmul(xf, w7_wq.to(xf.dtype)).float() * self._buffers["_w7_sqkv"]
            ).to(xf.dtype)
            gate = (
                torch.matmul(xf, resolve_kn_weight(self, "_w7_wgate_w8k").to(xf.dtype)).float()
                * self._buffers["_w7_sgate"]
            ).to(xf.dtype)
        elif (
            self._qkvg_w8k is not None
            and hidden_states is not None
            and forward_batch.forward_mode != ForwardMode.EXTEND
            and 8 <= hidden_states.shape[0] <= max_dec_tok
        ):
            from sglang_tpu.moe.pallas.fused_rs_muse.attn_ar_res_norm import (
                get_muse_decode_fp8_linear_bf16_op,
            )

            qkvg = get_muse_decode_fp8_linear_bf16_op()(
                hidden_states, self._qkvg_w8k, self._qkvg_scale
            )
            qkv, gate = qkvg.split([qkv_dim, self.q_size], dim=-1)
        elif self._qkvg_weight is not None:
            qkvg = F.linear(hidden_states, self._qkvg_weight)
            qkv, gate = qkvg.split([qkv_dim, self.q_size], dim=-1)
        elif (
            w7_wq is None
            and self.qkv_proj.weight.shape[0] == 0
            and (pk_qkvg := self.__dict__.get("_pk_qkvg_ctx")) is not None
        ):
            assert hidden_states is not None
            pk_w, a1_var, pk_rank, tp16_own = pk_qkvg
            xf = hidden_states
            if a1_var == "v10_sp":
                c0 = pk_rank * self.q_size
                c1 = c0 + self.q_size
                wqkv_fp8 = getattr(pk_w, "wqkv_fp8", None)
                wqkv_loc = wqkv_fp8 if wqkv_fp8 is not None else pk_w.wqkvg[pk_rank]
                qkv = (
                    torch.matmul(xf, wqkv_loc.to(xf.dtype)).float()
                    * pk_w.wqkvg_scale[pk_rank]
                ).to(xf.dtype)
                w_g_fp8 = getattr(pk_w, "w_gate_fp8", None)
                w_g_loc = (
                    w_g_fp8
                    if w_g_fp8 is not None
                    else (
                        pk_w.w_gate[pk_rank]
                        if pk_w.w_gate.ndim == 3
                        else pk_w.w_gate[:, c0:c1]
                    )
                )
                gate = (
                    torch.matmul(xf, w_g_loc.to(xf.dtype)).float()
                    * pk_w.w_gate_scale[c0:c1]
                ).to(xf.dtype)
            else:
                wq_w = pk_w.wqkvg[pk_rank] if tp16_own else pk_w.wqkvg
                wq_s = pk_w.wqkvg_scale[pk_rank] if tp16_own else pk_w.wqkvg_scale
                qkvg = (torch.matmul(xf, wq_w.to(xf.dtype)).float() * wq_s).to(
                    xf.dtype
                )
                qkv = torch.cat(
                    (qkvg[:, : self.q_size], qkvg[:, 2 * self.q_size :]), dim=-1
                )
                gate = qkvg[:, self.q_size : 2 * self.q_size]
        else:
            qkv, _ = self.qkv_proj(hidden_states)
        post_fused = False
        verify_gate_ok = forward_batch.forward_mode.is_target_verify() and bool(
            _env_get("SGLANG_TPU_MUSE_KERNEL_VERIFY_RPA_FAST", False)
        )
        if prepared_qkv is not None:
            from sglang_tpu.decode_qkv_epilogue_tpu import _resolve_decode_attn_backend

            q_5d_p, kv_m_p = prepared_qkv
            backend = _resolve_decode_attn_backend(forward_batch)
            assert backend is not None
            fuse_gate_p = (
                getattr(self, "decode_attn_gate_fuse", False)
                and (forward_batch.forward_mode.is_decode() or verify_gate_ok)
                and not return_attn_and_gate
                and gate is not None
            )
            attn_output = None
            if fuse_gate_p:
                fn_gated = getattr(backend, "forward_decode_prepared_gated", None)
                if fn_gated is not None:
                    attn_output = fn_gated(
                        q_5d_p, kv_m_p, gate, self.attn, forward_batch
                    )
                    if attn_output is not None:
                        post_fused = True
            if attn_output is None:
                attn_output = backend.forward_decode_prepared(
                    q_5d_p, kv_m_p, self.attn, forward_batch
                )
        elif self.decode_qkv_epilogue and can_use_muse_decode_qkv_epilogue(
            qkv, self.rotary_emb, self.attn, forward_batch
        ):
            fuse_gate = (
                getattr(self, "decode_attn_gate_fuse", False)
                and (forward_batch.forward_mode.is_decode() or verify_gate_ok)
                and not return_attn_and_gate
            )
            if fuse_gate and gate is None:
                gate, _ = self.gate_proj(hidden_states)
            if fuse_gate:
                attn_output, post_fused = muse_decode_fused_qkv_attn(
                    positions,
                    qkv.contiguous(),
                    rotary_emb=self.rotary_emb,
                    attn_layer=self.attn,
                    forward_batch=forward_batch,
                    cos_sin_step=cos_sin_step,
                    norm_eps=self.norm_eps,
                    query_scale=self.query_scale,
                    gate=gate.contiguous(),
                    return_post_fused=True,
                )
            else:
                attn_output = muse_decode_fused_qkv_attn(
                    positions,
                    qkv,
                    rotary_emb=self.rotary_emb,
                    attn_layer=self.attn,
                    forward_batch=forward_batch,
                    cos_sin_step=cos_sin_step,
                    norm_eps=self.norm_eps,
                    query_scale=self.query_scale,
                )
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = (self._per_head_normalize(q) * self.query_scale).to(qkv.dtype)
            k = self._per_head_normalize(k).to(qkv.dtype)
            if self.rotary_emb is not None:
                q, k = self.rotary_emb(positions, q, k)
            attn_output = self.attn(q, k, v, forward_batch)
        if post_fused:
            gated = attn_output
        else:
            if gate is None:
                gate, _ = self.gate_proj(hidden_states)
            if return_attn_and_gate:
                return attn_output, gate
            attn_output = self._per_head_normalize(attn_output).to(qkv.dtype)
            gated = torch.sigmoid(gate) * attn_output
        if return_gated_attn:
            return gated
        return self._forward_o_proj(
            gated,
            forward_batch,
            skip_o_proj_all_reduce=skip_o_proj_all_reduce,
        )

    def _forward_o_proj(
        self,
        gated: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_o_proj_all_reduce: bool = False,
    ) -> torch.Tensor:
        max_dec_tok = _decode_max_tokens()
        n_rows = gated.shape[0]
        wo_w8k = resolve_kn_weight(self, "_o_proj_w8k")
        if wo_w8k is not None and (
            (
                forward_batch.forward_mode != ForwardMode.EXTEND
                and 8 <= n_rows <= max_dec_tok
            )
            or (
                self.o_proj.weight.shape[0] == 0
                and 8 <= n_rows <= max_dec_tok
                and n_rows % 8 == 0
            )
        ):
            from sglang_tpu.moe.pallas.fused_rs_muse.attn_ar_res_norm import (
                get_muse_decode_fp8_linear_bf16_op,
            )

            o_part = get_muse_decode_fp8_linear_bf16_op()(
                gated, wo_w8k, self._o_proj_scale
            )
            if (
                skip_o_proj_all_reduce
                or not self.o_proj.reduce_results
                or _layer_tp_size(self.o_proj) <= 1
            ):
                return o_part
            return tensor_model_parallel_all_reduce(o_part)
        if wo_w8k is not None and self.o_proj.weight.shape[0] == 0:
            o_part = (
                torch.matmul(gated, wo_w8k.to(gated.dtype)).float()
                * self._o_proj_scale
            ).to(gated.dtype)
            if (
                skip_o_proj_all_reduce
                or not self.o_proj.reduce_results
                or _layer_tp_size(self.o_proj) <= 1
            ):
                return o_part
            return tensor_model_parallel_all_reduce(o_part)
        if (
            wo_w8k is None
            and self.o_proj.weight.shape[0] == 0
            and (pk_wo := self.__dict__.get("_pk_wo_ctx")) is not None
        ):
            pk_w, a1_var, a3_var, pk_rank, wo_step_idx = pk_wo
            if a3_var == "v3":
                wo_r = pk_w.wo
            elif a3_var == "v16" and a1_var == "v10_sp":
                k_loc = gated.shape[1]
                wo_r = pk_w.wo[pk_rank * k_loc : (pk_rank + 1) * k_loc, :]
            else:
                wo_r = pk_w.wo[wo_step_idx]
            o_part = (
                torch.matmul(gated, wo_r.to(gated.dtype)).float() * pk_w.wo_scale
            ).to(gated.dtype)
            if (
                skip_o_proj_all_reduce
                or not self.o_proj.reduce_results
                or _layer_tp_size(self.o_proj) <= 1
            ):
                return o_part
            return tensor_model_parallel_all_reduce(o_part)
        output, _ = self.o_proj(
            gated,
            skip_all_reduce=skip_o_proj_all_reduce,
        )
        return output


def _uses_quantized_experts(
    quant_config: Optional[QuantizationConfig], experts_prefix: str
) -> bool:
    """Whether a layer's experts are serialized NVFP4.

    The checkpoint excludes whole layers with dotted substrings such as
    ``"layers.0."``, which ModelOpt's component-wise matcher does not accept.
    """
    if quant_config is None:
        return False
    if not isinstance(quant_config, ModelOptQuantConfig):
        raise ValueError(
            f"Muse Spark supports BF16 or ModelOpt NVFP4, got {quant_config.get_name()}"
        )
    norm_prefixes = [experts_prefix + "."]
    if experts_prefix.startswith("model.") and not experts_prefix.startswith(
        "model.language_model."
    ):
        norm_prefixes.append(
            "model.language_model." + experts_prefix.removeprefix("model.") + "."
        )
    elif experts_prefix.startswith("model.language_model."):
        norm_prefixes.append(
            "model." + experts_prefix.removeprefix("model.language_model.") + "."
        )
    return not any(
        any(pattern in pfx or pfx[:-1] == pattern for pfx in norm_prefixes)
        for pattern in quant_config.exclude_modules
    )


class _HostQuantizedFp8MoEMethod(Fp8MoEMethod):
    """Per-expert dynamic FP8 MoE whose BF16 checkpoint weights are quantized on
    host during streaming load so single-device PP stages never hold both the
    BF16 and FP8 expert stacks in HBM."""

    def create_weights(
        self,
        layer: nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        super().create_weights(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=fp8_dtype,
            with_bias=with_bias,
            **extra_weight_attrs,
        )
        old_w13_scale = layer.w13_weight_scale.data
        copy_or_rebind_param(
            layer,
            "w13_weight_scale",
            torch.ones(
                num_experts,
                dtype=torch.float32,
                device=layer.w13_weight.device,
            ),
        )
        _free_replaced_storage(old_w13_scale, layer.w13_weight_scale.data)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        from sglang.srt.layers.moe import get_moe_runner_backend
        from sglang_tpu.fp8_moe import prepare_tpu_fp8_moe_weights

        prepare_tpu_fp8_moe_weights(
            layer,
            block_quant=False,
            weight_block_size=None,
            use_mxfp8=False,
            is_fp4_expert=False,
        )
        moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_auto() or moe_runner_backend.is_pallas_tpu_fused_rs():
            from sglang_tpu.fp8_moe_fused_rs import prepare_fp8_fused_rs

            self.handles_moe_reduction = prepare_fp8_fused_rs(layer)
            if self.handles_moe_reduction and get_parallel().tp_rank == 0:
                logger.info_once("Using TPU Pallas FP8 fused-RS MoE backend")
            if (
                moe_runner_backend.is_pallas_tpu_fused_rs()
                and not self.handles_moe_reduction
            ):
                reason = getattr(
                    layer,
                    "_tpu_fused_rs_unsupported_reason",
                    "unknown incompatibility",
                )
                raise ValueError(
                    "--moe-runner-backend pallas_tpu_fused_rs is not supported by "
                    f"this model or parallel layout: {reason}"
                )
        if hasattr(layer, "dispatcher"):
            layer.dispatcher.set_quant_config(
                {
                    "weight_dtype": layer.w13_weight.dtype,
                    "use_mxfp8": False,
                }
            )

    def _apply_boundary_nvfp4(self, layer, dispatch_output):
        from sglang_tpu.fp8_moe import resolve_kn_weight

        fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
        if fp4_dtype is not None and resolve_kn_weight(layer, "w13_weight").dtype == fp4_dtype:
            from sglang_tpu.fp4_moe import apply_tpu_nvfp4_moe

            return apply_tpu_nvfp4_moe(
                layer=layer,
                dispatch_output=dispatch_output,
                activation=self.moe_runner_config.activation,
                apply_router_weight_on_input=self.moe_runner_config.apply_router_weight_on_input,
                no_combine=self.moe_runner_config.no_combine,
                use_fused_rs=bool(self.handles_moe_reduction),
                swiglu_limit=self.moe_runner_config.gemm1_clamp_limit,
            )
        return None

    def apply(self, layer: nn.Module, dispatch_output):
        out = self._apply_boundary_nvfp4(layer, dispatch_output)
        if out is not None:
            return out
        return super().apply(layer, dispatch_output)

    def forward_tpu(self, layer, dispatch_output):
        out = self._apply_boundary_nvfp4(layer, dispatch_output)
        if out is not None:
            return out
        return super().forward_tpu(layer, dispatch_output)


class _HostQuantizedFp8Config(Fp8Config):
    """FP8 config that binds ``_HostQuantizedFp8MoEMethod`` onto ``FusedMoE``."""

    def __init__(self):
        super().__init__(is_checkpoint_fp8_serialized=False)

    def get_quant_method(self, layer: nn.Module, prefix: str):
        if isinstance(layer, FusedMoE):
            return _HostQuantizedFp8MoEMethod(self)
        return super().get_quant_method(layer, prefix)


class MuseTpuBf16MoEMethod(UnquantizedFusedMoEMethod):
    """Runs BF16 experts on fused-RS, which applies Muse's post-expert norm.

    Only expert TP is supported, because the BF16 kernel does not compile under
    expert parallelism. Other backends, and the auto backend on layouts fused-RS
    does not support, keep the unquantized path.
    """

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        from sglang.srt.layers.moe import get_moe_runner_backend

        super().process_weights_after_loading(layer)
        self.handles_moe_reduction = False
        backend = get_moe_runner_backend()
        if backend.is_auto() or backend.is_pallas_tpu_fused_rs():
            if get_parallel().moe_ep_size > 1:
                layer.__dict__["_tpu_fused_rs_unsupported_reason"] = (
                    "BF16 fused-RS requires an expert parallel size of 1"
                )
            else:
                self.handles_moe_reduction = prepare_fp8_fused_rs(layer)
            if backend.is_pallas_tpu_fused_rs() and not self.handles_moe_reduction:
                raise ValueError(
                    "TPU BF16 fused-RS is not supported: "
                    f"{layer._tpu_fused_rs_unsupported_reason}"
                )

    def forward_tpu(self, layer, dispatch_output):
        if not self.handles_moe_reduction:
            return super().forward_tpu(layer, dispatch_output)
        return apply_fp8_fused_rs(
            layer=layer,
            dispatch_output=dispatch_output,
            activation=self.moe_runner_config.activation,
            swiglu_limit=self.moe_runner_config.gemm1_clamp_limit,
        )


def _experts_quant_config(
    quant_config: Optional[QuantizationConfig], experts_prefix: str
) -> Optional[QuantizationConfig]:
    """Quantization of a layer's experts, or None to keep them BF16.

    Muse NVFP4 excludes only the first and last layers.
    """
    if _uses_quantized_experts(quant_config, experts_prefix):
        return quant_config
    # A BF16 checkpoint has no NVFP4 layers, so the flag would reach every layer.
    if (
        quant_config is not None
        and tpu_envs.SGLANG_TPU_ENABLE_MUSE_BF16_FIRST_LAST_LAYER_EXPERTS.get()
    ):
        if tpu_envs.SGLANG_TPU_MUSE_MEGAKERNEL.get():
            raise ValueError(
                "SGLANG_TPU_ENABLE_MUSE_BF16_FIRST_LAST_LAYER_EXPERTS cannot be "
                "combined with SGLANG_TPU_MUSE_MEGAKERNEL, which reads only fp4 "
                "or fp8 experts"
            )
        return None
    # Quantized on host during load, so single-device PP stages never hold the
    # 12 GiB BF16 stack in HBM.
    return _HostQuantizedFp8Config()


def _oneshot_gather_columns(
    shard: torch.Tensor, *, rank_t: torch.Tensor, world_size: int
) -> torch.Tensor:
    """[T, N/tp] column shard -> [T, N] through the one-shot Pallas all-gather."""
    from sglang_tpu.oneshot_collectives import oneshot_all_gather

    tokens, cols = shard.shape
    full = oneshot_all_gather(
        shard.contiguous(), rank_input=rank_t, world_size=world_size
    )
    return (
        full.view(world_size, tokens, cols)
        .transpose(0, 1)
        .reshape(tokens, world_size * cols)
    )


class _OneshotLogitsGatherer(nn.Module):
    """TP vocab-logits gather for SGLANG_TPU_MUSE_KERNEL_ENABLED.

    The default TP gather is the #1700 workaround (sglang_tpu/all_gather_via_all_reduce.py):
    an all-reduce of a zero-padded f32 [tp, T, V/tp] buffer. The one-shot Pallas gather
    sidesteps both that and XLA's all-gather; shards over the cap keep ``fallback``.
    """

    # The kernel stages 1 local shard in VMEM (out_specs writes directly to HBM);
    # 26 MiB covers B <= 256 (12.33 MiB at B=128, 24.66 MiB at B=256 < 32 MiB VMEM).
    _MAX_SHARD_BYTES_DEFAULT = 8 << 20
    _MAX_SHARD_BYTES_26M = 26 << 20

    def __init__(self, fallback, *, tp_rank: int, tp_size: int):
        super().__init__()
        from sglang_tpu.oneshot_collectives import get_oneshot_all_gather_op

        get_oneshot_all_gather_op(tp_size)
        self._fallback = fallback
        self._tp_size = tp_size
        self._max_shard_bytes = (
            self._MAX_SHARD_BYTES_26M
            if tpu_envs.SGLANG_TPU_MUSE_KERNEL_LOGITS_ONESHOT_26M.get()
            else self._MAX_SHARD_BYTES_DEFAULT
        )
        self.register_buffer(
            "_tp_rank_t", torch.tensor([tp_rank], dtype=torch.int32), persistent=False
        )

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.numel() * logits.element_size() > self._max_shard_bytes:
            return self._fallback(logits)
        return _oneshot_gather_columns(
            logits, rank_t=self._tp_rank_t, world_size=self._tp_size
        )


def _gather_token_sharded_chunks(
    chunks: list[torch.Tensor],
    chunk_rows: list[tuple[int, int]],
    tp_size: int,
) -> torch.Tensor:
    """All-gather per-chunk token-sharded MoE outputs back into token order.

    Chunk ``i`` contributes ``chunk_rows[i][0]`` rows per rank (rank ``r`` owns
    chunk rows ``[r * rpr, (r + 1) * rpr)``) and ``chunk_rows[i][1]`` real rows.
    One all-gather covers every chunk.
    """
    local = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    if tp_size == 1:
        gathered = local
    else:
        gathered = tensor_model_parallel_all_gather(local.contiguous(), dim=0)
    hidden = gathered.shape[-1]
    per_rank = gathered.view(tp_size, local.shape[0], hidden)
    parts = []
    off = 0
    for rpr, rem in chunk_rows:
        parts.append(per_rank[:, off : off + rpr].reshape(tp_size * rpr, hidden)[:rem])
        off += rpr
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


class MuseSparkMoE(nn.Module):
    def __init__(
        self,
        config: MuseSparkTextConfig,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        parallel = get_parallel()
        self._is_hybrid_ep_tp2 = _is_decode_ep_tp2_layout(parallel)
        # Either expert parallelism (whole experts per rank), expert TP (every
        # rank holds an intermediate slice of every expert), or opt-in symmetric
        # hybrid EP(P/2)xTP2 decode (SGLANG_TPU_MUSE_KERNEL_DECODE_EP_TP2).
        if (
            parallel.moe_tp_size != 1
            and parallel.moe_ep_size != 1
            and not self._is_hybrid_ep_tp2
        ):
            raise ValueError("Muse Spark MoE supports EP or expert TP, not both")
        if config.post_norm_eps != _FUSED_RS_POST_EXPERT_NORM_EPS:
            raise ValueError("The fused-RS post-expert norm assumes eps=1e-8")
        self.tp_size = parallel.tp_size
        self.layer_idx = int(layer_idx)
        self.num_layers = int(config.num_hidden_layers)
        self._fused_decode_op = None
        self._fused_decode_sharded_op = None
        self._fused_decode_batches: Tuple[int, ...] = (16, 32)
        self._fused_decode_v2_op = None
        self._fused_decode_v2_sharded_op = None
        self._fused_decode_v2_batches: Tuple[int, ...] = ()
        self._fused_decode_num_replicas = 0
        self._fused_decode_has_spec_slot = False
        self._fused_decode_has_free_params = False
        self._fused_decode_mode = ""
        self._fused_decode_block = 256
        self._fused_decode_replica_cost_mode = "tiles"
        self._decode_allow_prefill_eplb = bool(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB", False)
        )
        self._decode_sparse_v2 = bool(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_V2", False)
        )
        self._decode_sparse_fp8 = bool(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_FP8", False)
        )
        self.moe_ep_size = parallel.moe_ep_size
        self.moe_tp_size = parallel.moe_tp_size
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.route_scale = config.routed_scaling_factor
        self.route_eps = _ROUTE_EPS
        self.router_multiplier = config.output_multiplier
        self.expert_hidden_size = config.moe_hidden_size

        # Replicated: the fp32 weight is 8 MiB per layer, and at small batch the
        # all-gather a sharded router would need costs more than the weight read.
        self.gate = ReplicatedLinear(
            config.hidden_size,
            self.num_experts,
            bias=False,
            params_dtype=torch.float32,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=torch.float32), requires_grad=False
        )
        from sglang_tpu.moe.expert_tp import is_fused_moe_rs_expert_tp

        # With expert TP, the small decode-sized projection outputs are gathered
        # by the one-shot Pallas all-gather, as the fused-RS output is.
        self.oneshot_gather = is_fused_moe_rs_expert_tp(
            parallel.moe_ep_size, parallel.moe_tp_size, parallel.tp_size
        ) or (
            parallel.tp_size > 1
            and get_disagg().disaggregation_mode != "prefill"
            and tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_ONESHOT_MOE_AG.get()
        )
        self._manual_post_gather = self.oneshot_gather or (
            parallel.tp_size > 1
            and get_disagg().disaggregation_mode != "prefill"
            and tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_NORM_LAYOUT.get() >= 4
        )
        self._decode_fused_router = (
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_FUSED_ROUTER.get() >= 1
            and self.num_experts == 256
        )
        if self._decode_fused_router:
            from sglang_tpu.moe.pallas.fused_rs_muse.decode_norm_router import (
                get_muse_decode_router_topk_op,
            )

            get_muse_decode_router_topk_op()
            eplb_r = int(_env_get("SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS", 0))
            if eplb_r > 0 and parallel.moe_ep_size > 1:
                get_muse_decode_router_topk_op(eplb_r, parallel.moe_ep_size)
        if self.oneshot_gather:
            from sglang_tpu.oneshot_collectives import get_oneshot_all_gather_op

            get_oneshot_all_gather_op(self.tp_size)
            self.register_buffer(
                "_tp_rank_t",
                torch.tensor([parallel.tp_rank], dtype=torch.int32),
                persistent=False,
            )
        # Sharded by output channel and gathered: every token needs the full
        # projected vector (experts live on all ranks), and a replicated copy
        # would re-read both 8192x4096 matrices on every rank each step.
        self.pre_expert_proj = ColumnParallelLinear(
            config.hidden_size,
            self.expert_hidden_size,
            bias=False,
            gather_output=not self.oneshot_gather,
            quant_config=None,
            prefix=add_prefix("pre_expert_proj", prefix),
        )
        self.post_expert_proj = ColumnParallelLinear(
            self.expert_hidden_size,
            config.hidden_size,
            bias=False,
            gather_output=not self._manual_post_gather,
            quant_config=None,
            prefix=add_prefix("post_expert_proj", prefix),
        )
        self.pre_expert_norm = MuseSparkRMSNorm(
            self.expert_hidden_size, eps=config.rms_norm_eps, gain_center=1.0
        )
        self.post_expert_norm = MuseSparkRMSNorm(
            self.expert_hidden_size,
            eps=config.post_norm_eps,
            gain_center=1.0,
            scale_input=True,
        )
        experts_prefix = add_prefix("experts", prefix)
        self.quantized_experts = _uses_quantized_experts(quant_config, experts_prefix)
        experts_quant_config = _experts_quant_config(quant_config, experts_prefix)
        experts_quant_method = None
        if experts_quant_config is None:
            experts_quant_method = MuseTpuBf16MoEMethod()
        self.experts = FusedMoE(
            num_experts=self.num_experts,
            hidden_size=self.expert_hidden_size,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_idx,
            top_k=self.top_k,
            reduce_results=False,
            quant_config=experts_quant_config,
            quant_method=experts_quant_method,
            prefix=experts_prefix,
            activation="silu",
            # Per-slot outputs: the post-expert norm runs before the combine.
            no_combine=True,
        )
        self.experts.supports_tpu_fused_rs_post_expert_norm = True
        self.experts.tpu_fused_rs_post_expert_norm_weight = lambda: (
            self.post_expert_norm.weight.data
        )
        if self._is_hybrid_ep_tp2:
            ep_rank, _ = _resolve_ep_tp2_coords(parallel.tp_rank, parallel.moe_ep_size)
            self.experts.moe_ep_rank = ep_rank

    def attach_preloaded_replicas(
        self,
        *,
        rep_w1: torch.Tensor,
        rep_s1: torch.Tensor,
        rep_w2: torch.Tensor,
        rep_s2: torch.Tensor,
        replica_meta: torch.Tensor,
    ) -> None:
        """Validate and attach §4.5b preloaded hot-expert replica buffers to this MoE layer."""
        ex = self.experts
        num_replicas = int(rep_w1.shape[0])
        if num_replicas not in (1, 2, 4, 6, 8, 12, 16):
            raise ValueError(
                "Preloaded replica slots must be in (1, 2, 4, 6, 8, 12, 16), "
                f"got {num_replicas}"
            )
        for name, rep, base in (
            ("rep_w1", rep_w1, ex.w13_weight),
            ("rep_s1", rep_s1, ex.w13_weight_scale),
            ("rep_w2", rep_w2, ex.w2_weight),
            ("rep_s2", rep_s2, ex.w2_weight_scale),
        ):
            if rep.dtype != base.dtype or tuple(rep.shape) != (
                num_replicas,
                *base.shape[1:],
            ):
                raise ValueError(
                    f"{name} shape/dtype mismatch: got {tuple(rep.shape)} {rep.dtype}, "
                    f"expected {(num_replicas, *base.shape[1:])} {base.dtype}"
                )
        num_owners = int(self.__dict__.get("moe_ep_size", self.tp_size))
        expected_meta_shape = (4, num_owners * num_replicas)
        if (
            replica_meta.dtype != torch.int32
            or tuple(replica_meta.shape) != expected_meta_shape
        ):
            raise ValueError(
                f"replica_meta mismatch: got {tuple(replica_meta.shape)} {replica_meta.dtype}, "
                f"expected {expected_meta_shape} torch.int32"
            )
        self.register_buffer("_fused_decode_rep_w1", rep_w1, persistent=False)
        self.register_buffer("_fused_decode_rep_s1", rep_s1, persistent=False)
        self.register_buffer("_fused_decode_rep_w2", rep_w2, persistent=False)
        self.register_buffer("_fused_decode_rep_s2", rep_s2, persistent=False)
        self.register_buffer(
            "_fused_decode_replica_meta", replica_meta, persistent=False
        )

    def prepare_fused_decode(
        self,
        *,
        target_ep: int = 16,
        mode: str = "legacy",
        num_replicas: int = 0,
        replica_cost_mode: str = "tiles",
        chipmate_xor: Optional[int] = None,
    ) -> None:
        """Bind a validated ordinary-decoder specialization after weight loading."""
        from sglang.srt.runtime_context import get_exec
        from sglang_tpu.fp4_moe import qblock_layout
        from sglang_tpu.fused_rs_sequence_parallel import (
            get_tpu_fused_rs_post_expert_norm_weight,
        )

        ep = self.tp_size
        parallel = get_parallel()
        ex = self.experts
        graph = get_exec().graph
        if mode != "legacy":
            self._prepare_fuse_all_decode(
                mode=mode,
                parallel=parallel,
                graph=graph,
                ex=ex,
                num_replicas=num_replicas,
                replica_cost_mode=replica_cost_mode,
                chipmate_xor=chipmate_xor,
            )
            if bool(
                _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED", False)
            ) or int(_env_get("SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES", 0)) in (
                2,
                3,
                4,
            ):
                self.enable_sharded_moe_out()
            return
        if (
            ep != target_ep
            or ep not in (8, 16)
            or (ep == 8 and not self._decode_fused_router)
            # The fan-out addresses peers using the local expert range. Shared
            # rank-lifted traces require an explicitly lifted owner operand.
            or graph.tpu_compile_tracer != "dynamo"
            or graph.use_spmd_compile
            or not torch.distributed.is_initialized()
            or torch.distributed.get_rank() != parallel.tp_rank
            or parallel.moe_ep_size != ep
            or parallel.moe_ep_rank != parallel.tp_rank
            or parallel.moe_tp_size != 1
            or parallel.pp_size != 1
            or parallel.attn_dp_size != 1
            or parallel.attn_cp_size != 1
            or parallel.attn_dcp_size != 1
            or int(os.environ.get("WORLD_SIZE", "1")) != ep
            or self.__dict__.get("_eplb_num_replicas", 0)
            or not self.quantized_experts
            or not ex.handles_moe_reduction
            or not hasattr(ex, "_tpu_fused_rs_group_offset")
            or "_stacked_w13_weight" in ex._buffers
            or qblock_layout(ex)
            or (self.num_experts, self.top_k, self.expert_hidden_size) != (256, 8, 4096)
            or not self._decode_fused_router
            or self.route_scale != 1.0
            or self.route_eps != 1e-15
            or tuple(self.gate.weight.shape) != (256, 8192)
            or self.gate.weight.dtype != torch.float32
            or self.e_score_correction_bias.dtype != torch.float32
            or ex.w13_weight.dtype != torch.float4_e2m1fn_x2
            or ex.w2_weight.dtype != torch.float4_e2m1fn_x2
        ):
            return
        local = 256 // ep
        block = 16 if ep == 8 else 256
        norm = get_tpu_fused_rs_post_expert_norm_weight(ex)
        if (
            tuple(ex.w13_weight.shape) != (local, 4096, 4096)
            or tuple(ex.w2_weight.shape) != (local, 4096, 2048)
            or tuple(ex.w13_weight_scale.shape) != (local, 4096 // block, 8192)
            or tuple(ex.w2_weight_scale.shape) != (local, 4096 // block, 4096)
            or ex.w13_weight_scale.dtype != torch.bfloat16
            or ex.w2_weight_scale.dtype != torch.bfloat16
            or norm is None
            or tuple(norm.shape) != (4096,)
            or norm.dtype not in (torch.bfloat16, torch.float32)
            or (ep == 8 and norm.dtype != torch.bfloat16)
        ):
            return
        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_op import (
            get_fused_decode_op,
        )

        self._register_fused_decode_vecs(norm)
        self.register_buffer(
            "_fused_decode_rank",
            ex._tpu_fused_rs_group_offset // local,
            persistent=False,
        )
        self._fused_decode_batches = (16, 32)
        self._fused_decode_num_replicas = 0
        self._fused_decode_mode = "legacy"
        self._fused_decode_op = (
            get_fused_decode_op(8) if ep == 8 else get_fused_decode_op()
        )

    def _prepare_fuse_all_decode(
        self,
        *,
        mode: str,
        parallel,
        graph,
        ex,
        num_replicas: int,
        replica_cost_mode: str,
        chipmate_xor: Optional[int],
    ) -> None:
        """Bind a Track 1/2/3 fuse-all decode op after strict guardrail validation."""
        from sglang_tpu.fp4_moe import qblock_layout
        from sglang_tpu.fused_rs_sequence_parallel import (
            get_tpu_fused_rs_post_expert_norm_weight,
        )

        world = self.tp_size
        is_full_moe = mode in ("full_moe", "full_stage_a", "full_stage_b")
        allow_eplb = bool(
            self.__dict__.get("_decode_allow_prefill_eplb", False)
            or _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB", False)
        )
        allow_fp8 = bool(
            mode != "ep_tp2"
            and not self.quantized_experts
            and _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_FP8_FUSE_ALL", False)
        )
        if (
            mode
            not in (
                "sparse",
                "ep_tp2",
                "chipmate",
                "full_moe",
                "full_stage_a",
                "full_stage_b",
            )
            or world not in (8, 16)
            or num_replicas not in (0, 1, 2, 4, 6, 8, 12, 16)
            or replica_cost_mode not in ("active", "tiles", "weighted")
            or graph.tpu_compile_tracer != "dynamo"
            or graph.use_spmd_compile
            or not torch.distributed.is_initialized()
            or torch.distributed.get_rank() != parallel.tp_rank
            or parallel.pp_size != 1
            or parallel.attn_dp_size != 1
            or parallel.attn_cp_size != 1
            or parallel.attn_dcp_size != 1
            or getattr(parallel, "moe_dp_size", 1) != 1
            or int(os.environ.get("WORLD_SIZE", "1")) != world
            or (
                self.__dict__.get("_eplb_num_replicas", 0)
                and (mode == "ep_tp2" or not allow_eplb)
            )
            or "_stacked_w13_weight" in ex._buffers
            or qblock_layout(ex)
            or (self.num_experts, self.top_k, self.expert_hidden_size) != (256, 8, 4096)
            or self.route_scale != 1.0
            or self.route_eps != 1e-15
            or tuple(self.gate.weight.shape) != (256, 8192)
            or self.gate.weight.dtype != torch.float32
            or self.e_score_correction_bias.dtype != torch.float32
        ):
            return

        norm = get_tpu_fused_rs_post_expert_norm_weight(ex)
        if (
            norm is None
            or tuple(norm.shape) != (4096,)
            or norm.dtype not in (torch.bfloat16, torch.float32)
        ):
            return

        has_shadow_fp4 = "_decode_fp4_w1" in self._buffers
        if not self.quantized_experts and not has_shadow_fp4:
            if allow_fp8:
                e_owner = 256 // world
                w_groups = int(ex.w13_weight.shape[0])
                valid_groups = (
                    (e_owner <= w_groups <= e_owner + 16)
                    if allow_eplb
                    else (w_groups == e_owner)
                )
                w1_sc = getattr(ex, "w13_weight_scale", None)
                w2_sc = getattr(ex, "w2_weight_scale", None)
                if (
                    parallel.moe_ep_size != world
                    or parallel.moe_ep_rank != parallel.tp_rank
                    or parallel.moe_tp_size != 1
                    or not ex.handles_moe_reduction
                    or not hasattr(ex, "_tpu_fused_rs_group_offset")
                    or getattr(ex, "weight_block_size", None) is not None
                    or ex.w13_weight.dtype != fp8_dtype
                    or ex.w2_weight.dtype != fp8_dtype
                    or not valid_groups
                    or tuple(ex.w13_weight.shape) != (w_groups, 4096, 8192)
                    or tuple(ex.w2_weight.shape) != (w_groups, 4096, 4096)
                    or w1_sc is None
                    or w2_sc is None
                    or w1_sc.dtype not in (torch.bfloat16, torch.float32)
                    or w2_sc.dtype not in (torch.bfloat16, torch.float32)
                    or w1_sc.numel() != w_groups * 8192
                    or w2_sc.numel() != w_groups * 4096
                ):
                    return
                from sglang_tpu.fp8_moe import _own_storage
                from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_op import (
                    SUPPORTED_FUSE_ALL_BATCHES,
                    get_muse_fuse_all_decode_op,
                )

                s1_2d = _own_storage(
                    w1_sc.data.reshape(w_groups, 8192)[:e_owner].contiguous()
                )
                s2_2d = _own_storage(
                    w2_sc.data.reshape(w_groups, 4096)[:e_owner].contiguous()
                )
                if num_replicas > 0:
                    bufs = self._buffers
                    rep_w1 = bufs.get("_fused_decode_rep_w1")
                    rep_s1 = bufs.get("_fused_decode_rep_s1")
                    rep_w2 = bufs.get("_fused_decode_rep_w2")
                    rep_s2 = bufs.get("_fused_decode_rep_s2")
                    replica_meta = bufs.get("_fused_decode_replica_meta")
                    if any(
                        t is None
                        for t in (rep_w1, rep_s1, rep_w2, rep_s2, replica_meta)
                    ):
                        return
                    if (
                        rep_w1.dtype != fp8_dtype
                        or tuple(rep_w1.shape) != (num_replicas, 4096, 8192)
                        or rep_w2.dtype != fp8_dtype
                        or tuple(rep_w2.shape) != (num_replicas, 4096, 4096)
                        or rep_s1.numel() != num_replicas * 8192
                        or rep_s2.numel() != num_replicas * 4096
                        or replica_meta.dtype != torch.int32
                        or tuple(replica_meta.shape) != (4, world * num_replicas)
                    ):
                        return
                self.register_buffer("_fused_decode_fp8_s1", s1_2d, persistent=False)
                self.register_buffer("_fused_decode_fp8_s2", s2_2d, persistent=False)
                self._register_fused_decode_vecs(norm)
                self.register_buffer(
                    "_fused_decode_rank",
                    ex._tpu_fused_rs_group_offset // w_groups,
                    persistent=False,
                )
                # Gate FP8 sparse decode to B <= 128 by default (wins -35..-76 us/L at B=16..128),
                # plus B = 384 under DECODE_B384=1 (ring3_8m wins -240..-252 us/L vs stock at B=384).
                fp8_batches = tuple(b for b in SUPPORTED_FUSE_ALL_BATCHES if b <= 128)
                max_dec = _decode_max_tokens()
                if max_dec >= 384:
                    fp8_batches = (*fp8_batches, 384)
                if world in (8, 16) and max_dec >= 512:
                    fp8_batches = (*fp8_batches, 512)
                self._fused_decode_batches = fp8_batches
                self._fused_decode_sharded_op = None
                self._fused_decode_v2_op = None
                self._fused_decode_v2_sharded_op = None
                self._fused_decode_v2_batches = ()
                self._fused_decode_num_replicas = num_replicas
                self._fused_decode_mode = "fp8_sparse"
                self._fused_decode_block = 256
                self._fused_decode_replica_cost_mode = replica_cost_mode
                self._fused_decode_op = get_muse_fuse_all_decode_op(
                    mode="fp8_sparse",
                    ep=world,
                    tp=1,
                    block=256,
                    num_replicas=num_replicas,
                    replica_cost_mode=replica_cost_mode,
                )
                return
            self._prepare_fuse_all_fp8_decode(
                mode=mode,
                world=world,
                parallel=parallel,
                ex=ex,
                norm=norm,
                num_replicas=num_replicas,
                replica_cost_mode=replica_cost_mode,
            )
            return

        w1_chk = self._buffers["_decode_fp4_w1"] if has_shadow_fp4 else ex.w13_weight
        s1_chk = (
            self._buffers["_decode_fp4_s1"] if has_shadow_fp4 else ex.w13_weight_scale
        )
        w2_chk = self._buffers["_decode_fp4_w2"] if has_shadow_fp4 else ex.w2_weight
        s2_chk = (
            self._buffers["_decode_fp4_s2"] if has_shadow_fp4 else ex.w2_weight_scale
        )
        if (
            w1_chk.dtype != torch.float4_e2m1fn_x2
            or w2_chk.dtype != torch.float4_e2m1fn_x2
            or s1_chk.dtype != torch.bfloat16
            or s2_chk.dtype != torch.bfloat16
            or s1_chk.ndim != 3
            or s1_chk.shape[1] <= 0
            or 4096 % s1_chk.shape[1] != 0
        ):
            return

        block = 4096 // int(s1_chk.shape[1])
        if block not in (16, 256) and not (
            block == 512 and mode != "chipmate"
        ):
            return

        if mode == "ep_tp2":
            ep_owners = world // 2
            tp_experts = 2
            e_owner = 256 // ep_owners
            if (
                parallel.moe_ep_size != ep_owners
                or parallel.moe_tp_size != 2
                or tuple(w1_chk.shape) != (e_owner, 4096, 2048)
                or tuple(w2_chk.shape) != (e_owner, 2048, 2048)
                or tuple(s1_chk.shape) != (e_owner, 4096 // block, 4096)
                or tuple(s2_chk.shape) != (e_owner, 2048 // block, 4096)
            ):
                return
            rank_t = torch.tensor(
                [parallel.tp_rank],
                dtype=torch.int32,
                device=w1_chk.device,
            )
        else:
            ep_owners = world
            tp_experts = 1
            e_owner = 256 // ep_owners
            w_groups = int(w2_chk.shape[0])
            valid_groups = (
                (e_owner <= w_groups <= e_owner + 16)
                if allow_eplb
                else (w_groups == e_owner)
            )
            is_pm = tuple(w1_chk.shape) == (2 * w_groups, 4096, 2048) and tuple(
                s1_chk.shape
            ) == (2 * w_groups, 4096 // block, 4096)
            is_std_w1 = tuple(w1_chk.shape) == (w_groups, 4096, 4096) and tuple(
                s1_chk.shape
            ) == (w_groups, 4096 // block, 8192)
            if (
                parallel.moe_ep_size != world
                or parallel.moe_ep_rank != parallel.tp_rank
                or parallel.moe_tp_size != 1
                or not ex.handles_moe_reduction
                or not hasattr(ex, "_tpu_fused_rs_group_offset")
                or not valid_groups
                or (not is_std_w1 and not is_pm)
                or tuple(w2_chk.shape) != (w_groups, 4096, 2048)
                or tuple(s2_chk.shape) != (w_groups, 4096 // block, 4096)
            ):
                return
            rank_t = ex._tpu_fused_rs_group_offset // w_groups

        pre_gain = None
        if mode in ("full_moe", "full_stage_b"):
            pre_w = getattr(self.pre_expert_proj, "weight", None)
            gain_fn = getattr(self.pre_expert_norm, "gain", None)
            pre_gain = gain_fn() if callable(gain_fn) else None
            if (
                pre_w is None
                or tuple(pre_w.shape) != (4096 // world, 8192)
                or pre_w.dtype != torch.bfloat16
                or pre_gain is None
                or tuple(pre_gain.shape) != (4096,)
                or pre_gain.dtype != torch.float32
            ):
                return
        if mode in ("full_moe", "full_stage_a"):
            post_w = getattr(self.post_expert_proj, "weight", None)
            if (
                post_w is None
                or tuple(post_w.shape) != (8192 // world, 4096)
                or post_w.dtype != torch.bfloat16
            ):
                return

        if num_replicas > 0:
            bufs = self._buffers
            rep_w1 = bufs.get("_fused_decode_rep_w1")
            rep_s1 = bufs.get("_fused_decode_rep_s1")
            rep_w2 = bufs.get("_fused_decode_rep_w2")
            rep_s2 = bufs.get("_fused_decode_rep_s2")
            replica_meta = bufs.get("_fused_decode_replica_meta")
            if any(t is None for t in (rep_w1, rep_s1, rep_w2, rep_s2, replica_meta)):
                return
            exp_rep_w1_rows = (
                (2 * num_replicas)
                if (mode != "ep_tp2" and w1_chk.shape[0] == 2 * w2_chk.shape[0])
                else num_replicas
            )
            if (
                rep_w1.dtype != w1_chk.dtype
                or tuple(rep_w1.shape) != (exp_rep_w1_rows, *w1_chk.shape[1:])
                or rep_s1.dtype != s1_chk.dtype
                or tuple(rep_s1.shape) != (exp_rep_w1_rows, *s1_chk.shape[1:])
                or rep_w2.dtype != w2_chk.dtype
                or tuple(rep_w2.shape) != (num_replicas, *w2_chk.shape[1:])
                or rep_s2.dtype != s2_chk.dtype
                or tuple(rep_s2.shape) != (num_replicas, *s2_chk.shape[1:])
                or replica_meta.dtype != torch.int32
                or tuple(replica_meta.shape) != (4, ep_owners * num_replicas)
            ):
                return

        from sglang_tpu.fp8_moe import _own_storage
        import sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_op as _fdo_mod

        SUPPORTED_FUSE_ALL_BATCHES = _fdo_mod.SUPPORTED_FUSE_ALL_BATCHES
        get_muse_ep_tp2_fallback_op = _fdo_mod.get_muse_ep_tp2_fallback_op
        get_muse_fuse_all_decode_op = _fdo_mod.get_muse_fuse_all_decode_op
        _batches_fn = getattr(_fdo_mod, "supported_fuse_all_batches", None)

        self._register_fused_decode_vecs(norm)
        self.register_buffer("_fused_decode_rank", rank_t, persistent=False)
        if pre_gain is not None:
            self.register_buffer(
                "_fused_decode_pre_gain",
                _own_storage(pre_gain.detach().reshape(1, -1).contiguous()),
                persistent=False,
            )
        base_batches = (
            _batches_fn(ep=ep_owners)
            if (mode == "sparse" and _batches_fn is not None)
            else SUPPORTED_FUSE_ALL_BATCHES
        )
        max_dec = _decode_max_tokens()
        ext_batches = base_batches
        if max_dec >= 384 and 384 not in ext_batches:
            ext_batches = (*ext_batches, 384)
        if world in (8, 16) and max_dec >= 512 and 512 not in ext_batches:
            ext_batches = (*ext_batches, 512)
        self._fused_decode_batches = (
            ext_batches
            if (is_full_moe or mode in ("sparse", "sparse_v2"))
            else SUPPORTED_FUSE_ALL_BATCHES
        )
        self._fused_decode_num_replicas = num_replicas
        self._fused_decode_mode = mode
        self._fused_decode_block = block
        self._fused_decode_replica_cost_mode = replica_cost_mode
        self._fused_decode_sharded_op = None
        self._fused_decode_v2_op = None
        self._fused_decode_v2_sharded_op = None
        self._fused_decode_v2_batches = ()
        if is_full_moe:
            from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_op import (
                get_muse_full_moe_decode_op,
            )

            use_kmajor = bool(
                _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_FULL_MOE_KMAJOR", True)
            )
            self._full_moe_use_kmajor = use_kmajor
            self._full_moe_max_bs = int(
                _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_FULL_MOE_MAX_BS", 128)
            )
            if use_kmajor:
                if mode in ("full_moe", "full_stage_b"):
                    self.register_buffer(
                        "_fused_gate_w_km",
                        self.gate.weight.detach().t().contiguous(),
                        persistent=False,
                    )
                    self.register_buffer(
                        "_fused_w_pre_km",
                        self.pre_expert_proj.weight.detach().t().contiguous(),
                        persistent=False,
                    )
                if mode in ("full_moe", "full_stage_a"):
                    self.register_buffer(
                        "_fused_w_post_km",
                        self.post_expert_proj.weight.detach().t().contiguous(),
                        persistent=False,
                    )

            full_submode = "full" if mode == "full_moe" else mode.removeprefix("full_")
            pre_eps = float(getattr(self.pre_expert_norm, "eps", 1e-5))
            self._fused_decode_op = get_muse_full_moe_decode_op(
                full_mode=full_submode,
                ep=ep_owners,
                block=block,
                num_replicas=num_replicas,
                replica_cost_mode=replica_cost_mode,
                router_multiplier=float(self.router_multiplier),
                pre_norm_eps=pre_eps,
            )
            hi_mode = (
                "sparse_v2"
                if (block == 16 and self.__dict__.get("_decode_sparse_v2", False))
                else "sparse"
            )
            self._fused_sparse_hi_op = get_muse_fuse_all_decode_op(
                mode=hi_mode,
                ep=ep_owners,
                tp=1,
                block=block,
                num_replicas=num_replicas,
                replica_cost_mode=replica_cost_mode,
                chipmate_xor=None,
            )
        else:
            has_w3_mask = "_fused_decode_w3_mask" in self._buffers
            force_v2_only = mode == "sparse" and (
                has_w3_mask or (w1_chk.shape[0] == 2 * w2_chk.shape[0])
            )
            self._fused_decode_v2_has_w3 = has_w3_mask
            if force_v2_only:
                self._fused_decode_mode = "sparse_v2"
                v2_only_op = get_muse_fuse_all_decode_op(
                    mode="sparse_v2",
                    ep=ep_owners,
                    tp=1,
                    block=block,
                    num_replicas=num_replicas,
                    replica_cost_mode=replica_cost_mode,
                    has_w3_mask=has_w3_mask,
                )
                self._fused_decode_op = v2_only_op
                self._fused_decode_v2_op = v2_only_op
                self._fused_decode_v2_batches = ext_batches
                if self.__dict__.get("_tpu_v2_extend_fallback", False):
                    # EXTEND through the token-sharded op (the decode-proven path);
                    # the replicated B=256 op hit e0200 semaphore halts on hardware.
                    self._fused_decode_v2_ext_sh_op = get_muse_fuse_all_decode_op(
                        mode="sparse_v2",
                        ep=ep_owners,
                        tp=1,
                        block=block,
                        num_replicas=num_replicas,
                        replica_cost_mode=replica_cost_mode,
                        return_sharded=True,
                        has_w3_mask=has_w3_mask,
                    )
            else:
                has_spec_slot = (
                    mode == "sparse"
                    and "_fused_decode_spec_slot" in self._buffers
                )
                self._fused_decode_has_spec_slot = has_spec_slot
                has_free_params = False
                if mode == "sparse" and tp_experts == 1:
                    has_free_params = self._prepare_nonuniform_free_buffers(
                        ep_owners=ep_owners,
                        batches=ext_batches,
                        device=w1_chk.device,
                    )
                self._fused_decode_has_free_params = has_free_params
                self._fused_decode_op = get_muse_fuse_all_decode_op(
                    mode=mode,
                    ep=ep_owners,
                    tp=tp_experts,
                    block=block,
                    num_replicas=num_replicas,
                    replica_cost_mode=replica_cost_mode,
                    chipmate_xor=chipmate_xor,
                    has_spec_slot=has_spec_slot,
                    has_free_params=has_free_params,
                )
                if mode == "sparse" and self.__dict__.get("_decode_sparse_v2", False):
                    v2_b_env = str(
                        _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_V2_BATCHES", "")
                    ).strip()
                    if v2_b_env.lower() == "all":
                        v2_b = ext_batches
                    elif v2_b_env:
                        v2_b = tuple(
                            int(x.strip()) for x in v2_b_env.split(",") if x.strip()
                        )
                    else:
                        k16_v2_b = (
                            (32, 64, 128, 256, 384, *( (512,) if (world in (8, 16) and _decode_max_tokens() >= 512) else () ))
                            if _decode_max_tokens() >= 384
                            else (32, 64, 128, 256)
                        )
                        v2_b = k16_v2_b if block == 16 else (64,)
                    self._fused_decode_v2_batches = v2_b
                    self._fused_decode_v2_op = get_muse_fuse_all_decode_op(
                        mode="sparse_v2",
                        ep=ep_owners,
                        tp=1,
                        block=block,
                        num_replicas=num_replicas,
                        replica_cost_mode=replica_cost_mode,
                        has_w3_mask=has_w3_mask,
                    )
        if mode == "ep_tp2":
            self._ep_tp2_fallback_op = get_muse_ep_tp2_fallback_op(
                ep=ep_owners,
                tp=tp_experts,
                block=block,
                chipmate_xor=chipmate_xor,
            )

    def _prepare_fuse_all_fp8_decode(
        self,
        *,
        mode: str,
        world: int,
        parallel,
        ex,
        norm: torch.Tensor,
        num_replicas: int = 0,
        replica_cost_mode: str,
    ) -> None:
        """Bind opt-in L0/L61 channelwise FP8 fuse-all decode op (gated to B<=128)."""
        if (
            mode == "ep_tp2"
            or not self.__dict__.get("_decode_sparse_fp8", False)
            or parallel.moe_ep_size != world
            or parallel.moe_ep_rank != parallel.tp_rank
            or parallel.moe_tp_size != 1
            or not ex.handles_moe_reduction
            or not hasattr(ex, "_tpu_fused_rs_group_offset")
            or ex.w13_weight.dtype != torch.float8_e4m3fn
            or ex.w2_weight.dtype != torch.float8_e4m3fn
        ):
            return
        e_owner = 256 // world
        w_groups = int(ex.w13_weight.shape[0])
        allow_eplb = bool(
            self.__dict__.get("_decode_allow_prefill_eplb", False)
            or _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB", False)
        )
        valid_groups = (
            (e_owner <= w_groups <= e_owner + 16)
            if allow_eplb
            else (w_groups == e_owner)
        )
        if (
            not valid_groups
            or tuple(ex.w13_weight.shape) != (w_groups, 4096, 8192)
            or tuple(ex.w2_weight.shape) != (w_groups, 4096, 4096)
            or tuple(ex.w13_weight_scale.shape) != (w_groups, 1, 1, 8192)
            or tuple(ex.w2_weight_scale.shape) != (w_groups, 1, 1, 4096)
        ):
            return
        eff_replicas = num_replicas
        if eff_replicas > 0:
            bufs = self._buffers
            rep_w1 = bufs.get("_fused_decode_rep_w1")
            rep_s1 = bufs.get("_fused_decode_rep_s1")
            rep_w2 = bufs.get("_fused_decode_rep_w2")
            rep_s2 = bufs.get("_fused_decode_rep_s2")
            replica_meta = bufs.get("_fused_decode_replica_meta")
            if (
                any(t is None for t in (rep_w1, rep_s1, rep_w2, rep_s2, replica_meta))
                or rep_w1.dtype != torch.float8_e4m3fn
                or tuple(rep_w1.shape) != (eff_replicas, 4096, 8192)
                or tuple(rep_w2.shape) != (eff_replicas, 4096, 4096)
                or tuple(replica_meta.shape) != (4, world * eff_replicas)
            ):
                eff_replicas = 0

        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_op import (
            SUPPORTED_FUSE_ALL_FP8_BATCHES,
            get_muse_fuse_all_decode_op,
        )

        self._register_fused_decode_vecs(norm)
        self.register_buffer(
            "_fused_decode_rank",
            ex._tpu_fused_rs_group_offset // w_groups,
            persistent=False,
        )
        self._fused_decode_batches = SUPPORTED_FUSE_ALL_FP8_BATCHES
        self._fused_decode_sharded_op = None
        self._fused_decode_v2_op = None
        self._fused_decode_v2_sharded_op = None
        self._fused_decode_v2_batches = ()
        self._fused_decode_num_replicas = eff_replicas
        self._fused_decode_mode = "sparse_fp8"
        self._fused_decode_block = 256
        self._fused_decode_replica_cost_mode = replica_cost_mode
        self._fused_decode_op = get_muse_fuse_all_decode_op(
            mode="sparse_fp8",
            ep=world,
            tp=1,
            num_replicas=eff_replicas,
            replica_cost_mode=replica_cost_mode,
        )

    def enable_sharded_moe_out(self) -> bool:
        """Eagerly prewarm token-sharded ``[B // tp_size, 4096]`` fused MoE decode ops."""
        fmode = self.__dict__.get("_fused_decode_mode", "")
        if self._fused_decode_op is None or fmode not in (
            "sparse",
            "sparse_v2",
            "fp8_sparse",
            "sparse_fp8",
            "ep_tp2",
        ):
            return False
        if self.__dict__.get("_fused_decode_sharded_op") is not None:
            return True
        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_op import (
            get_muse_fuse_all_decode_op,
        )

        num_rep = int(self.__dict__.get("_fused_decode_num_replicas", 0))
        cost_m = str(self.__dict__.get("_fused_decode_replica_cost_mode", "tiles"))
        blk = int(self.__dict__.get("_fused_decode_block", 256))
        has_w3 = bool(self.__dict__.get("_fused_decode_v2_has_w3", False))
        has_spec_slot = (
            fmode == "sparse"
            and bool(self.__dict__.get("_fused_decode_has_spec_slot", False))
        )
        has_free_params = (
            fmode == "sparse"
            and bool(self.__dict__.get("_fused_decode_has_free_params", False))
        )
        self._fused_decode_sharded_op = get_muse_fuse_all_decode_op(
            mode=fmode,
            ep=(self.tp_size // 2 if fmode == "ep_tp2" else self.tp_size),
            tp=(2 if fmode == "ep_tp2" else 1),
            block=blk,
            num_replicas=num_rep,
            replica_cost_mode=cost_m,
            return_sharded=True,
            has_w3_mask=(has_w3 and fmode == "sparse_v2"),
            has_spec_slot=has_spec_slot,
            has_free_params=has_free_params,
        )
        if self.__dict__.get("_fused_decode_v2_op") is not None:
            self._fused_decode_v2_sharded_op = get_muse_fuse_all_decode_op(
                mode="sparse_v2",
                ep=self.tp_size,
                tp=1,
                block=blk,
                num_replicas=num_rep,
                replica_cost_mode=cost_m,
                return_sharded=True,
                has_w3_mask=has_w3,
            )
        return True

    def can_return_sharded_moe_out(self, n_tok: int, *, decode: bool) -> bool:
        """Return True when ``forward(..., return_sharded_moe_out=True)`` emits ``[B // tp_size, 4096]``."""
        if (
            self.__dict__.get("_fused_decode_sharded_op") is None
            or not decode
            or n_tok < self.tp_size
            or n_tok % self.tp_size != 0
            or (n_tok == 512 and self.tp_size == 8)
            or n_tok not in self.__dict__.get("_fused_decode_batches", ())
        ):
            return False
        allow_eplb = bool(
            self.__dict__.get("_decode_allow_prefill_eplb", False)
            or _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB", False)
        )
        if self.__dict__.get("_eplb_num_replicas", 0) and not allow_eplb:
            return False
        from sglang_tpu.fused_rs_sequence_parallel import (
            get_fused_moe_sequence_parallel_plan,
        )

        return not any(get_fused_moe_sequence_parallel_plan())

    def _route(self, router_input: torch.Tensor) -> StandardTopKOutput:
        router_logits, _ = self.gate(router_input)
        out = self._route_scaled_logits(router_logits.float() * self.router_multiplier)
        return StandardTopKOutput(
            topk_weights=out.topk_weights,
            topk_ids=out.topk_ids,
            router_logits=router_logits,
        )

    def _combine_slots(
        self, slot_outputs: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        # slot_outputs: [num_tokens, top_k, expert_hidden]; non-local slots are 0,
        # and a zero row stays zero through the norm.
        dtype = slot_outputs.dtype
        if self.moe_tp_size > 1:
            # Expert TP: each rank holds a partial output, so sum before the norm,
            # in fp32 like the fused-RS kernel. That is 2 * top_k times the bytes of
            # summing the combined output, acceptable off the fused-RS path.
            slot_outputs = tensor_model_parallel_all_reduce(slot_outputs.float())
        normed = self.post_expert_norm(slot_outputs)
        combined = (normed * topk_weights.unsqueeze(-1)).to(dtype).sum(dim=1)
        if self.tp_size > 1 and self.moe_tp_size == 1:
            combined = tensor_model_parallel_all_reduce(combined)
        return combined

    def _gather_columns(
        self, shard: torch.Tensor, *, transpose_2d: bool = True
    ) -> torch.Tensor:
        """[T, N/tp] column shard -> [T, N] (or raw [tp * T, N/tp] when transpose_2d=False)."""
        max_bytes = 256 * 1024 if self.moe_tp_size > 1 else 128 * 1024
        use_os = self.oneshot_gather and (
            shard.numel() * shard.element_size() <= max_bytes
        )
        if not transpose_2d:
            if use_os:
                from sglang_tpu.oneshot_collectives import oneshot_all_gather

                return oneshot_all_gather(
                    shard.contiguous(),
                    rank_input=self._tp_rank_t,
                    world_size=self.tp_size,
                )
            return tensor_model_parallel_all_gather(shard.contiguous(), dim=0)
        if not use_os:
            # Prefill-sized or >=256 KiB EP8 shards: XLA's bandwidth-oriented all-gather.
            return tensor_model_parallel_all_gather(shard.contiguous())
        return _oneshot_gather_columns(
            shard, rank_t=self._tp_rank_t, world_size=self.tp_size
        )

    @torch.no_grad()
    def prepare_w7_moe_bridges(
        self,
        *,
        do_pre: bool = True,
        do_post: bool = True,
        router_bf16: bool = True,
        free_bf16: bool = False,
        tok_sharded: bool = False,
        chip_sharded: bool = False,
        tp2_wpost: bool = False,
    ) -> Tuple[bool, bool]:
        """Prepare K-major FP8 weights for Wave-7/Wave-8/Wave-9 decode collective bridges 1 & 2."""
        from sglang_tpu.kernels.decode_collective_bridges import (
            quantize_weight_fp8_k_major,
        )

        can_pair_ag = (
            ((tok_sharded and self.tp_size == 8) or (chip_sharded and self.tp_size in (8, 16)))
            and torch.distributed.is_initialized()
        )
        side = get_parallel().tp_rank & 1 if can_pair_ag else 0

        pre_ok = False
        if do_pre:
            wp_mod = self.pre_expert_proj
            gt_mod = self.gate
            if (
                wp_mod.bias is None
                and gt_mod.bias is None
                and wp_mod.weight.ndim == 2
                and gt_mod.weight.ndim == 2
                and wp_mod.weight.dtype == torch.bfloat16
                and wp_mod.weight.shape[0] > 0
                and wp_mod.weight.shape[0] % 256 == 0
                and wp_mod.weight.shape[1] % 128 == 0
                and gt_mod.weight.shape[0] % 256 == 0
                and gt_mod.weight.shape[1] == wp_mod.weight.shape[1]
            ):
                wpre_q, wpre_s_2d = quantize_weight_fp8_k_major(wp_mod.weight)
                wpre_s = _as_1d_fp8_scale(wpre_s_2d)
                r_dt = torch.bfloat16 if router_bf16 else torch.float32
                wrouter_km = gt_mod.weight.detach().to(r_dt).t().contiguous()
                _wait_for(wpre_q, wpre_s_2d, wpre_s, wrouter_km)
                self.register_buffer("_w7_wpre_w8k", wpre_q, persistent=False)
                self.register_buffer("_w7_spre", wpre_s, persistent=False)
                self.register_buffer("_w7_wrouter_km", wrouter_km, persistent=False)
                if can_pair_ag and "_w8_wpre_pair_w8k" not in self._buffers:
                    full_wpre = tensor_model_parallel_all_gather(wpre_q.contiguous())
                    full_spre = tensor_model_parallel_all_gather(wpre_s_2d.contiguous())
                    half_pre = full_wpre.shape[1] // 2
                    pair_wpre = full_wpre[
                        :, side * half_pre : (side + 1) * half_pre
                    ].contiguous()
                    pair_spre = _as_1d_fp8_scale(
                        full_spre[:, side * half_pre : (side + 1) * half_pre]
                    )
                    _wait_for(pair_wpre, pair_spre)
                    del full_wpre, full_spre
                    self.register_buffer(
                        "_w8_wpre_pair_w8k", pair_wpre, persistent=False
                    )
                    self.register_buffer("_w8_spre_pair", pair_spre, persistent=False)
                if free_bf16 and wp_mod.weight.device.type != "meta":
                    old_p = wp_mod.weight.data
                    wp_mod.weight = nn.Parameter(
                        torch.empty(
                            (0, old_p.shape[1]), dtype=old_p.dtype, device=old_p.device
                        ),
                        requires_grad=False,
                    )
                    _free_replaced_storage(old_p, wp_mod.weight.data)
                pre_ok = True

        post_ok = False
        if do_post:
            wpo_mod = self.post_expert_proj
            if (
                wpo_mod.bias is None
                and wpo_mod.weight.ndim == 2
                and wpo_mod.weight.dtype == torch.bfloat16
                and wpo_mod.weight.shape[0] > 0
                and wpo_mod.weight.shape[0] % 256 == 0
                and wpo_mod.weight.shape[1] % 128 == 0
            ):
                wpost_q, wpost_s_2d = quantize_weight_fp8_k_major(wpo_mod.weight)
                wpost_s = _as_1d_fp8_scale(wpost_s_2d)
                _wait_for(wpost_q, wpost_s_2d, wpost_s)
                self.register_buffer("_w7_wpost_w8k", wpost_q, persistent=False)
                self.register_buffer("_w7_spost", wpost_s, persistent=False)
                if tp2_wpost and can_pair_ag and self.tp_size in (8, 16) and "_w9_wpost_pair_w8k" not in self._buffers:
                    full_wpost = tensor_model_parallel_all_gather(wpost_q.contiguous())
                    full_spost = tensor_model_parallel_all_gather(
                        wpost_s_2d.contiguous()
                    )
                    half_post = full_wpost.shape[1] // 2
                    pair_wpost = full_wpost[
                        :, side * half_post : (side + 1) * half_post
                    ].contiguous()
                    pair_spost = _as_1d_fp8_scale(
                        full_spost[:, side * half_post : (side + 1) * half_post]
                    )
                    _wait_for(pair_wpost, pair_spost)
                    del full_wpost, full_spost
                    self.register_buffer(
                        "_w9_wpost_pair_w8k", pair_wpost, persistent=False
                    )
                    self.register_buffer("_w9_spost_pair", pair_spost, persistent=False)
                if free_bf16 and wpo_mod.weight.device.type != "meta":
                    old_po = wpo_mod.weight.data
                    wpo_mod.weight = nn.Parameter(
                        torch.empty(
                            (0, old_po.shape[1]),
                            dtype=old_po.dtype,
                            device=old_po.device,
                        ),
                        requires_grad=False,
                    )
                    _free_replaced_storage(old_po, wpo_mod.weight.data)
                post_ok = True
        return pre_ok, post_ok

    def _prepare_nonuniform_free_buffers(
        self,
        *,
        ep_owners: int,
        batches: Tuple[int, ...],
        device: torch.device,
    ) -> bool:
        """Precompute zero-compile per-bucket ``(4,) float32`` FREE params when opted in."""
        from sglang_tpu.fp8_moe import _own_storage
        from sglang_tpu.moe.pallas.fused_rs_muse.decode_hbm_breakers import (
            parse_nonuniform_free_spec,
            read_d1_large_batch_free,
            resolve_nonuniform_free_for_layer,
        )
        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_routing import (
            parse_free_expert_rows_spec,
        )
        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
            _read_sparse_env_overrides,
        )

        raw_spec = str(
            _env_get("SGLANG_TPU_MUSE_DECODE_NONUNIFORM_FREE", "")
        ).strip()
        if parse_nonuniform_free_spec(raw_spec) is None:
            return False

        d1_large_batch = read_d1_large_batch_free()
        (
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            base_min_p,
            base_free_rows,
            base_free_max_w,
            base_free_min_slot,
            _,
            _,
        ) = _read_sparse_env_overrides()
        for b_tok in batches:
            mp, f_rows, f_max_w, f_min_slot = resolve_nonuniform_free_for_layer(
                self.layer_idx,
                self.num_layers,
                int(b_tok),
                min_p_topk=base_min_p,
                free_rows=base_free_rows,
                free_max_w=base_free_max_w,
                free_min_slot=base_free_min_slot,
                parse_free_spec_fn=parse_free_expert_rows_spec,
                ep=ep_owners,
                spec=raw_spec,
                d1_large_batch=d1_large_batch,
            )
            vec = torch.tensor(
                [float(mp), float(f_rows), float(f_max_w), float(f_min_slot)],
                dtype=torch.float32,
            )
            buf = vec if device.type == "cpu" else _own_storage(vec.to(device=device, copy=True))
            self.register_buffer(
                f"_fused_decode_free_params_b{int(b_tok)}",
                buf,
                persistent=False,
            )
        return True

    def _free_params_for_batch(self, n_tok: int) -> Optional[torch.Tensor]:
        if not bool(self.__dict__.get("_fused_decode_has_free_params", False)):
            return None
        return self._buffers.get(f"_fused_decode_free_params_b{int(n_tok)}")

    def _register_fused_decode_vecs(self, norm: torch.Tensor) -> None:
        """Register storage-owned 1D and 2D router-bias / post-expert-norm buffers.

        Eliminates 124 per-step ``.unsqueeze(0)`` ``execute_as_strided`` ops across 62 layers
        and allows ``sparse`` / ``sparse_v2`` / ``fp8_sparse`` / ``sparse_fp8`` decode ops to
        consume 1D ``{0:T(1024)}`` vectors directly without ``{1,0:T(8,128)}`` HLO copies.
        """
        from sglang_tpu.fp8_moe import _own_storage

        bias_d = self.e_score_correction_bias.data
        if (
            bias_d.device.type != "cpu"
            or bias_d._base is not None
            or bias_d.storage_offset() != 0
            or bias_d.untyped_storage().nbytes()
            != bias_d.numel() * bias_d.element_size()
        ):
            fresh_b = bias_d.detach().reshape(-1).contiguous()
            self.e_score_correction_bias.data = (
                fresh_b.clone()
                if fresh_b.device.type == "cpu"
                else _own_storage(fresh_b)
            )
        fresh_n1 = norm.detach().reshape(-1).contiguous()
        norm_1d = (
            fresh_n1.clone()
            if fresh_n1.device.type == "cpu"
            else _own_storage(fresh_n1)
        )
        fresh_b2 = self.e_score_correction_bias.detach().reshape(1, -1).contiguous()
        bias_2d = (
            fresh_b2.clone()
            if fresh_b2.device.type == "cpu"
            else _own_storage(fresh_b2)
        )
        fresh_n2 = norm.detach().reshape(1, -1).contiguous()
        norm_2d = (
            fresh_n2.clone()
            if fresh_n2.device.type == "cpu"
            else _own_storage(fresh_n2)
        )
        self.register_buffer("_fused_decode_norm", norm_1d, persistent=False)
        self.register_buffer("_fused_decode_bias_2d", bias_2d, persistent=False)
        self.register_buffer("_fused_decode_norm_2d", norm_2d, persistent=False)

    def _bias_2d(self) -> torch.Tensor:
        buf = self._buffers.get("_fused_decode_bias_2d")
        if buf is not None:
            return buf
        return self.e_score_correction_bias.unsqueeze(0)

    def _norm_2d(self) -> torch.Tensor:
        buf = self._buffers.get("_fused_decode_norm_2d")
        if buf is not None:
            return buf
        return self._fused_decode_norm.unsqueeze(0)

    def _use_1d_decode_vecs(self, fmode: str) -> bool:
        if fmode not in ("sparse", "sparse_v2", "fp8_sparse", "sparse_fp8"):
            return False
        return os.environ.get("SGLANG_TPU_MUSE_DECODE_1D_MOE_VECS", "1").strip() not in (
            "0",
            "false",
            "False",
        )

    def fuses_pre_gather(self, n_tok: int, *, decode: bool) -> bool:
        """Return True when ``forward`` fuses ``gate + pre_expert_proj + AG`` in-kernel."""
        max_bs = int(self.__dict__.get("_full_moe_max_bs", 128))
        if (
            self._fused_decode_op is None
            or not decode
            or self.__dict__.get("_fused_decode_mode", "")
            not in ("full_moe", "full_stage_b")
            or n_tok not in self.__dict__.get("_fused_decode_batches", (16, 32))
            or n_tok > max_bs
        ):
            return False
        allow_eplb = bool(
            self.__dict__.get("_decode_allow_prefill_eplb", False)
            or _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB", False)
        )
        if self.__dict__.get("_eplb_num_replicas", 0) and not allow_eplb:
            return False
        from sglang_tpu.fused_rs_sequence_parallel import (
            get_fused_moe_sequence_parallel_plan,
        )

        return not any(get_fused_moe_sequence_parallel_plan())

    def _route_scaled_logits(
        self, scaled_logits: torch.Tensor, *, prerouted: bool = False
    ) -> StandardTopKOutput:
        """Compute Top-K routing directly from pre-scaled ``router_logits * router_multiplier``."""
        eplb_replicas = int(self.__dict__.get("_eplb_num_replicas", 0))

        def _map_eplb_fallback(ids_i32: torch.Tensor) -> torch.Tensor:
            if eplb_replicas <= 0:
                return ids_i32
            from sglang_tpu.muse_prefill_kernels.eplb import (
                map_torch_fallback_topk_ids,
            )

            ep_size = int(self.__dict__.get("_eplb_ep_size", 8))
            return map_torch_fallback_topk_ids(
                ids_i32,
                num_replicas=eplb_replicas,
                ep_size=ep_size,
                num_base_local=self.num_experts // ep_size,
            )

        if prerouted:
            topk_weights = scaled_logits[:, : self.top_k].contiguous()
            topk_ids_i32 = _map_eplb_fallback(
                scaled_logits[:, 8 : 8 + self.top_k].to(torch.int32)
            )
            return StandardTopKOutput(
                topk_weights=topk_weights,
                topk_ids=topk_ids_i32,
                router_logits=scaled_logits,
            )
        if (
            self._decode_fused_router
            and 0 <= eplb_replicas <= 8
            and 0 < scaled_logits.shape[0] <= _decode_max_tokens()
            and (scaled_logits.shape[0] == 1 or scaled_logits.shape[0] % 8 == 0)
        ):
            from sglang_tpu.moe.pallas.fused_rs_muse.decode_norm_router import (
                get_muse_decode_router_topk_op,
            )

            router_op = (
                get_muse_decode_router_topk_op()
                if eplb_replicas == 0
                else get_muse_decode_router_topk_op(
                    eplb_replicas, int(self.__dict__.get("_eplb_ep_size", 8))
                )
            )
            topk_weights, topk_ids_i32 = router_op(
                scaled_logits.float(),
                self.e_score_correction_bias,
                self.top_k,
                float(self.route_eps),
                float(self.route_scale),
            )
            return StandardTopKOutput(
                topk_weights=topk_weights,
                topk_ids=topk_ids_i32,
                router_logits=scaled_logits,
            )
        scores = torch.sigmoid(scaled_logits.float())
        _, topk_ids = torch.topk(
            scores + self.e_score_correction_bias, self.top_k, dim=-1
        )
        expert_ids = torch.arange(scores.shape[-1], device=scores.device)
        topk_scores = torch.where(
            topk_ids.unsqueeze(-1) == expert_ids, scores.unsqueeze(1), 0.0
        ).sum(dim=-1)
        topk_weights = (
            topk_scores
            / (topk_scores.sum(dim=-1, keepdim=True) + self.route_eps)
            * self.route_scale
        )
        topk_ids_i32 = _map_eplb_fallback(topk_ids.to(torch.int32))
        return StandardTopKOutput(
            topk_weights=topk_weights,
            topk_ids=topk_ids_i32,
            router_logits=scaled_logits,
        )

    def fuses_post_gather(self, n_tok: int, *, decode: bool) -> bool:
        """Return True when ``forward`` returns a gathered ``[B, 8192]`` tensor in-kernel."""
        max_bs = int(self.__dict__.get("_full_moe_max_bs", 128))
        if (
            self._fused_decode_op is None
            or not decode
            or self.__dict__.get("_fused_decode_mode", "")
            not in ("full_moe", "full_stage_a")
            or n_tok not in self.__dict__.get("_fused_decode_batches", (16, 32))
            or n_tok > max_bs
        ):
            return False
        allow_eplb = bool(
            self.__dict__.get("_decode_allow_prefill_eplb", False)
            or _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB", False)
        )
        if self.__dict__.get("_eplb_num_replicas", 0) and not allow_eplb:
            return False
        from sglang_tpu.fused_rs_sequence_parallel import (
            get_fused_moe_sequence_parallel_plan,
        )

        return not any(get_fused_moe_sequence_parallel_plan())

    def forward(
        self,
        hidden_states: Optional[torch.Tensor],
        router_input: Optional[torch.Tensor],
        return_untransposed_gather: bool = False,
        decode: bool = False,
        precomputed_moe_inputs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_unprojected_moe_out: bool = False,
        return_sharded_moe_out: bool = False,
        prerouted_router_topk: bool = False,
    ) -> torch.Tensor:
        use_fused = False
        batches = self.__dict__.get("_fused_decode_batches", (16, 32))
        allow_eplb = bool(
            self.__dict__.get("_decode_allow_prefill_eplb", False)
            or _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB", False)
        )
        if precomputed_moe_inputs is not None:
            scaled_logits_in, pre_expert_in = precomputed_moe_inputs
            n_tok_in = pre_expert_in.shape[0]
            can_dtype = (
                scaled_logits_in.dtype == torch.float32
                and pre_expert_in.dtype == torch.bfloat16
            )
        else:
            assert router_input is not None and hidden_states is not None
            n_tok_in = router_input.shape[0]
            can_dtype = (
                router_input.dtype == torch.float32
                and hidden_states.dtype == torch.bfloat16
            )
        if (
            self._fused_decode_op is not None
            and decode
            and n_tok_in in batches
            and not (n_tok_in == 512 and self.tp_size == 8)
            and can_dtype
            and (
                not self.__dict__.get("_eplb_num_replicas", 0)
                or (allow_eplb and self.__dict__.get("_fused_decode_mode") != "ep_tp2")
            )
        ):
            from sglang_tpu.fused_rs_sequence_parallel import (
                get_fused_moe_sequence_parallel_plan,
            )

            use_fused = not any(get_fused_moe_sequence_parallel_plan())

        fmode = self.__dict__.get("_fused_decode_mode", "") if use_fused else ""
        active_op = self._fused_decode_op
        if (
            use_fused
            and fmode in ("full_moe", "full_stage_a", "full_stage_b")
            and n_tok_in > int(self.__dict__.get("_full_moe_max_bs", 128))
        ):
            hi_op = self.__dict__.get("_fused_sparse_hi_op")
            if hi_op is not None:
                fmode = "sparse"
                active_op = hi_op
            else:
                use_fused = False
                fmode = ""

        use_km = bool(self.__dict__.get("_full_moe_use_kmajor", False))
        if (
            precomputed_moe_inputs is None
            and not return_unprojected_moe_out
            and not return_sharded_moe_out
            and use_fused
            and fmode in ("full_moe", "full_stage_b")
        ):
            ex = self.experts
            has_sh = has_kn_weight(self, "_decode_fp4_w1")
            w1_arg = resolve_kn_weight(self, "_decode_fp4_w1") if has_sh else resolve_kn_weight(ex, "w13_weight")
            s1_arg = resolve_kn_weight(self, "_decode_fp4_s1") if has_sh else resolve_kn_weight(ex, "w13_weight_scale")
            w2_arg = resolve_kn_weight(self, "_decode_fp4_w2") if has_sh else resolve_kn_weight(ex, "w2_weight")
            s2_arg = resolve_kn_weight(self, "_decode_fp4_s2") if has_sh else resolve_kn_weight(ex, "w2_weight_scale")
            gate_w_arg = self._fused_gate_w_km if use_km else self.gate.weight
            w_pre_arg = self._fused_w_pre_km if use_km else self.pre_expert_proj.weight
            rep_args = (
                (
                    resolve_kn_weight(self, "_fused_decode_rep_w1"),
                    resolve_kn_weight(self, "_fused_decode_rep_s1"),
                    resolve_kn_weight(self, "_fused_decode_rep_w2"),
                    resolve_kn_weight(self, "_fused_decode_rep_s2"),
                    resolve_kn_weight(self, "_fused_decode_replica_meta"),
                )
                if self.__dict__.get("_fused_decode_num_replicas", 0) > 0
                else ()
            )
            if fmode == "full_moe":
                w_post_arg = (
                    self._fused_w_post_km if use_km else self.post_expert_proj.weight
                )
                out_full = active_op(
                    self._fused_decode_rank,
                    hidden_states,
                    router_input,
                    gate_w_arg,
                    self._bias_2d(),
                    w_pre_arg,
                    self._fused_decode_pre_gain,
                    w1_arg,
                    s1_arg,
                    w2_arg,
                    s2_arg,
                    self._norm_2d(),
                    w_post_arg,
                    *rep_args,
                )
                if return_untransposed_gather and self.tp_size > 1:
                    b_tok = out_full.shape[0]
                    cols = out_full.shape[1] // self.tp_size
                    return (
                        out_full.view(b_tok, self.tp_size, cols)
                        .transpose(0, 1)
                        .reshape(self.tp_size * b_tok, cols)
                    )
                return out_full

            output = active_op(
                self._fused_decode_rank,
                hidden_states,
                router_input,
                gate_w_arg,
                self._bias_2d(),
                w_pre_arg,
                self._fused_decode_pre_gain,
                w1_arg,
                s1_arg,
                w2_arg,
                s2_arg,
                self._norm_2d(),
                *rep_args,
            )
            output, _ = self.post_expert_proj(output)
            if self._manual_post_gather:
                output = self._gather_columns(
                    output, transpose_2d=not return_untransposed_gather
                )
            return output

        if precomputed_moe_inputs is not None:
            scaled_router_logits, expert_input = precomputed_moe_inputs
            if not use_fused:
                topk_output = self._route_scaled_logits(
                    scaled_router_logits, prerouted=prerouted_router_topk
                )
        else:
            assert router_input is not None and hidden_states is not None
            if use_fused:
                source_logits, _ = self.gate(router_input)
                scaled_router_logits = source_logits.float() * self.router_multiplier
            else:
                topk_output = self._route(router_input)
            w7_wpre = (
                self._buffers.get("_w7_wpre_w8k") if hasattr(self, "_buffers") else None
            )
            if w7_wpre is not None and self.pre_expert_proj.weight.shape[0] == 0:
                expert_input = (
                    torch.matmul(hidden_states, w7_wpre.to(hidden_states.dtype)).float()
                    * self._buffers["_w7_spre"]
                ).to(hidden_states.dtype)
                if (
                    getattr(self.pre_expert_proj, "gather_output", False)
                    and self.tp_size > 1
                ):
                    expert_input = tensor_model_parallel_all_gather(
                        expert_input.contiguous()
                    )
            elif (
                w7_wpre is None
                and self.pre_expert_proj.weight.shape[0] == 0
                and (pk_pre := self.__dict__.get("_pk_pre_ctx")) is not None
            ):
                pk_w, pk_tp, pk_rank = pk_pre
                pk_wpool = resolve_kn_weight(pk_w, "wpool")
                need_gather = (
                    getattr(self.pre_expert_proj, "gather_output", False)
                    and self.tp_size > 1
                )
                if need_gather and not self.oneshot_gather:
                    expert_input = (
                        torch.matmul(
                            hidden_states, pk_wpool.to(hidden_states.dtype)
                        ).float()
                        * pk_w.wpool_scale
                    ).to(hidden_states.dtype)
                else:
                    pre_loc = pk_wpool.shape[1] // pk_tp
                    c0 = pk_rank * pre_loc
                    c1 = c0 + pre_loc
                    expert_input = (
                        torch.matmul(
                            hidden_states,
                            pk_wpool[:, c0:c1].to(hidden_states.dtype),
                        ).float()
                        * pk_w.wpool_scale[c0:c1]
                    ).to(hidden_states.dtype)
            else:
                expert_input, _ = self.pre_expert_proj(hidden_states)
            if self.oneshot_gather:
                expert_input = self._gather_columns(expert_input)
            expert_input = self.pre_expert_norm(expert_input)
        if (
            not return_unprojected_moe_out
            and not return_sharded_moe_out
            and use_fused
            and fmode == "full_stage_a"
        ):
            ex = self.experts
            has_sh = has_kn_weight(self, "_decode_fp4_w1")
            w1_arg = resolve_kn_weight(self, "_decode_fp4_w1") if has_sh else resolve_kn_weight(ex, "w13_weight")
            s1_arg = resolve_kn_weight(self, "_decode_fp4_s1") if has_sh else resolve_kn_weight(ex, "w13_weight_scale")
            w2_arg = resolve_kn_weight(self, "_decode_fp4_w2") if has_sh else resolve_kn_weight(ex, "w2_weight")
            s2_arg = resolve_kn_weight(self, "_decode_fp4_s2") if has_sh else resolve_kn_weight(ex, "w2_weight_scale")
            w_post_arg = (
                self._fused_w_post_km if use_km else self.post_expert_proj.weight
            )
            rep_args = (
                (
                    resolve_kn_weight(self, "_fused_decode_rep_w1"),
                    resolve_kn_weight(self, "_fused_decode_rep_s1"),
                    resolve_kn_weight(self, "_fused_decode_rep_w2"),
                    resolve_kn_weight(self, "_fused_decode_rep_s2"),
                    resolve_kn_weight(self, "_fused_decode_replica_meta"),
                )
                if self.__dict__.get("_fused_decode_num_replicas", 0) > 0
                else ()
            )
            out_sa = active_op(
                self._fused_decode_rank,
                scaled_router_logits,
                self._bias_2d(),
                expert_input,
                w1_arg,
                s1_arg,
                w2_arg,
                s2_arg,
                self._norm_2d(),
                w_post_arg,
                *rep_args,
            )
            if return_untransposed_gather and self.tp_size > 1:
                b_tok = out_sa.shape[0]
                cols = out_sa.shape[1] // self.tp_size
                return (
                    out_sa.view(b_tok, self.tp_size, cols)
                    .transpose(0, 1)
                    .reshape(self.tp_size * b_tok, cols)
                )
            return out_sa
        if return_sharded_moe_out:
            sh_op = self.__dict__.get("_fused_decode_sharded_op")
            if (
                not use_fused
                or sh_op is None
                or n_tok_in < self.tp_size
                or n_tok_in % self.tp_size != 0
            ):
                raise RuntimeError(
                    "MuseSparkMoE return_sharded_moe_out=True requires a prewarmed "
                    f"fused sparse decode op and batch divisible by tp_size={self.tp_size}, "
                    f"got use_fused={use_fused}, n_tok={n_tok_in}"
                )
        if use_fused:
            ex = self.experts
            has_sh = has_kn_weight(self, "_decode_fp4_w1")
            w1_arg = resolve_kn_weight(self, "_decode_fp4_w1") if has_sh else resolve_kn_weight(ex, "w13_weight")
            s1_arg = (
                resolve_kn_weight(self, "_decode_fp4_s1")
                if has_sh
                else self._buffers.get(
                    "_fused_decode_fp8_s1", resolve_kn_weight(ex, "w13_weight_scale")
                )
            )
            w2_arg = resolve_kn_weight(self, "_decode_fp4_w2") if has_sh else resolve_kn_weight(ex, "w2_weight")
            s2_arg = (
                resolve_kn_weight(self, "_decode_fp4_s2")
                if has_sh
                else self._buffers.get(
                    "_fused_decode_fp8_s2", resolve_kn_weight(ex, "w2_weight_scale")
                )
            )
            if (
                not prerouted_router_topk
                and bool(_env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE1_FUSE_TOPK", False))
                and int(_env_get("SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES", 0))
                in (1, 3, 4)
            ):
                tk_out = self._route_scaled_logits(
                    scaled_router_logits, prerouted=False
                )
                packed_lg = torch.zeros_like(scaled_router_logits, dtype=torch.float32)
                packed_lg[:, : self.top_k] = tk_out.topk_weights
                packed_lg[:, 8 : 8 + self.top_k] = tk_out.topk_ids.to(torch.float32)
                valid_hit = tk_out.topk_weights > 0.0
                e_ids = torch.arange(
                    256, device=scaled_router_logits.device, dtype=torch.int32
                )
                cnts = (
                    ((tk_out.topk_ids.unsqueeze(-1) == e_ids) & valid_hit.unsqueeze(-1))
                    .sum(dim=(0, 1))
                    .to(torch.float32)
                )
                packed_lg[0, 128:256] = cnts[:128]
                packed_lg[1, 128:256] = cnts[128:256]
                scaled_router_logits = packed_lg
            use_1d_vecs = self._use_1d_decode_vecs(fmode)
            base_args = (
                self._fused_decode_rank,
                scaled_router_logits,
                self.e_score_correction_bias if use_1d_vecs else self._bias_2d(),
                expert_input,
                w1_arg,
                s1_arg,
                w2_arg,
                s2_arg,
                self._fused_decode_norm if use_1d_vecs else self._norm_2d(),
            )
            use_v2_b = n_tok_in in self.__dict__.get("_fused_decode_v2_batches", ())
            v2_sh_op = self.__dict__.get("_fused_decode_v2_sharded_op")
            sharded_op = self.__dict__.get("_fused_decode_sharded_op")
            if return_sharded_moe_out:
                fused_op = (
                    v2_sh_op if (use_v2_b and v2_sh_op is not None) else sharded_op
                )
            else:
                fused_op = (
                    self._fused_decode_v2_op
                    if (
                        self.__dict__.get("_fused_decode_v2_op") is not None
                        and use_v2_b
                    )
                    else active_op
                )
            is_v2_call = fused_op in (
                self.__dict__.get("_fused_decode_v2_op"),
                v2_sh_op,
            )
            w3_tail = (
                (self._fused_decode_w3_mask,)
                if (is_v2_call and self.__dict__.get("_fused_decode_v2_has_w3", False))
                else ()
            )
            spec_tail = (
                (resolve_kn_weight(self, "_fused_decode_spec_slot"),)
                if (
                    not is_v2_call
                    and self.__dict__.get("_fused_decode_has_spec_slot", False)
                )
                else ()
            )
            fp_buf = (
                self._free_params_for_batch(n_tok_in)
                if (not is_v2_call and fmode == "sparse")
                else None
            )
            fp_tail = (fp_buf,) if fp_buf is not None else ()
            if self.__dict__.get("_fused_decode_num_replicas", 0) > 0:
                output = fused_op(
                    *base_args,
                    resolve_kn_weight(self, "_fused_decode_rep_w1"),
                    resolve_kn_weight(self, "_fused_decode_rep_s1"),
                    resolve_kn_weight(self, "_fused_decode_rep_w2"),
                    resolve_kn_weight(self, "_fused_decode_rep_s2"),
                    resolve_kn_weight(self, "_fused_decode_replica_meta"),
                    *w3_tail,
                    *spec_tail,
                    *fp_tail,
                )
            else:
                output = fused_op(*base_args, *w3_tail, *spec_tail, *fp_tail)
            if return_sharded_moe_out:
                return output
        elif self.__dict__.get("_tpu_v2_extend_fallback", False):
            v2_ext_op = self.__dict__.get("_fused_decode_v2_op")
            if v2_ext_op is None:
                raise RuntimeError(
                    "MuseSparkMoE _tpu_v2_extend_fallback requires _fused_decode_v2_op"
                )
            ex = self.experts
            has_sh = has_kn_weight(self, "_decode_fp4_w1")
            w1_arg = resolve_kn_weight(self, "_decode_fp4_w1") if has_sh else resolve_kn_weight(ex, "w13_weight")
            s1_arg = resolve_kn_weight(self, "_decode_fp4_s1") if has_sh else resolve_kn_weight(ex, "w13_weight_scale")
            w2_arg = resolve_kn_weight(self, "_decode_fp4_w2") if has_sh else resolve_kn_weight(ex, "w2_weight")
            s2_arg = resolve_kn_weight(self, "_decode_fp4_s2") if has_sh else resolve_kn_weight(ex, "w2_weight_scale")
            scaled_ext_logits = (
                scaled_router_logits
                if precomputed_moe_inputs is not None
                else (topk_output.router_logits.float() * self.router_multiplier)
            )
            use_1d_ext = self._use_1d_decode_vecs("sparse_v2")
            bias_2d_ext = (
                self.e_score_correction_bias if use_1d_ext else self._bias_2d()
            )
            norm_2d_ext = (
                self._fused_decode_norm if use_1d_ext else self._norm_2d()
            )
            rep_tail = (
                (
                    resolve_kn_weight(self, "_fused_decode_rep_w1"),
                    resolve_kn_weight(self, "_fused_decode_rep_s1"),
                    resolve_kn_weight(self, "_fused_decode_rep_w2"),
                    resolve_kn_weight(self, "_fused_decode_rep_s2"),
                    resolve_kn_weight(self, "_fused_decode_replica_meta"),
                )
                if self.__dict__.get("_fused_decode_num_replicas", 0) > 0
                else ()
            )
            w3_tail = (
                (self._fused_decode_w3_mask,)
                if self.__dict__.get("_fused_decode_v2_has_w3", False)
                else ()
            )
            ext_sh_op = self.__dict__.get("_fused_decode_v2_ext_sh_op")
            n_tok = expert_input.shape[0]
            step_b = 256
            chunks = []
            chunk_rows = []
            for s in range(0, n_tok, step_b):
                lg_c = scaled_ext_logits[s : s + step_b]
                x_c = expert_input[s : s + step_b]
                rem = x_c.shape[0]
                b_pad = 64 if rem <= 64 else (128 if rem <= 128 else 256)
                if rem < b_pad:
                    pad_r = b_pad - rem
                    lg_c = torch.cat(
                        [
                            lg_c,
                            torch.full(
                                (pad_r, lg_c.shape[1]),
                                float("nan"),
                                dtype=lg_c.dtype,
                                device=lg_c.device,
                            ),
                        ],
                        dim=0,
                    )
                    x_c = torch.cat(
                        [
                            x_c,
                            torch.zeros(
                                (pad_r, x_c.shape[1]),
                                dtype=x_c.dtype,
                                device=x_c.device,
                            ),
                        ],
                        dim=0,
                    )
                out_c = (ext_sh_op or v2_ext_op)(
                    self._fused_decode_rank,
                    lg_c,
                    bias_2d_ext,
                    x_c,
                    w1_arg,
                    s1_arg,
                    w2_arg,
                    s2_arg,
                    norm_2d_ext,
                    *rep_tail,
                    *w3_tail,
                )
                if ext_sh_op is None:
                    chunks.append(out_c[:rem])
                else:
                    chunks.append(out_c)
                    chunk_rows.append((b_pad // self.tp_size, rem))
            if ext_sh_op is None:
                output = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            else:
                output = _gather_token_sharded_chunks(chunks, chunk_rows, self.tp_size)
        else:
            ep_tp2_fallback = self.__dict__.get("_ep_tp2_fallback_op")
            if self.experts.__dict__.get("_tpu_ep_tp2_packed_fp4", False):
                if ep_tp2_fallback is None:
                    raise RuntimeError(
                        "MuseSparkMoE hybrid EPxTP2 packed-FP4 weights require "
                        "_ep_tp2_fallback_op for non-fused batches"
                    )
                ex = self.experts
                w1_ep = resolve_kn_weight(ex, "w13_weight")
                s1_ep = resolve_kn_weight(ex, "w13_weight_scale")
                w2_ep = resolve_kn_weight(ex, "w2_weight")
                s2_ep = resolve_kn_weight(ex, "w2_weight_scale")
                max_chunk = 4096
                n_tok = expert_input.shape[0]
                if n_tok <= max_chunk:
                    output = ep_tp2_fallback(
                        self._fused_decode_rank,
                        expert_input,
                        topk_output.topk_weights,
                        topk_output.topk_ids,
                        w1_ep,
                        s1_ep,
                        w2_ep,
                        s2_ep,
                        self._fused_decode_norm,
                    )
                else:
                    chunks = [
                        ep_tp2_fallback(
                            self._fused_decode_rank,
                            expert_input[s : s + max_chunk],
                            topk_output.topk_weights[s : s + max_chunk],
                            topk_output.topk_ids[s : s + max_chunk],
                            w1_ep,
                            s1_ep,
                            w2_ep,
                            s2_ep,
                            self._fused_decode_norm,
                        )
                        for s in range(0, n_tok, max_chunk)
                    ]
                    output = torch.cat(chunks, dim=0)
            else:
                output = self.experts(expert_input, topk_output)
                if not self.experts.handles_moe_reduction:
                    output = self._combine_slots(output, topk_output.topk_weights)
        if return_unprojected_moe_out:
            return output
        w7_wpost = (
            self._buffers.get("_w7_wpost_w8k") if hasattr(self, "_buffers") else None
        )
        if w7_wpost is not None and self.post_expert_proj.weight.shape[0] == 0:
            output = (
                torch.matmul(output, w7_wpost.to(output.dtype)).float()
                * self._buffers["_w7_spost"]
            ).to(output.dtype)
            if (
                getattr(self.post_expert_proj, "gather_output", False)
                and self.tp_size > 1
            ):
                output = tensor_model_parallel_all_gather(output.contiguous())
        elif (
            w7_wpost is None
            and self.post_expert_proj.weight.shape[0] == 0
            and (pk_post := self.__dict__.get("_pk_post_ctx")) is not None
        ):
            pk_w, pk_tp, pk_rank = pk_post
            pk_wunpool = resolve_kn_weight(pk_w, "wunpool")
            wun_sc = (
                pk_w.wunpool_scale[0]
                if pk_w.wunpool_scale.ndim == 2
                else pk_w.wunpool_scale
            )
            need_gather = (
                getattr(self.post_expert_proj, "gather_output", False)
                and self.tp_size > 1
            )
            if need_gather and not self._manual_post_gather:
                output = (
                    torch.matmul(output, pk_wunpool.to(output.dtype)).float()
                    * wun_sc
                ).to(output.dtype)
            else:
                post_loc = pk_wunpool.shape[1] // pk_tp
                c0 = pk_rank * post_loc
                c1 = c0 + post_loc
                output = (
                    torch.matmul(
                        output, pk_wunpool[:, c0:c1].to(output.dtype)
                    ).float()
                    * wun_sc[c0:c1]
                ).to(output.dtype)
        else:
            output, _ = self.post_expert_proj(output)
        if self._manual_post_gather:
            output = self._gather_columns(
                output, transpose_2d=not return_untransposed_gather
            )
        return output


class MuseSparkDecoderLayer(nn.Module):
    def __init__(
        self,
        config: MuseSparkTextConfig,
        layer_idx: int,
        rotary_emb: MuseSparkInterleavedRope,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        hidden = config.hidden_size
        self.input_layernorm = MuseSparkRMSNorm(
            hidden, eps=config.rms_norm_eps, gain_center=1.0
        )
        self.self_attn = MuseSparkAttention(
            config, layer_idx, rotary_emb, add_prefix("self_attn", prefix)
        )
        self.post_attention_layernorm = MuseSparkRMSNorm(
            hidden, eps=config.post_norm_eps, has_weight=False
        )
        self.post_attention_residual_gate = MuseSparkGatedResidual(
            hidden, temperature=config.residual_gate_temperature
        )
        self.pre_feedforward_layernorm = MuseSparkRMSNorm(
            hidden, eps=config.rms_norm_eps, gain_center=1.0
        )
        self.mlp = MuseSparkMoE(
            config, layer_idx, quant_config, add_prefix("mlp", prefix)
        )
        self.post_feedforward_layernorm = MuseSparkRMSNorm(
            hidden, eps=config.post_norm_eps, gain_center=1.0, scale_input=True
        )
        self.post_feedforward_residual_gate = MuseSparkGatedResidual(
            hidden, temperature=config.residual_gate_temperature
        )
        self._decode_norm_layout = (
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_NORM_LAYOUT.get()
        )
        self._decode_fuse_target_verify = bool(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_FUSE_TARGET_VERIFY.get()
            or _env_get("SGLANG_TPU_MUSE_VERIFY_BRIDGE_LIFT", False)
        )
        self._decode_col_bridges = int(
            _env_get("SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES", 0)
        )
        if self._decode_col_bridges not in (0, 1, 2, 3, 4, 5, 6):
            raise ValueError(
                "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES must be in 0..6, "
                f"got {self._decode_col_bridges}"
            )
        self._decode_fused_o_proj_ar = int(
            _env_get("SGLANG_TPU_MUSE_DECODE_FUSED_O_PROJ_AR", 0)
        )
        self._decode_attn_qkv_tpar_auto = False
        if self._decode_fused_o_proj_ar == 0 and bool(
            _env_get("SGLANG_TPU_MUSE_DECODE_ATTN_QKV_TPAR", False)
        ):
            # Proven fastest lossless composition: standalone XOR=1 bridge_all_reduce (mode=2)
            # feeding nl>=2 muse_decode_res_norm (0/0 LLO spills, wins across B=16..256 on TP8
            # and B=16..128 on TP16), or fused tp_ar_res_norm (mode=1) when decode_norm_layout < 2.
            self._decode_fused_o_proj_ar = 2 if self._decode_norm_layout >= 2 else 1
            self._decode_attn_qkv_tpar_auto = True
        if self._decode_fused_o_proj_ar not in (0, 1, 2, 3):
            raise ValueError(
                "SGLANG_TPU_MUSE_DECODE_FUSED_O_PROJ_AR must be one of (0, 1, 2, 3), "
                f"got {self._decode_fused_o_proj_ar}"
            )
        if self._decode_norm_layout > 0:
            from sglang_tpu.moe.pallas.fused_rs_muse.decode_norm_router import (
                get_muse_decode_res_norm_op,
                get_muse_decode_res_only_op,
                get_muse_decode_rmsnorm_op,
                get_muse_decode_tp_ag_res_norm_op,
                get_muse_decode_tp_ag_res_only_op,
            )

            self.register_buffer(
                "_dummy_gain",
                torch.ones(hidden, dtype=torch.float32),
                persistent=False,
            )
            get_muse_decode_rmsnorm_op()
            if self._decode_norm_layout >= 2:
                get_muse_decode_res_norm_op()
                get_muse_decode_res_only_op()
            if self._decode_norm_layout >= 4:
                get_muse_decode_tp_ag_res_only_op()
                if self._decode_norm_layout >= 5:
                    get_muse_decode_tp_ag_res_norm_op()
        if self._decode_fused_o_proj_ar > 0:
            op_tp = _layer_tp_size(self.self_attn.o_proj)
            if op_tp in (8, 16) and hidden % (128 * op_tp) == 0:
                from sglang_tpu.moe.pallas.fused_rs_muse.attn_ar_res_norm import (
                    get_muse_decode_attn_tail_ar_res_norm_op,
                    get_muse_decode_bridge_ar_op,
                    get_muse_decode_tp_ar_res_norm_op,
                )

                if self._decode_fused_o_proj_ar == 1:
                    get_muse_decode_tp_ar_res_norm_op(op_tp)
                elif self._decode_fused_o_proj_ar == 2:
                    get_muse_decode_bridge_ar_op(op_tp)
                elif self._decode_fused_o_proj_ar == 3:
                    get_muse_decode_attn_tail_ar_res_norm_op(
                        op_tp,
                        fp8_wo=bool(getattr(self.self_attn, "_fp8_attn_proj", False)),
                    )

    def _active_fused_o_proj_ar_mode(
        self, n_tok: int, forward_batch: ForwardBatch
    ) -> int:
        mode = int(getattr(self, "_decode_fused_o_proj_ar", 0))
        if (
            mode == 0
            or forward_batch.forward_mode == ForwardMode.EXTEND
            or n_tok < 16
            or n_tok > min(_decode_max_tokens(), 384)
            or n_tok % 16 != 0
        ):
            return 0
        op = getattr(self.self_attn, "o_proj", None)
        if op is None or not isinstance(op, RowParallelLinear):
            return 0
        tp = _layer_tp_size(op)
        if (
            tp not in (8, 16)
            or not op.reduce_results
            or op.bias is not None
            or getattr(op, "use_dp_attention_reduce", False)
            or getattr(op, "use_decode_attn_tp", False)
            or op.output_size % (128 * tp) != 0
            or int(os.environ.get("WORLD_SIZE", str(tp))) != tp
        ):
            return 0
        from sglang.srt.runtime_context import get_forward

        if getattr(get_forward(), "sp_active", False):
            return 0
        # On 2-host TP=16 at B=256 (4 MiB), native 3D-torus XLA AR beats bridge AR; keep TP8
        # active through B=256 and TP16 active through B=128 under the auto combo flag.
        if (
            getattr(self, "_decode_attn_qkv_tpar_auto", False)
            and tp >= 16
            and n_tok >= 256
        ):
            return 0
        # Mode 1 (tp_ar_res_norm) and Mode 3 (8-op tail) only beat XLA for B <= 128 (#655).
        if mode in (1, 3) and n_tok > 128:
            return 0
        if mode == 3:
            has_fp8 = has_kn_weight(self.self_attn, "_o_proj_w8k")
            has_bf16 = getattr(self.self_attn, "_o_proj_wk", None) is not None
            if not (has_fp8 or has_bf16) or self.self_attn.head_dim != 128:
                return 0
        return mode

    def _run_fused_o_proj_ar_post_attn(
        self,
        mode: int,
        positions: torch.Tensor,
        attn_input: torch.Tensor,
        stream: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        cos_sin_step: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ``self_attn`` + fused ``tp_ar_res_norm`` (mode 1) or 8-op tail (mode 3)."""
        from sglang_tpu.moe.pallas.fused_rs_muse.attn_ar_res_norm import (
            get_muse_decode_attn_tail_ar_res_norm_op,
            get_muse_decode_tp_ar_res_norm_op,
        )

        tp = _layer_tp_size(self.self_attn.o_proj)
        pre_ff_gain = self.pre_feedforward_layernorm.gain()
        assert pre_ff_gain is not None
        cs_kw = {"cos_sin_step": cos_sin_step} if cos_sin_step is not None else {}
        if mode == 3:
            attn_raw, gate = self.self_attn(
                positions,
                attn_input,
                forward_batch,
                return_attn_and_gate=True,
                **cs_kw,
            )
            wo_w8k = resolve_kn_weight(self.self_attn, "_o_proj_w8k")
            if wo_w8k is not None:
                return get_muse_decode_attn_tail_ar_res_norm_op(tp, fp8_wo=True)(
                    stream,
                    attn_raw,
                    gate,
                    wo_w8k,
                    self.self_attn._o_proj_scale,
                    self.post_attention_residual_gate.alpha,
                    self.post_attention_residual_gate.beta,
                    pre_ff_gain,
                    float(self.self_attn.norm_eps),
                    float(self.post_attention_layernorm.eps),
                    float(self.pre_feedforward_layernorm.eps),
                )
            return get_muse_decode_attn_tail_ar_res_norm_op(tp, fp8_wo=False)(
                stream,
                attn_raw,
                gate,
                self.self_attn._o_proj_wk,
                self.post_attention_residual_gate.alpha,
                self.post_attention_residual_gate.beta,
                pre_ff_gain,
                float(self.self_attn.norm_eps),
                float(self.post_attention_layernorm.eps),
                float(self.pre_feedforward_layernorm.eps),
            )
        o_partial = self.self_attn(
            positions, attn_input, forward_batch, skip_o_proj_all_reduce=True, **cs_kw
        )
        return get_muse_decode_tp_ar_res_norm_op(tp)(
            stream,
            o_partial,
            self.post_attention_residual_gate.alpha,
            self.post_attention_residual_gate.beta,
            pre_ff_gain,
            float(self.post_attention_layernorm.eps),
            float(self.pre_feedforward_layernorm.eps),
        )

    def _active_w7_bridges(
        self,
        n_tok: int,
        forward_batch: ForwardBatch,
        *,
        is_dec_step: bool,
        next_input_layernorm: Optional[MuseSparkRMSNorm],
        next_layer_attn: Optional[MuseSparkAttention],
        sharded_stream: bool = False,
    ) -> Tuple[int, int]:
        """Return ``(b1_kind, b2_kind)`` for Wave-7 decode collective bridges.

        ``b1_kind``: ``0`` = off, ``1`` = Sub-Bridge 1c (FP8 o_proj + XLA AR + 7-op
        ``post_attn_to_moe_bridge``), ``2`` = Full 10-op ``attn_to_moe_bridge``.
        ``b2_kind``: ``0`` = off, ``1`` = L61 ``moe_post_ag_res_only``, ``2`` = Bridge 2a
        ``moe_post_ag_res_norm``, ``3`` = Full 7-op inter-layer ``moe_to_attn_bridge``.
        """
        mode = self.__dict__.get("_decode_col_bridges", 0)
        explicit_br = int(
            _env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS", 0) or 0
        )
        br_cap = (
            _decode_max_tokens()
            if (sharded_stream and explicit_br <= 0)
            else _decode_bridge_max_tokens()
        )
        valid_small_rep = (
            not sharded_stream
            and n_tok in (1, 2, 4)
            and is_dec_step
            and n_tok <= br_cap
        )
        if (
            not isinstance(mode, int)
            or mode <= 0
            or forward_batch.forward_mode == ForwardMode.EXTEND
            or (
                not valid_small_rep
                and (n_tok < 8 or n_tok > br_cap or n_tok % 8 != 0)
            )
        ):
            return 0, 0
        op = getattr(self.self_attn, "o_proj", None)
        if op is None or not isinstance(op, RowParallelLinear):
            return 0, 0
        tp = _layer_tp_size(op)
        if (
            tp not in (8, 16)
            or not op.reduce_results
            or op.bias is not None
            or getattr(op, "use_dp_attention_reduce", False)
            or getattr(op, "use_decode_attn_tp", False)
            or int(self.mlp.tp_size) != tp
            or int(os.environ.get("WORLD_SIZE", str(tp))) != tp
        ):
            return 0, 0
        if (not sharded_stream or tp not in (8, 16)) and n_tok > 384:
            return 0, 0
        if valid_small_rep and (
            mode not in (2, 3, 5)
            or not (
                (
                    tp == 8
                    or bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI.get())
                )
                and bool(self.__dict__.get("_w8_bridge_qkv_epi", False))
            )
            or not self._can_run_b1_moe_superkernel(
                n_tok, tp=tp, is_dec_step=is_dec_step, replicated=True
            )
        ):
            return 0, 0
        from sglang.srt.runtime_context import get_forward

        if getattr(get_forward(), "sp_active", False):
            return 0, 0

        b1_kind = 0
        if (
            mode in (1, 3, 4, 5, 6)
            and has_kn_weight(self.self_attn, "_o_proj_w8k")
            and "_w7_wpre_w8k" in getattr(self.mlp, "_buffers", {})
            and has_kn_weight(self.mlp, "_w7_wrouter_km")
            and not self.mlp.fuses_pre_gather(n_tok, decode=is_dec_step)
        ):
            # Hardware-verified: full 10-op Bridge 1b (Dual-Tree XY Butterfly AR on TP=8,
            # XOR=1 on TP=16) wins across B=8..128 on TP=8 and B=8..64 on TP=16.
            if mode in (5, 6):
                b1_kind = (
                    2
                    if (
                        mode == 5
                        and not sharded_stream
                        and self._can_run_b1_moe_superkernel(
                            n_tok, tp=tp, is_dec_step=is_dec_step, replicated=True
                        )
                    )
                    else 1
                )
            elif sharded_stream or tp == 8 or n_tok <= 64 or br_cap > 128:
                b1_kind = 2

        b2_kind = 0
        if (
            mode in (2, 3, 4, 5, 6)
            and "_w7_wpost_w8k" in getattr(self.mlp, "_buffers", {})
            and not self.mlp.fuses_post_gather(n_tok, decode=is_dec_step)
        ):
            if next_input_layernorm is None:
                b2_kind = 1
            elif (
                mode in (2, 3, 5)
                and next_layer_attn is not None
                and has_kn_weight(next_layer_attn, "_w7_wqkv_w8k")
                and has_kn_weight(next_layer_attn, "_w7_wgate_w8k")
            ):
                b2_kind = 3
            else:
                b2_kind = 2
        if valid_small_rep and (
            b1_kind != 2
            or (
                b2_kind != 3
                and not (
                    b2_kind == 1
                    and bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61.get())
                )
            )
        ):
            return 0, 0
        return b1_kind, b2_kind

    def _can_run_b1_moe_superkernel(
        self,
        n_tok: int,
        *,
        tp: int,
        is_dec_step: bool,
        replicated: bool = False,
    ) -> bool:
        """True when ``self`` and its NVFP4 sparse MoE match Wave-9 superkernels."""
        if not bool(self.__dict__.get("_w9_b1_moe_b2_superkernel", False)) or not is_dec_step:
            return False
        mlp = self.mlp
        max_dec = _decode_max_tokens()
        allow_b384 = max_dec >= 384
        allow_b512 = max_dec >= 512
        batch_check = 8 if (replicated and n_tok in (1, 2, 4)) else n_tok
        valid_b = (
            ((1, 2, 4, 8, 16, 32) if tp == 16 else (1, 2, 4, 8, 16))
            if replicated
            else _chip_sharded_decode_batches(
                tp,
                allow_b384=allow_b384,
                allow_b512=allow_b512,
                has_small_tp8_b32=(tp == 8),
                superkernel=True,
            )
        )
        pre_buf_key = "_w7_wpre_w8k" if replicated else "_w8_wpre_pair_w8k"
        if (
            n_tok not in valid_b
            or mlp.__dict__.get("_fused_decode_mode", "") != "sparse"
            or mlp.__dict__.get("_fused_decode_op") is None
            or batch_check not in mlp.__dict__.get("_fused_decode_batches", ())
            or not has_kn_weight(mlp, pre_buf_key)
            or not has_kn_weight(mlp, "_w7_wrouter_km")
        ):
            return False
        allow_eplb = bool(
            mlp.__dict__.get("_decode_allow_prefill_eplb", False)
            or _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB", False)
        )
        if mlp.__dict__.get("_eplb_num_replicas", 0) and not allow_eplb:
            return False
        ex = mlp.experts
        has_shadow = has_kn_weight(mlp, "_decode_fp4_w1")
        w1_arg = (
            resolve_kn_weight(mlp, "_decode_fp4_w1")
            if has_shadow
            else resolve_kn_weight(ex, "w13_weight")
        )
        s1_arg = (
            resolve_kn_weight(mlp, "_decode_fp4_s1")
            if has_shadow
            else resolve_kn_weight(ex, "w13_weight_scale")
        )
        if w1_arg is None or s1_arg is None:
            return False
        e_local = 256 // tp
        max_groups = (e_local + 16) if allow_eplb else e_local
        return (
            w1_arg.dtype == torch.float4_e2m1fn_x2
            and w1_arg.ndim == 3
            and (e_local <= int(w1_arg.shape[0]) <= max_groups)
            and tuple(w1_arg.shape[1:]) == (4096, 4096)
            and s1_arg.dtype == torch.bfloat16
            and s1_arg.ndim == 3
            and int(s1_arg.shape[1]) > 0
            and 4096 % int(s1_arg.shape[1]) == 0
            and (4096 // int(s1_arg.shape[1])) in (16, 256, 512)
            and mlp._bias_2d().dtype == torch.float32
            and mlp._norm_2d().dtype in (torch.bfloat16, torch.float32)
        )

    @staticmethod
    def _resolve_step_c_rpa_context(
        next_layer_attn: MuseSparkAttention,
        forward_batch: ForwardBatch,
        *,
        n_tok: int,
        tp: int,
        allow_large_b: Optional[bool] = None,
    ) -> Optional[dict]:
        """Resolve RPAd buffers and compatibility plan for Step (c) superkernels."""
        from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
            resolve_step_c_rpa_plan,
        )
        from sglang_tpu.attention_pallas_rpa_base import _fused_kv_operands
        from sglang_tpu.decode_qkv_epilogue_tpu import (
            _resolve_decode_attn_backend,
        )

        backend = _resolve_decode_attn_backend(forward_batch)
        md = getattr(backend, "forward_metadata", None) if backend is not None else None
        sw = getattr(next_layer_attn.attn, "sliding_window_size", None)
        if sw is not None and sw <= 0:
            sw = None
        elif sw is not None:
            sw = int(sw) + 1
        rpa_mode_str = _resolve_step_c_layer_rpa_mode(
            str(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST.get()).strip(),
            is_swa=(sw is not None),
            full_layer_ord=getattr(next_layer_attn, "_w9_full_layer_ord", None),
            num_full_layers=getattr(next_layer_attn, "_w9_num_full_layers", 0),
        )
        lc_swa_step_c = bool(tpu_envs.SGLANG_TPU_MUSE_MK_STEP_C_LC_SWA.get())
        lc_full_step_c = bool(tpu_envs.SGLANG_TPU_MUSE_MK_STEP_C_LC_FULL.get())
        has_shared_lc = md is not None and (
            getattr(md, "full_decode_distribution", None) is not None
            or int(getattr(getattr(md, "distribution", None), "shape", (3,))[0]) > 3
        )
        if not (
            rpa_mode_str
            and backend is not None
            and md is not None
            and getattr(backend, "_decode_prepared_gated_op", None) is not None
            and getattr(md, "decode_query_size", 0) == 1
            and (
                (not has_shared_lc)
                or (lc_swa_step_c and sw is not None)
                or (lc_full_step_c and sw is None)
            )
            and backend.can_forward_decode_prepared(
                next_layer_attn.attn, forward_batch
            )
        ):
            return None

        kv_cache, kv_layer_idx = _fused_kv_operands(
            backend.token_to_kv_pool, next_layer_attn.attn.layer_id
        )
        kv_lens = backend._kv_lens(forward_batch)
        page_indices = backend._layer_page_indices(
            next_layer_attn.attn.layer_id, is_swa_layer=(sw is not None)
        )
        cu_q_lens = md.cu_q_lens
        cu_kv_lens = md.cu_kv_lens
        distribution = backend._layer_distribution(is_swa_layer=(sw is not None))
        sub_pool = getattr(
            backend.token_to_kv_pool,
            "swa_kv_pool" if sw is not None else "full_kv_pool",
            None,
        )
        dense2 = bool(
            getattr(
                sub_pool,
                "kv_pack_dense2",
                getattr(backend, "_kv_pack_dense2", False),
            )
        )
        bd4 = bool(
            getattr(
                sub_pool,
                "kv_pack_bd4",
                getattr(backend, "_kv_pack_bd4", False),
            )
        )
        phys_rows = int(kv_cache.shape[1 if kv_layer_idx is None else 2])
        k_sum_write = _quest_step_c_k_summary(
            backend.token_to_kv_pool,
            next_layer_attn.attn.layer_id,
            is_swa=(sw is not None),
            kv_layer_idx=kv_layer_idx,
        )
        q_top_k = _quest_step_c_top_k()
        if k_sum_write is not None and q_top_k >= 8:
            rpa_mode_str = _with_quest_rpa_mode(
                rpa_mode_str, is_swa=False, quest_top_k=q_top_k
            )
        pages_per_seq = int(page_indices.shape[0]) // max(1, int(kv_lens.shape[0]))
        dist_len = int(distribution.shape[0])
        n_seqs_step_c = int(kv_lens.shape[0])
        shared_grp_step_c = (
            n_seqs_step_c // (dist_len - 3)
            if (dist_len > 3 and (n_seqs_step_c % (dist_len - 3)) == 0)
            else 0
        )
        cfg_rpa, _, _, _, step_c_rpa_ok = resolve_step_c_rpa_plan(
            rpa_mode_str,
            sliding_window=sw,
            pages_per_seq=pages_per_seq,
            phys_page_rows=phys_rows,
            kv_pack_dense2=dense2,
            kv_pack_bd4=bd4,
            b_tokens=n_tok,
            max_num_seqs=n_seqs_step_c,
            shared_group_size=shared_grp_step_c,
            has_shared_prefix=(dist_len > 3),
            allow_large_b=allow_large_b,
        )
        if not (step_c_rpa_ok and (tp != 16 or cfg_rpa.num_slots <= 4)):
            return None
        k_summary_rpa = (
            k_sum_write
            if (
                k_sum_write is not None
                and q_top_k >= 8
                and sw is None
                and pages_per_seq > q_top_k
                and pages_per_seq <= 1024
            )
            else None
        )
        return dict(
            backend=backend,
            md=md,
            rpa_mode_str=rpa_mode_str,
            sw=sw,
            kv_cache=kv_cache,
            kv_layer_idx=kv_layer_idx,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            cu_kv_lens=cu_kv_lens,
            distribution=distribution,
            dense2=dense2,
            bd4=bd4,
            k_summary=k_summary_rpa,
            quest_k_summary_write=k_sum_write,
        )

    @staticmethod
    def _enqueue_or_write_step_c_kv(
        ctx: dict,
        kv_merged_c: torch.Tensor,
        next_layer_attn: MuseSparkAttention,
        pending_step_c_kv_writes: Optional[list],
        *,
        stack_layer_idx: Optional[int] = None,
    ) -> None:
        """Queue deferred Step (c) multi-layer KV write or flush single-layer write."""
        if pending_step_c_kv_writes is not None:
            backend = ctx["backend"]
            md = ctx["md"]
            sw = ctx["sw"]
            kv_layer_idx = ctx["kv_layer_idx"]
            dense2 = ctx["dense2"]
            bd4 = ctx["bd4"]
            swa_groups = getattr(backend, "_swa_layer_groups", None)
            if sw is not None and getattr(md, "swa_page_indices", None) is not None:
                g_id = (
                    int(swa_groups.get(next_layer_attn.attn.layer_id, 0))
                    if swa_groups is not None
                    else 0
                )
                swa_grp = (
                    0
                    if (g_id == 0 or getattr(md, "swa_group_page_indices", None) is None)
                    else g_id
                )
            else:
                swa_grp = -1
            grp_key = (
                kv_layer_idx is not None,
                sw is not None,
                swa_grp,
                bool(dense2),
                bool(bd4),
            )
            q_ksum = ctx.get("quest_k_summary_write")
            tail = (
                (q_ksum, int(stack_layer_idx))
                if stack_layer_idx is not None
                else (() if q_ksum is None else (q_ksum,))
            )
            pending_step_c_kv_writes.append(
                (
                    ctx["kv_cache"],
                    ctx["kv_lens"],
                    ctx["page_indices"],
                    ctx["cu_q_lens"],
                    ctx["cu_kv_lens"],
                    ctx["distribution"],
                    kv_layer_idx,
                    kv_merged_c,
                    dense2,
                    bd4,
                    grp_key,
                    int(next_layer_attn.attn.layer_id),
                    *tail,
                )
            )
            return

        from sglang_tpu.muse_megakernel.decode.b1_moe_ops import (
            get_step_c_kv_write_op,
        )

        kv_row = kv_merged_c[int(stack_layer_idx)] if stack_layer_idx is not None else kv_merged_c
        get_step_c_kv_write_op(
            kv_pack_dense2=ctx["dense2"], kv_pack_bd4=ctx["bd4"]
        )(
            kv_row,
            ctx["kv_cache"],
            ctx["kv_lens"],
            ctx["page_indices"],
            ctx["cu_q_lens"],
            ctx["cu_kv_lens"],
            ctx["distribution"],
            ctx["kv_layer_idx"],
        )

    def _try_b1_moe_replicated_b16_superkernel(
        self,
        *,
        positions: torch.Tensor,
        stream: torch.Tensor,
        attn_input: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        n_tok: int,
        tp: int,
        b2_kind: int,
        is_dec_step: bool,
        pa_alpha_arg: torch.Tensor,
        pa_beta_arg: torch.Tensor,
        pre_ff_gain: torch.Tensor,
        pre_exp_gain: torch.Tensor,
        cos_sin_step: Optional[torch.Tensor],
        cs_kw: dict,
        precomputed_qkv_gate: Optional[Tuple[torch.Tensor, torch.Tensor]],
        precomputed_prepared_qkvg: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        precomputed_gated: Optional[torch.Tensor],
        next_input_layernorm: Optional[MuseSparkRMSNorm],
        next_layer_attn: Optional[MuseSparkAttention],
        final_layernorm: Optional[MuseSparkRMSNorm] = None,
        pending_step_c_kv_writes: Optional[list] = None,
    ):
        """Run replicated ``B=8/16`` Step (b), Step (c), or fused L61 superkernel when enabled."""
        is_final_norm = (
            b2_kind == 1
            and final_layernorm is not None
            and bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61.get())
        )
        if (b2_kind != 3 and not is_final_norm) or not self._can_run_b1_moe_superkernel(
            n_tok, tp=tp, is_dec_step=is_dec_step, replicated=True
        ):
            return None
        mlp = self.mlp
        if "_w7_wpost_w8k" not in mlp._buffers:
            return None
        if not is_final_norm and (
            next_input_layernorm is None
            or next_layer_attn is None
            or not has_kn_weight(next_layer_attn, "_w7_wqkv_w8k")
            or not has_kn_weight(next_layer_attn, "_w7_wgate_w8k")
        ):
            return None
        tp_epi_enabled = (
            tp == 8
            or bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI.get())
        ) and bool(self.__dict__.get("_w8_bridge_qkv_epi", False))
        if not tp_epi_enabled:
            return None
        eff_tok = 8 if n_tok in (1, 2, 4) else n_tok
        if not is_final_norm:
            use_qkv_epi = _can_use_bridge_qkv_epi(
                eff_tok,
                next_layer_attn,
                cos_sin_step,
                forward_batch,
                max_tok=384,
            )
            next_has_rope = next_layer_attn.rotary_emb is not None
            if not use_qkv_epi or (next_has_rope and cos_sin_step is None):
                return None
        from sglang_tpu.muse_megakernel.decode.b1_moe_ops import (
            get_b1_moe_b2_replicated_b16_op,
            get_b1_moe_b2_rpad_replicated_b16_op,
            get_b1_moe_fnorm_replicated_b16_op,
        )

        post_ff_gain = self.post_feedforward_layernorm.gain()
        assert post_ff_gain is not None
        if not is_final_norm:
            next_in_gain = next_input_layernorm.gain()
            assert next_in_gain is not None
        else:
            fin_gain = final_layernorm.gain()
            assert fin_gain is not None
        gated = (
            precomputed_gated
            if precomputed_gated is not None
            else self.self_attn(
                positions,
                attn_input,
                forward_batch,
                precomputed_qkv_gate=precomputed_qkv_gate,
                precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                return_gated_attn=True,
                **cs_kw,
            )
        )
        ex = mlp.experts
        has_shadow = has_kn_weight(mlp, "_decode_fp4_w1")
        w1_arg = resolve_kn_weight(mlp, "_decode_fp4_w1") if has_shadow else resolve_kn_weight(ex, "w13_weight")
        s1_arg = resolve_kn_weight(mlp, "_decode_fp4_s1") if has_shadow else resolve_kn_weight(ex, "w13_weight_scale")
        w2_arg = resolve_kn_weight(mlp, "_decode_fp4_w2") if has_shadow else resolve_kn_weight(ex, "w2_weight")
        s2_arg = resolve_kn_weight(mlp, "_decode_fp4_s2") if has_shadow else resolve_kn_weight(ex, "w2_weight_scale")
        w_router_km = resolve_kn_weight(mlp, "_w7_wrouter_km")
        wo_w8k = resolve_kn_weight(self.self_attn, "_o_proj_w8k")
        bf16_router = w_router_km.dtype == torch.bfloat16
        num_rep = int(mlp.__dict__.get("_fused_decode_num_replicas", 0))
        has_spec = bool(mlp.__dict__.get("_fused_decode_has_spec_slot", False))
        cost_mode = str(mlp.__dict__.get("_fused_decode_replica_cost_mode", "tiles"))
        rep_tail = (
            (
                resolve_kn_weight(mlp, "_fused_decode_rep_w1"),
                resolve_kn_weight(mlp, "_fused_decode_rep_s1"),
                resolve_kn_weight(mlp, "_fused_decode_rep_w2"),
                resolve_kn_weight(mlp, "_fused_decode_rep_s2"),
                resolve_kn_weight(mlp, "_fused_decode_replica_meta"),
            )
            if num_rep > 0
            else ()
        )
        spec_tail = (resolve_kn_weight(mlp, "_fused_decode_spec_slot"),) if has_spec else ()
        fp_buf = mlp._free_params_for_batch(eff_tok)
        fp_tail = (fp_buf,) if fp_buf is not None else ()
        if is_final_norm:
            op_f16 = get_b1_moe_fnorm_replicated_b16_op(
                tp,
                bf16_router=bf16_router,
                num_replicas=num_rep,
                has_spec_slot=has_spec,
                replica_cost_mode=cost_mode,
                has_free_params=(fp_buf is not None),
            )
            hid_f = op_f16(
                mlp._fused_decode_rank,
                stream,
                gated,
                wo_w8k,
                self.self_attn._o_proj_scale,
                pa_alpha_arg,
                pa_beta_arg,
                pre_ff_gain,
                mlp._buffers["_w7_wpre_w8k"],
                mlp._buffers["_w7_spre"],
                w_router_km,
                pre_exp_gain,
                mlp._bias_2d(),
                w1_arg,
                s1_arg,
                w2_arg,
                s2_arg,
                mlp._norm_2d(),
                mlp._buffers["_w7_wpost_w8k"],
                mlp._buffers["_w7_spost"],
                post_ff_gain,
                self.post_feedforward_residual_gate.alpha,
                self.post_feedforward_residual_gate.beta,
                fin_gain,
                *rep_tail,
                *spec_tail,
                *fp_tail,
                float(self.post_attention_layernorm.eps),
                float(self.pre_feedforward_layernorm.eps),
                bool(self.pre_feedforward_layernorm.scale_input),
                float(mlp.router_multiplier),
                float(mlp.pre_expert_norm.eps),
                bool(mlp.pre_expert_norm.scale_input),
                float(self.post_feedforward_layernorm.eps),
                bool(self.post_feedforward_layernorm.scale_input),
                float(final_layernorm.eps),
                bool(final_layernorm.scale_input),
            )
            return (hid_f,)
        cs_tail = (cos_sin_step,) if next_has_rope else ()
        epi_scalars = (
            float(next_layer_attn.norm_eps),
            float(next_layer_attn.query_scale),
            float(getattr(next_layer_attn.attn, "k_scale_float", None) or 1.0),
            float(getattr(next_layer_attn.attn, "v_scale_float", None) or 1.0),
        )

        step_c_flag = getattr(tpu_envs, "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL", None)
        capture_mode = getattr(forward_batch, "capture_hidden_mode", CaptureHiddenMode.NULL)
        if (
            step_c_flag is not None
            and bool(step_c_flag.get())
            and getattr(next_layer_attn, "decode_attn_gate_fuse", False)
            and (capture_mode is None or not capture_mode.is_full())
        ):
            step_c_ctx = self._resolve_step_c_rpa_context(
                next_layer_attn, forward_batch, n_tok=eff_tok, tp=tp
            )
            if step_c_ctx is not None:
                kv_layer_idx = step_c_ctx["kv_layer_idx"]
                sw = step_c_ctx["sw"]
                ksum_c16 = step_c_ctx.get("k_summary")
                op_c16 = get_b1_moe_b2_rpad_replicated_b16_op(
                    tp,
                    bf16_router=bf16_router,
                    num_replicas=num_rep,
                    has_spec_slot=has_spec,
                    replica_cost_mode=cost_mode,
                    has_rope=next_has_rope,
                    has_free_params=(fp_buf is not None),
                    has_layer_idx=(kv_layer_idx is not None),
                    has_k_summary=(ksum_c16 is not None),
                    kv_pack_dense2=step_c_ctx["dense2"],
                    kv_pack_bd4=step_c_ctx["bd4"],
                    rpa_mode_str=step_c_ctx["rpa_mode_str"],
                )
                lidx_tail = (kv_layer_idx,) if kv_layer_idx is not None else ()
                ksum_tail = (ksum_c16,) if ksum_c16 is not None else ()
                next_stream_c, next_gated_c, kv_merged_c = op_c16(
                    mlp._fused_decode_rank,
                    stream,
                    gated,
                    wo_w8k,
                    self.self_attn._o_proj_scale,
                    pa_alpha_arg,
                    pa_beta_arg,
                    pre_ff_gain,
                    mlp._buffers["_w7_wpre_w8k"],
                    mlp._buffers["_w7_spre"],
                    w_router_km,
                    pre_exp_gain,
                    mlp._bias_2d(),
                    w1_arg,
                    s1_arg,
                    w2_arg,
                    s2_arg,
                    mlp._norm_2d(),
                    mlp._buffers["_w7_wpost_w8k"],
                    mlp._buffers["_w7_spost"],
                    post_ff_gain,
                    self.post_feedforward_residual_gate.alpha,
                    self.post_feedforward_residual_gate.beta,
                    next_in_gain,
                    resolve_kn_weight(next_layer_attn, "_w7_wqkv_w8k"),
                    next_layer_attn._buffers["_w7_sqkv"],
                    resolve_kn_weight(next_layer_attn, "_w7_wgate_w8k"),
                    next_layer_attn._buffers["_w7_sgate"],
                    step_c_ctx["kv_cache"],
                    step_c_ctx["kv_lens"],
                    step_c_ctx["page_indices"],
                    step_c_ctx["cu_q_lens"],
                    step_c_ctx["cu_kv_lens"],
                    step_c_ctx["distribution"],
                    *cs_tail,
                    *rep_tail,
                    *spec_tail,
                    *fp_tail,
                    *lidx_tail,
                    *ksum_tail,
                    float(self.post_attention_layernorm.eps),
                    float(self.pre_feedforward_layernorm.eps),
                    bool(self.pre_feedforward_layernorm.scale_input),
                    float(mlp.router_multiplier),
                    float(mlp.pre_expert_norm.eps),
                    bool(mlp.pre_expert_norm.scale_input),
                    float(self.post_feedforward_layernorm.eps),
                    bool(self.post_feedforward_layernorm.scale_input),
                    float(next_input_layernorm.eps),
                    bool(next_input_layernorm.scale_input),
                    *epi_scalars,
                    float(next_layer_attn.attn.scaling),
                    int(sw) if sw is not None else -1,
                    float(getattr(next_layer_attn.attn, "k_scale_float", None) or 1.0),
                    float(getattr(next_layer_attn.attn, "v_scale_float", None) or 1.0),
                    float(next_layer_attn.norm_eps),
                )
                self._enqueue_or_write_step_c_kv(
                    step_c_ctx, kv_merged_c, next_layer_attn, pending_step_c_kv_writes
                )
                return next_stream_c, next_gated_c, None, None, None

        op_b16 = get_b1_moe_b2_replicated_b16_op(
            tp,
            bf16_router=bf16_router,
            num_replicas=num_rep,
            has_spec_slot=has_spec,
            replica_cost_mode=cost_mode,
            has_rope=next_has_rope,
            has_free_params=(fp_buf is not None),
        )
        return op_b16(
            mlp._fused_decode_rank,
            stream,
            gated,
            wo_w8k,
            self.self_attn._o_proj_scale,
            pa_alpha_arg,
            pa_beta_arg,
            pre_ff_gain,
            mlp._buffers["_w7_wpre_w8k"],
            mlp._buffers["_w7_spre"],
            w_router_km,
            pre_exp_gain,
            mlp._bias_2d(),
            w1_arg,
            s1_arg,
            w2_arg,
            s2_arg,
            mlp._norm_2d(),
            mlp._buffers["_w7_wpost_w8k"],
            mlp._buffers["_w7_spost"],
            post_ff_gain,
            self.post_feedforward_residual_gate.alpha,
            self.post_feedforward_residual_gate.beta,
            next_in_gain,
            resolve_kn_weight(next_layer_attn, "_w7_wqkv_w8k"),
            next_layer_attn._buffers["_w7_sqkv"],
            resolve_kn_weight(next_layer_attn, "_w7_wgate_w8k"),
            next_layer_attn._buffers["_w7_sgate"],
            *cs_tail,
            *rep_tail,
            *spec_tail,
            *fp_tail,
            float(self.post_attention_layernorm.eps),
            float(self.pre_feedforward_layernorm.eps),
            bool(self.pre_feedforward_layernorm.scale_input),
            float(mlp.router_multiplier),
            float(mlp.pre_expert_norm.eps),
            bool(mlp.pre_expert_norm.scale_input),
            float(self.post_feedforward_layernorm.eps),
            bool(self.post_feedforward_layernorm.scale_input),
            float(next_input_layernorm.eps),
            bool(next_input_layernorm.scale_input),
            *epi_scalars,
        )

    def _try_b1_moe_superkernel(
        self,
        *,
        positions: torch.Tensor,
        stream: torch.Tensor,
        attn_input: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        n_tok: int,
        tp: int,
        b2_kind: int,
        is_dec_step: bool,
        pa_alpha_arg: torch.Tensor,
        pa_beta_arg: torch.Tensor,
        pre_ff_gain: torch.Tensor,
        pre_exp_gain: torch.Tensor,
        cos_sin_step: Optional[torch.Tensor],
        cs_kw: dict,
        precomputed_qkv_gate: Optional[Tuple[torch.Tensor, torch.Tensor]],
        precomputed_prepared_qkvg: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        precomputed_gated: Optional[torch.Tensor],
        next_input_layernorm: Optional[MuseSparkRMSNorm],
        next_layer_attn: Optional[MuseSparkAttention],
        final_layernorm: Optional[MuseSparkRMSNorm],
        pending_step_c_kv_writes: Optional[list] = None,
    ):
        """Run fused Step (c) [+RPAd], Step (b) [b1+MoE+b2], or Step (a) [b1+MoE] (``L61``)."""
        if (tp == 8 and n_tok == 512) or not self._can_run_b1_moe_superkernel(n_tok, tp=tp, is_dec_step=is_dec_step):
            return None
        from sglang_tpu.muse_megakernel.decode.b1_moe_ops import (
            get_b1_moe_b2_chip_sharded_op,
            get_b1_moe_b2_rpad_chip_sharded_op,
            get_b1_moe_chip_sharded_op,
            get_b1_moe_fnorm_chip_sharded_op,
            get_step_c_kv_write_op,
        )

        mlp = self.mlp
        ex = mlp.experts
        w_router_km = resolve_kn_weight(mlp, "_w7_wrouter_km")
        wo_w8k = resolve_kn_weight(self.self_attn, "_o_proj_w8k")
        w_pre_pair = resolve_kn_weight(mlp, "_w8_wpre_pair_w8k")
        has_shadow = has_kn_weight(mlp, "_decode_fp4_w1")
        w1_arg = resolve_kn_weight(mlp, "_decode_fp4_w1") if has_shadow else resolve_kn_weight(ex, "w13_weight")
        s1_arg = resolve_kn_weight(mlp, "_decode_fp4_s1") if has_shadow else resolve_kn_weight(ex, "w13_weight_scale")
        w2_arg = resolve_kn_weight(mlp, "_decode_fp4_w2") if has_shadow else resolve_kn_weight(ex, "w2_weight")
        s2_arg = resolve_kn_weight(mlp, "_decode_fp4_s2") if has_shadow else resolve_kn_weight(ex, "w2_weight_scale")
        num_rep = int(mlp.__dict__.get("_fused_decode_num_replicas", 0))
        has_spec = bool(mlp.__dict__.get("_fused_decode_has_spec_slot", False))
        cost_mode = str(mlp.__dict__.get("_fused_decode_replica_cost_mode", "tiles"))
        rep_tail = (
            (
                resolve_kn_weight(mlp, "_fused_decode_rep_w1"),
                resolve_kn_weight(mlp, "_fused_decode_rep_s1"),
                resolve_kn_weight(mlp, "_fused_decode_rep_w2"),
                resolve_kn_weight(mlp, "_fused_decode_rep_s2"),
                resolve_kn_weight(mlp, "_fused_decode_replica_meta"),
            )
            if num_rep > 0
            else ()
        )
        spec_tail = (resolve_kn_weight(mlp, "_fused_decode_spec_slot"),) if has_spec else ()
        fp_buf = mlp._free_params_for_batch(n_tok)
        fp_tail = (fp_buf,) if fp_buf is not None else ()
        bf16_router = w_router_km.dtype == torch.bfloat16

        if (
            b2_kind == 3
            and has_kn_weight(mlp, "_w9_wpost_pair_w8k")
            and next_input_layernorm is not None
            and next_layer_attn is not None
            and has_kn_weight(next_layer_attn, "_w7_wqkv_w8k")
            and has_kn_weight(next_layer_attn, "_w7_wgate_w8k")
        ):
            post_ff_gain = self.post_feedforward_layernorm.gain()
            next_in_gain = next_input_layernorm.gain()
            assert post_ff_gain is not None and next_in_gain is not None
            use_qkv_epi = (
                (
                    tp == 8
                    or (
                        tp == 16
                        and bool(_env_get("SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI", False))
                    )
                )
                and bool(self.__dict__.get("_w8_bridge_qkv_epi", False))
                and _can_use_bridge_qkv_epi(
                    n_tok,
                    next_layer_attn,
                    cos_sin_step,
                    forward_batch,
                )
            )
            next_has_rope = next_layer_attn.rotary_emb is not None
            if use_qkv_epi and next_has_rope and cos_sin_step is None:
                return None
            gated = (
                precomputed_gated
                if precomputed_gated is not None
                else self.self_attn(
                    positions,
                    attn_input,
                    forward_batch,
                    precomputed_qkv_gate=precomputed_qkv_gate,
                    precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                    return_gated_attn=True,
                    **cs_kw,
                )
            )
            cs_tail = (cos_sin_step,) if (use_qkv_epi and next_has_rope) else ()
            epi_scalars = (
                (
                    float(next_layer_attn.norm_eps),
                    float(next_layer_attn.query_scale),
                    float(getattr(next_layer_attn.attn, "k_scale_float", None) or 1.0),
                    float(getattr(next_layer_attn.attn, "v_scale_float", None) or 1.0),
                )
                if use_qkv_epi
                else ()
            )
            step_c_flag = getattr(tpu_envs, "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL", None)
            capture_mode = getattr(forward_batch, "capture_hidden_mode", CaptureHiddenMode.NULL)
            step_c_valid_b = _chip_sharded_decode_batches(
                tp,
                allow_b384=(_decode_max_tokens() >= 384),
                allow_b512=(_decode_max_tokens() >= 512),
                has_small_tp8_b32=(tp == 8),
                superkernel=True,
            )
            if (
                step_c_flag is not None
                and bool(step_c_flag.get())
                and use_qkv_epi
                and n_tok in step_c_valid_b
                and getattr(next_layer_attn, "decode_attn_gate_fuse", False)
                and (capture_mode is None or not capture_mode.is_full())
            ):
                from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
                    resolve_step_c_rpa_plan,
                )
                from sglang_tpu.attention_pallas_rpa_base import _fused_kv_operands
                from sglang_tpu.decode_qkv_epilogue_tpu import (
                    _resolve_decode_attn_backend,
                )

                backend = _resolve_decode_attn_backend(forward_batch)
                md = getattr(backend, "forward_metadata", None) if backend is not None else None
                sw = getattr(next_layer_attn.attn, "sliding_window_size", None)
                if sw is not None and sw <= 0:
                    sw = None
                elif sw is not None:
                    sw = int(sw) + 1
                rpa_mode_str = _resolve_step_c_layer_rpa_mode(
                    str(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST.get()).strip(),
                    is_swa=(sw is not None),
                    full_layer_ord=getattr(next_layer_attn, "_w9_full_layer_ord", None),
                    num_full_layers=getattr(next_layer_attn, "_w9_num_full_layers", 0),
                )
                lc_swa_step_c = bool(tpu_envs.SGLANG_TPU_MUSE_MK_STEP_C_LC_SWA.get())
                lc_full_step_c = bool(tpu_envs.SGLANG_TPU_MUSE_MK_STEP_C_LC_FULL.get())
                has_shared_lc = (
                    md is not None
                    and (
                        getattr(md, "full_decode_distribution", None) is not None
                        or int(
                            getattr(
                                getattr(md, "distribution", None), "shape", (3,)
                            )[0]
                        )
                        > 3
                    )
                )
                if (
                    rpa_mode_str
                    and backend is not None
                    and md is not None
                    and getattr(backend, "_decode_prepared_gated_op", None) is not None
                    and getattr(md, "decode_query_size", 0) == 1
                    and (
                        (not has_shared_lc)
                        or (lc_swa_step_c and sw is not None)
                        or (lc_full_step_c and sw is None)
                    )
                    and backend.can_forward_decode_prepared(
                        next_layer_attn.attn, forward_batch
                    )
                ):
                    kv_cache, kv_layer_idx = _fused_kv_operands(
                        backend.token_to_kv_pool, next_layer_attn.attn.layer_id
                    )
                    kv_lens = backend._kv_lens(forward_batch)
                    page_indices = backend._layer_page_indices(
                        next_layer_attn.attn.layer_id, is_swa_layer=(sw is not None)
                    )
                    cu_q_lens = md.cu_q_lens
                    cu_kv_lens = md.cu_kv_lens
                    distribution = backend._layer_distribution(
                        is_swa_layer=(sw is not None)
                    )
                    sub_pool = getattr(
                        backend.token_to_kv_pool,
                        "swa_kv_pool" if sw is not None else "full_kv_pool",
                        None,
                    )
                    dense2 = bool(
                        getattr(
                            sub_pool,
                            "kv_pack_dense2",
                            getattr(backend, "_kv_pack_dense2", False),
                        )
                    )
                    bd4 = bool(
                        getattr(
                            sub_pool,
                            "kv_pack_bd4",
                            getattr(backend, "_kv_pack_bd4", False),
                        )
                    )
                    phys_rows = int(kv_cache.shape[1 if kv_layer_idx is None else 2])
                    k_sum_write_c = _quest_step_c_k_summary(
                        backend.token_to_kv_pool,
                        next_layer_attn.attn.layer_id,
                        is_swa=(sw is not None),
                        kv_layer_idx=kv_layer_idx,
                    )
                    q_top_k_c = _quest_step_c_top_k()
                    if k_sum_write_c is not None and q_top_k_c >= 8:
                        rpa_mode_str = _with_quest_rpa_mode(
                            rpa_mode_str, is_swa=False, quest_top_k=q_top_k_c
                        )
                    pages_per_seq = int(page_indices.shape[0]) // max(
                        1, int(kv_lens.shape[0])
                    )
                    dist_len = int(distribution.shape[0])
                    n_seqs_step_c = int(kv_lens.shape[0])
                    shared_grp_step_c = (
                        n_seqs_step_c // (dist_len - 3)
                        if (dist_len > 3 and (n_seqs_step_c % (dist_len - 3)) == 0)
                        else 0
                    )
                    b128_d2_w4a8 = (
                        n_tok == 128
                        and dense2
                        and (not bd4)
                        and int(getattr(mlp, "_fused_decode_block", 512)) >= 256
                        and bool(tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8.get())
                        and int(tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH.get())
                        <= 128
                    )
                    cfg_rpa, _, _, _, step_c_rpa_ok = resolve_step_c_rpa_plan(
                        rpa_mode_str,
                        sliding_window=sw,
                        pages_per_seq=pages_per_seq,
                        phys_page_rows=phys_rows,
                        kv_pack_dense2=dense2,
                        kv_pack_bd4=bd4,
                        b_tokens=n_tok,
                        max_num_seqs=n_seqs_step_c,
                        shared_group_size=shared_grp_step_c,
                        has_shared_prefix=(dist_len > 3),
                        allow_large_b=(False if b128_d2_w4a8 else None),
                    )
                    if step_c_rpa_ok and (tp != 16 or cfg_rpa.num_slots <= 4):
                        ksum_c = (
                            k_sum_write_c
                            if (
                                k_sum_write_c is not None
                                and q_top_k_c >= 8
                                and sw is None
                                and pages_per_seq > q_top_k_c
                                and pages_per_seq <= 1024
                            )
                            else None
                        )
                        op_c = get_b1_moe_b2_rpad_chip_sharded_op(
                            tp,
                            bf16_router=bf16_router,
                            num_replicas=num_rep,
                            has_spec_slot=has_spec,
                            replica_cost_mode=cost_mode,
                            has_rope=next_has_rope,
                            has_free_params=(fp_buf is not None),
                            has_layer_idx=(kv_layer_idx is not None),
                            has_k_summary=(ksum_c is not None),
                            kv_pack_dense2=dense2,
                            kv_pack_bd4=bd4,
                            rpa_mode_str=rpa_mode_str,
                        )
                        lidx_tail = (kv_layer_idx,) if kv_layer_idx is not None else ()
                        ksum_tail = (ksum_c,) if ksum_c is not None else ()
                        next_stream_c, next_gated_c, kv_merged_c = op_c(
                            mlp._fused_decode_rank,
                            stream,
                            gated,
                            wo_w8k,
                            self.self_attn._o_proj_scale,
                            pa_alpha_arg,
                            pa_beta_arg,
                            pre_ff_gain,
                            w_pre_pair,
                            mlp._buffers["_w8_spre_pair"],
                            w_router_km,
                            pre_exp_gain,
                            mlp._bias_2d(),
                            w1_arg,
                            s1_arg,
                            w2_arg,
                            s2_arg,
                            mlp._norm_2d(),
                            resolve_kn_weight(mlp, "_w9_wpost_pair_w8k"),
                            mlp._buffers["_w9_spost_pair"],
                            post_ff_gain,
                            self.post_feedforward_residual_gate.alpha,
                            self.post_feedforward_residual_gate.beta,
                            next_in_gain,
                            resolve_kn_weight(next_layer_attn, "_w7_wqkv_w8k"),
                            next_layer_attn._buffers["_w7_sqkv"],
                            resolve_kn_weight(next_layer_attn, "_w7_wgate_w8k"),
                            next_layer_attn._buffers["_w7_sgate"],
                            kv_cache,
                            kv_lens,
                            page_indices,
                            cu_q_lens,
                            cu_kv_lens,
                            distribution,
                            *cs_tail,
                            *rep_tail,
                            *spec_tail,
                            *fp_tail,
                            *lidx_tail,
                            *ksum_tail,
                            float(self.post_attention_layernorm.eps),
                            float(self.pre_feedforward_layernorm.eps),
                            bool(self.pre_feedforward_layernorm.scale_input),
                            float(mlp.router_multiplier),
                            float(mlp.pre_expert_norm.eps),
                            bool(mlp.pre_expert_norm.scale_input),
                            float(self.post_feedforward_layernorm.eps),
                            bool(self.post_feedforward_layernorm.scale_input),
                            float(next_input_layernorm.eps),
                            bool(next_input_layernorm.scale_input),
                            *epi_scalars,
                            float(next_layer_attn.attn.scaling),
                            int(sw) if sw is not None else -1,
                            float(getattr(next_layer_attn.attn, "k_scale_float", None) or 1.0),
                            float(getattr(next_layer_attn.attn, "v_scale_float", None) or 1.0),
                            float(next_layer_attn.norm_eps),
                        )
                        if pending_step_c_kv_writes is not None:
                            swa_groups = getattr(backend, "_swa_layer_groups", None)
                            if (
                                sw is not None
                                and getattr(md, "swa_page_indices", None) is not None
                            ):
                                g_id = (
                                    int(
                                        swa_groups.get(
                                            next_layer_attn.attn.layer_id, 0
                                        )
                                    )
                                    if swa_groups is not None
                                    else 0
                                )
                                swa_grp = (
                                    0
                                    if (
                                        g_id == 0
                                        or getattr(md, "swa_group_page_indices", None)
                                        is None
                                    )
                                    else g_id
                                )
                            else:
                                swa_grp = -1
                            grp_key = (
                                kv_layer_idx is not None,
                                sw is not None,
                                swa_grp,
                                bool(dense2),
                                bool(bd4),
                            )
                            pending_step_c_kv_writes.append(
                                (
                                    kv_cache,
                                    kv_lens,
                                    page_indices,
                                    cu_q_lens,
                                    cu_kv_lens,
                                    distribution,
                                    kv_layer_idx,
                                    kv_merged_c,
                                    dense2,
                                    bd4,
                                    grp_key,
                                    int(next_layer_attn.attn.layer_id),
                                    *(() if k_sum_write_c is None else (k_sum_write_c,)),
                                )
                            )
                        else:
                            get_step_c_kv_write_op(kv_pack_dense2=dense2, kv_pack_bd4=bd4)(
                                kv_merged_c,
                                kv_cache,
                                kv_lens,
                                page_indices,
                                cu_q_lens,
                                cu_kv_lens,
                                distribution,
                                kv_layer_idx,
                            )
                        return next_stream_c, next_gated_c, None, None, None

            op_b2 = get_b1_moe_b2_chip_sharded_op(
                tp,
                bf16_router=bf16_router,
                num_replicas=num_rep,
                has_spec_slot=has_spec,
                replica_cost_mode=cost_mode,
                fuse_qkv_epi=use_qkv_epi,
                has_rope=next_has_rope,
                has_free_params=(fp_buf is not None),
            )
            return op_b2(
                mlp._fused_decode_rank,
                stream,
                gated,
                wo_w8k,
                self.self_attn._o_proj_scale,
                pa_alpha_arg,
                pa_beta_arg,
                pre_ff_gain,
                w_pre_pair,
                mlp._buffers["_w8_spre_pair"],
                w_router_km,
                pre_exp_gain,
                mlp._bias_2d(),
                w1_arg,
                s1_arg,
                w2_arg,
                s2_arg,
                mlp._norm_2d(),
                resolve_kn_weight(mlp, "_w9_wpost_pair_w8k"),
                mlp._buffers["_w9_spost_pair"],
                post_ff_gain,
                self.post_feedforward_residual_gate.alpha,
                self.post_feedforward_residual_gate.beta,
                next_in_gain,
                resolve_kn_weight(next_layer_attn, "_w7_wqkv_w8k"),
                next_layer_attn._buffers["_w7_sqkv"],
                resolve_kn_weight(next_layer_attn, "_w7_wgate_w8k"),
                next_layer_attn._buffers["_w7_sgate"],
                *cs_tail,
                *rep_tail,
                *spec_tail,
                *fp_tail,
                float(self.post_attention_layernorm.eps),
                float(self.pre_feedforward_layernorm.eps),
                bool(self.pre_feedforward_layernorm.scale_input),
                float(mlp.router_multiplier),
                float(mlp.pre_expert_norm.eps),
                bool(mlp.pre_expert_norm.scale_input),
                float(self.post_feedforward_layernorm.eps),
                bool(self.post_feedforward_layernorm.scale_input),
                float(next_input_layernorm.eps),
                bool(next_input_layernorm.scale_input),
                *epi_scalars,
            )

        ret_sh_step_a = (n_tok // tp) >= 8 and (n_tok // tp) % 8 == 0
        if (
            b2_kind == 1
            and final_layernorm is not None
            and bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61.get())
            and has_kn_weight(mlp, "_w9_wpost_pair_w8k")
            and (ret_sh_step_a or (tp == 16 and n_tok == 64) or (tp == 8 and n_tok == 32))
        ):
            fin_gain = final_layernorm.gain()
            post_ff_gain = self.post_feedforward_layernorm.gain()
            assert fin_gain is not None and post_ff_gain is not None
            gated = (
                precomputed_gated
                if precomputed_gated is not None
                else self.self_attn(
                    positions,
                    attn_input,
                    forward_batch,
                    precomputed_qkv_gate=precomputed_qkv_gate,
                    precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                    return_gated_attn=True,
                    **cs_kw,
                )
            )
            hid_f = get_b1_moe_fnorm_chip_sharded_op(
                tp,
                bf16_router=bf16_router,
                num_replicas=num_rep,
                has_spec_slot=has_spec,
                replica_cost_mode=cost_mode,
                has_free_params=(fp_buf is not None),
            )(
                mlp._fused_decode_rank,
                stream,
                gated,
                wo_w8k,
                self.self_attn._o_proj_scale,
                pa_alpha_arg,
                pa_beta_arg,
                pre_ff_gain,
                w_pre_pair,
                mlp._buffers["_w8_spre_pair"],
                w_router_km,
                pre_exp_gain,
                mlp._bias_2d(),
                w1_arg,
                s1_arg,
                w2_arg,
                s2_arg,
                mlp._norm_2d(),
                resolve_kn_weight(mlp, "_w9_wpost_pair_w8k"),
                mlp._buffers["_w9_spost_pair"],
                post_ff_gain,
                self.post_feedforward_residual_gate.alpha,
                self.post_feedforward_residual_gate.beta,
                fin_gain,
                *rep_tail,
                *spec_tail,
                *fp_tail,
                float(self.post_attention_layernorm.eps),
                float(self.pre_feedforward_layernorm.eps),
                bool(self.pre_feedforward_layernorm.scale_input),
                float(mlp.router_multiplier),
                float(mlp.pre_expert_norm.eps),
                bool(mlp.pre_expert_norm.scale_input),
                float(self.post_feedforward_layernorm.eps),
                bool(self.post_feedforward_layernorm.scale_input),
                float(final_layernorm.eps),
                bool(final_layernorm.scale_input),
            )
            return (hid_f,)
        if (
            b2_kind in (1, 2)
            and "_w7_wpost_w8k" in mlp._buffers
            and (tp != 8 or n_tok <= 128)
            and (ret_sh_step_a or (tp == 16 and n_tok == 64))
        ):
            from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                get_moe_post_chip_sharded_final_norm_op,
            )

            gated = (
                precomputed_gated
                if precomputed_gated is not None
                else self.self_attn(
                    positions,
                    attn_input,
                    forward_batch,
                    precomputed_qkv_gate=precomputed_qkv_gate,
                    precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                    return_gated_attn=True,
                    **cs_kw,
                )
            )
            stream_mid, moe_out_a = get_b1_moe_chip_sharded_op(
                tp,
                bf16_router=bf16_router,
                num_replicas=num_rep,
                has_spec_slot=has_spec,
                replica_cost_mode=cost_mode,
                return_sharded=ret_sh_step_a,
                has_free_params=(fp_buf is not None),
            )(
                mlp._fused_decode_rank,
                stream,
                gated,
                wo_w8k,
                self.self_attn._o_proj_scale,
                pa_alpha_arg,
                pa_beta_arg,
                pre_ff_gain,
                _pair_weight_slice(
                    resolve_kn_weight(mlp, "_w8_wpre_pair_w8k")
                    if "_w76_kn_slices" in mlp.__dict__
                    else mlp._buffers["_w8_wpre_pair_w8k"],
                    expected_pair_cols=int(mlp._buffers["_w8_spre_pair"].shape[0]),
                ),
                mlp._buffers["_w8_spre_pair"],
                w_router_km,
                pre_exp_gain,
                mlp._bias_2d(),
                w1_arg,
                s1_arg,
                w2_arg,
                s2_arg,
                mlp._norm_2d(),
                *rep_tail,
                *spec_tail,
                *fp_tail,
                float(self.post_attention_layernorm.eps),
                float(self.pre_feedforward_layernorm.eps),
                bool(self.pre_feedforward_layernorm.scale_input),
                float(mlp.router_multiplier),
                float(mlp.pre_expert_norm.eps),
                bool(mlp.pre_expert_norm.scale_input),
            )
            w_post_raw = (
                resolve_kn_weight(mlp, "_w9_wpost_pair_w8k")
                if has_kn_weight(mlp, "_w9_wpost_pair_w8k")
                else mlp._buffers["_w7_wpost_w8k"]
            )
            w_post_p = _pair_weight_slice(
                w_post_raw,
                expected_pair_cols=int(self.mlp._buffers["_w9_spost_pair"].shape[0])
                if "_w9_spost_pair" in self.mlp._buffers
                else int(mlp._buffers["_w7_spost"].shape[0]),
            )
            s_post_p = mlp._buffers.get("_w9_spost_pair", mlp._buffers["_w7_spost"])
            post_ff_gain = self.post_feedforward_layernorm.gain()
            pf_alpha_arg = self.post_feedforward_residual_gate.alpha
            pf_beta_arg = self.post_feedforward_residual_gate.beta
            assert post_ff_gain is not None
            if b2_kind == 1 and final_layernorm is not None:
                fin_gain = final_layernorm.gain()
                assert fin_gain is not None
                hid_f = get_moe_post_chip_sharded_final_norm_op(
                    tp, sharded_moe_in=ret_sh_step_a, return_stream_too=False
                )(
                    stream_mid,
                    moe_out_a,
                    w_post_p,
                    s_post_p,
                    post_ff_gain,
                    pf_alpha_arg,
                    pf_beta_arg,
                    fin_gain,
                    float(self.post_feedforward_layernorm.eps),
                    bool(self.post_feedforward_layernorm.scale_input),
                    float(final_layernorm.eps),
                    bool(final_layernorm.scale_input),
                )
                return (hid_f,)
            if b2_kind == 2 and next_input_layernorm is not None:
                next_in_gain = next_input_layernorm.gain()
                assert next_in_gain is not None
                return get_moe_post_chip_sharded_final_norm_op(
                    tp, sharded_moe_in=ret_sh_step_a, return_stream_too=True
                )(
                    stream_mid,
                    moe_out_a,
                    w_post_p,
                    s_post_p,
                    post_ff_gain,
                    pf_alpha_arg,
                    pf_beta_arg,
                    next_in_gain,
                    float(self.post_feedforward_layernorm.eps),
                    bool(self.post_feedforward_layernorm.scale_input),
                    float(next_input_layernorm.eps),
                    bool(next_input_layernorm.scale_input),
                )
        return None

    def _forward_attn_with_precomputed(
        self,
        positions: torch.Tensor,
        attn_input: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        *,
        skip_o_proj_all_reduce: bool,
        precomputed_gated: Optional[torch.Tensor],
        precomputed_qkv_gate: Optional[Tuple[torch.Tensor, torch.Tensor]],
        precomputed_prepared_qkvg: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ],
        cs_kw: dict,
    ) -> torch.Tensor:
        if precomputed_gated is not None:
            return self.self_attn._forward_o_proj(
                precomputed_gated,
                forward_batch,
                skip_o_proj_all_reduce=skip_o_proj_all_reduce,
            )
        attn_kw = dict(cs_kw)
        if skip_o_proj_all_reduce:
            attn_kw["skip_o_proj_all_reduce"] = True
        if precomputed_qkv_gate is not None:
            attn_kw["precomputed_qkv_gate"] = precomputed_qkv_gate
        if precomputed_prepared_qkvg is not None:
            attn_kw["precomputed_prepared_qkvg"] = precomputed_prepared_qkvg
        return self.self_attn(positions, attn_input, forward_batch, **attn_kw)

    def forward(
        self,
        positions: torch.Tensor,
        stream: torch.Tensor,
        forward_batch: ForwardBatch,
        precomputed_attn_input: Optional[torch.Tensor] = None,
        next_input_layernorm: Optional[MuseSparkRMSNorm] = None,
        cos_sin_step: Optional[torch.Tensor] = None,
        precomputed_qkv_gate: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        precomputed_prepared_qkvg: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None,
        precomputed_gated: Optional[torch.Tensor] = None,
        next_layer_attn: Optional[MuseSparkAttention] = None,
        final_layernorm: Optional[MuseSparkRMSNorm] = None,
        tok_sharded_stream: bool = False,
        chip_sharded_stream: bool = False,
        pending_step_c_kv_writes: Optional[list] = None,
    ) -> (
        torch.Tensor
        | Tuple[torch.Tensor]
        | Tuple[torch.Tensor, torch.Tensor]
        | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        | Tuple[torch.Tensor, torch.Tensor, None, None, None]
    ):
        n_tok = (
            positions.shape[0]
            if (tok_sharded_stream or chip_sharded_stream)
            else stream.shape[0]
        )
        cs_kw = {"cos_sin_step": cos_sin_step} if cos_sin_step is not None else {}
        is_dec_step = forward_batch.forward_mode.is_decode() or (
            getattr(self, "_decode_fuse_target_verify", False)
            and forward_batch.forward_mode.is_target_verify()
        )
        b1_kind, b2_kind = self._active_w7_bridges(
            n_tok,
            forward_batch,
            is_dec_step=is_dec_step,
            next_input_layernorm=next_input_layernorm,
            next_layer_attn=next_layer_attn,
            sharded_stream=bool(tok_sharded_stream or chip_sharded_stream),
        )
        if (
            (b1_kind > 0 or b2_kind > 0)
            and not (tok_sharded_stream or chip_sharded_stream)
            and n_tok < 8
        ):
            if b1_kind == 2 and (
                b2_kind == 3
                or (
                    b2_kind == 1
                    and final_layernorm is not None
                    and bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61.get())
                )
            ):
                pre_ff_gain_s = self.pre_feedforward_layernorm.gain()
                pre_exp_gain_s = self.mlp.pre_expert_norm.gain()
                assert pre_ff_gain_s is not None and pre_exp_gain_s is not None
                attn_in_small = (
                    precomputed_attn_input
                    if precomputed_attn_input is not None
                    else (
                        None
                        if (
                            precomputed_gated is not None
                            or precomputed_qkv_gate is not None
                            or precomputed_prepared_qkvg is not None
                        )
                        else self.input_layernorm(stream).to(torch.bfloat16)
                    )
                )
                if precomputed_attn_input is None and attn_in_small is not None:
                    precomputed_attn_input = attn_in_small
                sk16_out = self._try_b1_moe_replicated_b16_superkernel(
                    positions=positions,
                    stream=stream,
                    attn_input=attn_in_small,
                    forward_batch=forward_batch,
                    n_tok=n_tok,
                    tp=_layer_tp_size(self.self_attn.o_proj),
                    b2_kind=b2_kind,
                    is_dec_step=is_dec_step,
                    pa_alpha_arg=self.post_attention_residual_gate.alpha,
                    pa_beta_arg=self.post_attention_residual_gate.beta,
                    pre_ff_gain=pre_ff_gain_s,
                    pre_exp_gain=pre_exp_gain_s,
                    cos_sin_step=cos_sin_step,
                    cs_kw=cs_kw,
                    precomputed_qkv_gate=precomputed_qkv_gate,
                    precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                    precomputed_gated=precomputed_gated,
                    next_input_layernorm=next_input_layernorm,
                    next_layer_attn=next_layer_attn,
                    final_layernorm=final_layernorm,
                    pending_step_c_kv_writes=pending_step_c_kv_writes,
                )
                if sk16_out is not None:
                    return sk16_out
            b1_kind, b2_kind = 0, 0
        if b1_kind > 0 or b2_kind > 0:
            from sglang_tpu.kernels.decode_collective_bridges import (
                get_attn_to_moe_bridge_op,
                get_moe_post_ag_res_norm_op,
                get_moe_post_ag_res_only_op,
                get_moe_to_attn_bridge_op,
                get_post_attn_to_moe_bridge_op,
            )

            tp = _layer_tp_size(self.self_attn.o_proj)
            if chip_sharded_stream:
                assert stream.shape[0] * (tp // 2) == n_tok, (
                    f"chip_sharded_stream shape mismatch: stream={tuple(stream.shape)}, "
                    f"n_tok={n_tok}, tp={tp}"
                )
            attn_input: Optional[torch.Tensor] = None
            if (
                precomputed_gated is None
                and precomputed_qkv_gate is None
                and precomputed_prepared_qkvg is None
            ):
                if precomputed_attn_input is not None:
                    attn_input = precomputed_attn_input
                elif self._decode_norm_layout > 0 and n_tok >= 8:
                    from sglang_tpu.moe.pallas.fused_rs_muse.decode_norm_router import (
                        get_muse_decode_rmsnorm_op,
                    )

                    in_gain = self.input_layernorm.gain()
                    assert in_gain is not None
                    attn_input = get_muse_decode_rmsnorm_op()(
                        stream,
                        in_gain,
                        float(self.input_layernorm.eps),
                        True,
                        bool(self.input_layernorm.scale_input),
                        True,
                    )
                else:
                    attn_input = self.input_layernorm(stream).to(torch.bfloat16)

            if b1_kind > 0:
                pa_alpha_arg = self.post_attention_residual_gate.alpha
                pa_beta_arg = self.post_attention_residual_gate.beta
                pre_ff_gain = self.pre_feedforward_layernorm.gain()
                pre_exp_gain = self.mlp.pre_expert_norm.gain()
                assert pre_ff_gain is not None and pre_exp_gain is not None
                prerouted_topk = False
                if b1_kind == 2:
                    if chip_sharded_stream:
                        sk_out = self._try_b1_moe_superkernel(
                            positions=positions,
                            stream=stream,
                            attn_input=attn_input,
                            forward_batch=forward_batch,
                            n_tok=n_tok,
                            tp=tp,
                            b2_kind=b2_kind,
                            is_dec_step=is_dec_step,
                            pa_alpha_arg=pa_alpha_arg,
                            pa_beta_arg=pa_beta_arg,
                            pre_ff_gain=pre_ff_gain,
                            pre_exp_gain=pre_exp_gain,
                            cos_sin_step=cos_sin_step,
                            cs_kw=cs_kw,
                            precomputed_qkv_gate=precomputed_qkv_gate,
                            precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                            precomputed_gated=precomputed_gated,
                            next_input_layernorm=next_input_layernorm,
                            next_layer_attn=next_layer_attn,
                            final_layernorm=final_layernorm,
                            pending_step_c_kv_writes=pending_step_c_kv_writes,
                        )
                        if sk_out is not None:
                            return sk_out
                    elif (
                        not tok_sharded_stream
                        and (n_tok in (1, 2, 4, 8, 16) or (tp == 16 and n_tok == 32))
                        and (b2_kind == 3 or (b2_kind == 1 and final_layernorm is not None))
                    ):
                        sk16_out = self._try_b1_moe_replicated_b16_superkernel(
                            positions=positions,
                            stream=stream,
                            attn_input=attn_input,
                            forward_batch=forward_batch,
                            n_tok=n_tok,
                            tp=tp,
                            b2_kind=b2_kind,
                            is_dec_step=is_dec_step,
                            pa_alpha_arg=pa_alpha_arg,
                            pa_beta_arg=pa_beta_arg,
                            pre_ff_gain=pre_ff_gain,
                            pre_exp_gain=pre_exp_gain,
                            cos_sin_step=cos_sin_step,
                            cs_kw=cs_kw,
                            precomputed_qkv_gate=precomputed_qkv_gate,
                            precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                            precomputed_gated=precomputed_gated,
                            next_input_layernorm=next_input_layernorm,
                            next_layer_attn=next_layer_attn,
                            final_layernorm=final_layernorm,
                            pending_step_c_kv_writes=pending_step_c_kv_writes,
                        )
                        if sk16_out is not None:
                            return sk16_out
                    gated = (
                        precomputed_gated
                        if precomputed_gated is not None
                        else self.self_attn(
                            positions,
                            attn_input,
                            forward_batch,
                            precomputed_qkv_gate=precomputed_qkv_gate,
                            precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                            return_gated_attn=True,
                            **cs_kw,
                        )
                    )
                    w_router_km = resolve_kn_weight(self.mlp, "_w7_wrouter_km")
                    wo_w8k = resolve_kn_weight(self.self_attn, "_o_proj_w8k")
                    if chip_sharded_stream and has_kn_weight(self.mlp, "_w8_wpre_pair_w8k"):
                        from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                            get_attn_to_moe_chip_sharded_bridge_op,
                        )

                        stream, scaled_logits, expert_in = (
                            get_attn_to_moe_chip_sharded_bridge_op(
                                tp, bf16_router=(w_router_km.dtype == torch.bfloat16)
                            )(
                                stream,
                                gated,
                                wo_w8k,
                                self.self_attn._o_proj_scale,
                                pa_alpha_arg,
                                pa_beta_arg,
                                pre_ff_gain,
                                _pair_weight_slice(
                                    resolve_kn_weight(self.mlp, "_w8_wpre_pair_w8k"),
                                    expected_pair_cols=int(self.mlp._buffers["_w8_spre_pair"].shape[0]),
                                ),
                                self.mlp._buffers["_w8_spre_pair"],
                                w_router_km,
                                pre_exp_gain,
                                float(self.post_attention_layernorm.eps),
                                float(self.pre_feedforward_layernorm.eps),
                                bool(self.pre_feedforward_layernorm.scale_input),
                                float(self.mlp.router_multiplier),
                                float(self.mlp.pre_expert_norm.eps),
                                bool(self.mlp.pre_expert_norm.scale_input),
                            )
                        )
                    elif tok_sharded_stream and has_kn_weight(self.mlp, "_w8_wpre_pair_w8k"):
                        from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                            get_attn_to_moe_tok_sharded_bridge_op,
                        )

                        stream, scaled_logits, expert_in = (
                            get_attn_to_moe_tok_sharded_bridge_op(
                                tp, bf16_router=(w_router_km.dtype == torch.bfloat16)
                            )(
                                stream,
                                gated,
                                wo_w8k,
                                self.self_attn._o_proj_scale,
                                pa_alpha_arg,
                                pa_beta_arg,
                                pre_ff_gain,
                                _pair_weight_slice(
                                    resolve_kn_weight(self.mlp, "_w8_wpre_pair_w8k"),
                                    expected_pair_cols=int(self.mlp._buffers["_w8_spre_pair"].shape[0]),
                                ),
                                self.mlp._buffers["_w8_spre_pair"],
                                w_router_km,
                                pre_exp_gain,
                                float(self.post_attention_layernorm.eps),
                                float(self.pre_feedforward_layernorm.eps),
                                bool(self.pre_feedforward_layernorm.scale_input),
                                float(self.mlp.router_multiplier),
                                float(self.mlp.pre_expert_norm.eps),
                                bool(self.mlp.pre_expert_norm.scale_input),
                            )
                        )
                    elif (
                        bool(
                            _env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE1_FUSE_TOPK", False)
                        )
                        and self.mlp.top_k == 8
                        and w_router_km.shape[1] == 256
                    ):
                        from sglang_tpu.kernels.decode_collective_bridges_carb import (
                            get_attn_to_moe_bridge_router_topk_op,
                        )

                        stream, scaled_logits, expert_in = (
                            get_attn_to_moe_bridge_router_topk_op(
                                tp, bf16_router=(w_router_km.dtype == torch.bfloat16)
                            )(
                                stream,
                                gated,
                                wo_w8k,
                                self.self_attn._o_proj_scale,
                                pa_alpha_arg,
                                pa_beta_arg,
                                pre_ff_gain,
                                self.mlp._buffers["_w7_wpre_w8k"],
                                self.mlp._buffers["_w7_spre"],
                                w_router_km,
                                self.mlp._bias_2d(),
                                pre_exp_gain,
                                float(self.post_attention_layernorm.eps),
                                float(self.pre_feedforward_layernorm.eps),
                                bool(self.pre_feedforward_layernorm.scale_input),
                                float(self.mlp.router_multiplier),
                                float(self.mlp.route_eps),
                                float(self.mlp.route_scale),
                                float(self.mlp.pre_expert_norm.eps),
                                bool(self.mlp.pre_expert_norm.scale_input),
                            )
                        )
                        prerouted_topk = True
                    else:
                        stream, scaled_logits, expert_in = get_attn_to_moe_bridge_op(
                            tp, bf16_router=(w_router_km.dtype == torch.bfloat16)
                        )(
                            stream,
                            gated,
                            wo_w8k,
                            self.self_attn._o_proj_scale,
                            pa_alpha_arg,
                            pa_beta_arg,
                            pre_ff_gain,
                            self.mlp._buffers["_w7_wpre_w8k"],
                            self.mlp._buffers["_w7_spre"],
                            w_router_km,
                            pre_exp_gain,
                            float(self.post_attention_layernorm.eps),
                            float(self.pre_feedforward_layernorm.eps),
                            bool(self.pre_feedforward_layernorm.scale_input),
                            float(self.mlp.router_multiplier),
                            float(self.mlp.pre_expert_norm.eps),
                            bool(self.mlp.pre_expert_norm.scale_input),
                        )
                else:
                    attn_out = self.self_attn(
                        positions,
                        attn_input,
                        forward_batch,
                        precomputed_qkv_gate=precomputed_qkv_gate,
                        precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                        **cs_kw,
                    )
                    stream, scaled_logits, expert_in = get_post_attn_to_moe_bridge_op(
                        tp
                    )(
                        stream,
                        attn_out,
                        pa_alpha_arg,
                        pa_beta_arg,
                        pre_ff_gain,
                        self.mlp._buffers["_w7_wpre_w8k"],
                        self.mlp._buffers["_w7_spre"],
                        resolve_kn_weight(self.mlp, "_w7_wrouter_km"),
                        pre_exp_gain,
                        float(self.post_attention_layernorm.eps),
                        float(self.pre_feedforward_layernorm.eps),
                        bool(self.pre_feedforward_layernorm.scale_input),
                        float(self.mlp.router_multiplier),
                        float(self.mlp.pre_expert_norm.eps),
                        bool(self.mlp.pre_expert_norm.scale_input),
                    )
                moe_kw = {
                    "precomputed_moe_inputs": (scaled_logits, expert_in),
                    "prerouted_router_topk": prerouted_topk,
                }
                ffn_hidden_arg, router_in_arg = None, None
            else:
                attn_out = self.self_attn(
                    positions,
                    attn_input,
                    forward_batch,
                    precomputed_qkv_gate=precomputed_qkv_gate,
                    precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                    **cs_kw,
                )
                if self._decode_norm_layout >= 2:
                    from sglang_tpu.moe.pallas.fused_rs_muse.decode_norm_router import (
                        get_muse_decode_res_norm_op,
                    )

                    pre_ff_gain = self.pre_feedforward_layernorm.gain()
                    assert pre_ff_gain is not None
                    stream, router_in_arg = get_muse_decode_res_norm_op()(
                        stream,
                        attn_out,
                        self._dummy_gain,
                        self.post_attention_residual_gate.alpha,
                        self.post_attention_residual_gate.beta,
                        pre_ff_gain,
                        float(self.post_attention_layernorm.eps),
                        False,
                        False,
                        float(self.pre_feedforward_layernorm.eps),
                        False,
                    )
                else:
                    stream = self.post_attention_residual_gate(
                        stream, self.post_attention_layernorm(attn_out)
                    )
                    router_in_arg = self.pre_feedforward_layernorm(stream)
                ffn_hidden_arg = router_in_arg.to(torch.bfloat16)
                moe_kw = {}

            if b2_kind > 0:
                can_sh_fn = getattr(self.mlp, "can_return_sharded_moe_out", None)
                has_sh_op = (
                    bool(can_sh_fn(n_tok, decode=is_dec_step))
                    if callable(can_sh_fn)
                    else (
                        self.mlp.__dict__.get("_fused_decode_sharded_op") is not None
                        or self.mlp.__dict__.get("_fused_decode_v2_sharded_op")
                        is not None
                    )
                )
                want_sharded = (
                    is_dec_step
                    and n_tok >= 8 * tp
                    and (n_tok // tp) % 8 == 0
                    and has_sh_op
                )
                moe_out = self.mlp(
                    ffn_hidden_arg,
                    router_in_arg,
                    decode=is_dec_step,
                    return_unprojected_moe_out=True,
                    return_sharded_moe_out=want_sharded,
                    **moe_kw,
                )
                sharded_in = (
                    moe_out.shape[0] * tp == n_tok
                    and moe_out.shape[0] >= 8
                    and moe_out.shape[0] % 8 == 0
                )
                post_ff_gain = self.post_feedforward_layernorm.gain()
                pf_alpha_arg = self.post_feedforward_residual_gate.alpha
                pf_beta_arg = self.post_feedforward_residual_gate.beta
                assert post_ff_gain is not None
                use_qkv_epi = (
                    b2_kind == 3
                    and (
                        tp == 8
                        or (
                            tp == 16
                            and bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI.get())
                        )
                    )
                    and bool(self.__dict__.get("_w8_bridge_qkv_epi", False))
                    and _can_use_bridge_qkv_epi(
                        n_tok,
                        next_layer_attn,
                        cos_sin_step,
                        forward_batch,
                    )
                )
                if chip_sharded_stream and "_w7_wpost_w8k" in self.mlp._buffers:
                    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                        get_moe_post_chip_sharded_final_norm_op,
                        get_moe_to_attn_chip_sharded_bridge_op,
                    )

                    w_post_raw = (
                        resolve_kn_weight(self.mlp, "_w9_wpost_pair_w8k")
                        if has_kn_weight(self.mlp, "_w9_wpost_pair_w8k")
                        else self.mlp._buffers["_w7_wpost_w8k"]
                    )
                    w_post_p = _pair_weight_slice(
                        w_post_raw,
                        expected_pair_cols=int(self.mlp._buffers["_w9_spost_pair"].shape[0])
                        if "_w9_spost_pair" in self.mlp._buffers
                        else int(self.mlp._buffers["_w7_spost"].shape[0]),
                    )
                    s_post_p = self.mlp._buffers.get(
                        "_w9_spost_pair", self.mlp._buffers["_w7_spost"]
                    )
                    if b2_kind == 3:
                        assert (
                            next_input_layernorm is not None
                            and next_layer_attn is not None
                        )
                        next_in_gain = next_input_layernorm.gain()
                        assert next_in_gain is not None
                        next_has_rope = next_layer_attn.rotary_emb is not None
                        wq_cs = resolve_kn_weight(next_layer_attn, "_w7_wqkv_w8k")
                        wg_cs = resolve_kn_weight(next_layer_attn, "_w7_wgate_w8k")
                        if use_qkv_epi:
                            k_sc = float(
                                getattr(next_layer_attn.attn, "k_scale_float", None)
                                or 1.0
                            )
                            v_sc = float(
                                getattr(next_layer_attn.attn, "v_scale_float", None)
                                or 1.0
                            )
                            epi_op = get_moe_to_attn_chip_sharded_bridge_op(
                                tp,
                                sharded_moe_in=sharded_in,
                                fuse_qkv_epi=True,
                                has_rope=next_has_rope,
                            )
                            if next_has_rope:
                                return epi_op(
                                    stream,
                                    moe_out,
                                    w_post_p,
                                    s_post_p,
                                    post_ff_gain,
                                    pf_alpha_arg,
                                    pf_beta_arg,
                                    next_in_gain,
                                    wq_cs,
                                    next_layer_attn._buffers["_w7_sqkv"],
                                    wg_cs,
                                    next_layer_attn._buffers["_w7_sgate"],
                                    cos_sin_step,
                                    float(self.post_feedforward_layernorm.eps),
                                    bool(self.post_feedforward_layernorm.scale_input),
                                    float(next_input_layernorm.eps),
                                    bool(next_input_layernorm.scale_input),
                                    float(next_layer_attn.norm_eps),
                                    float(next_layer_attn.query_scale),
                                    k_sc,
                                    v_sc,
                                )
                            return epi_op(
                                stream,
                                moe_out,
                                w_post_p,
                                s_post_p,
                                post_ff_gain,
                                pf_alpha_arg,
                                pf_beta_arg,
                                next_in_gain,
                                wq_cs,
                                next_layer_attn._buffers["_w7_sqkv"],
                                wg_cs,
                                next_layer_attn._buffers["_w7_sgate"],
                                float(self.post_feedforward_layernorm.eps),
                                bool(self.post_feedforward_layernorm.scale_input),
                                float(next_input_layernorm.eps),
                                bool(next_input_layernorm.scale_input),
                                float(next_layer_attn.norm_eps),
                                float(next_layer_attn.query_scale),
                                k_sc,
                                v_sc,
                            )
                        return get_moe_to_attn_chip_sharded_bridge_op(
                            tp, sharded_moe_in=sharded_in, fuse_qkv_epi=False
                        )(
                            stream,
                            moe_out,
                            w_post_p,
                            s_post_p,
                            post_ff_gain,
                            pf_alpha_arg,
                            pf_beta_arg,
                            next_in_gain,
                            wq_cs,
                            next_layer_attn._buffers["_w7_sqkv"],
                            wg_cs,
                            next_layer_attn._buffers["_w7_sgate"],
                            float(self.post_feedforward_layernorm.eps),
                            bool(self.post_feedforward_layernorm.scale_input),
                            float(next_input_layernorm.eps),
                            bool(next_input_layernorm.scale_input),
                        )
                    if final_layernorm is not None:
                        fin_gain = final_layernorm.gain()
                        assert fin_gain is not None
                        hid_f = get_moe_post_chip_sharded_final_norm_op(
                            tp, sharded_moe_in=sharded_in, return_stream_too=False
                        )(
                            stream,
                            moe_out,
                            w_post_p,
                            s_post_p,
                            post_ff_gain,
                            pf_alpha_arg,
                            pf_beta_arg,
                            fin_gain,
                            float(self.post_feedforward_layernorm.eps),
                            bool(self.post_feedforward_layernorm.scale_input),
                            float(final_layernorm.eps),
                            bool(final_layernorm.scale_input),
                        )
                        return (hid_f,)
                    assert next_input_layernorm is not None
                    next_in_gain = next_input_layernorm.gain()
                    assert next_in_gain is not None
                    return get_moe_post_chip_sharded_final_norm_op(
                        tp, sharded_moe_in=sharded_in, return_stream_too=True
                    )(
                        stream,
                        moe_out,
                        w_post_p,
                        s_post_p,
                        post_ff_gain,
                        pf_alpha_arg,
                        pf_beta_arg,
                        next_in_gain,
                        float(self.post_feedforward_layernorm.eps),
                        bool(self.post_feedforward_layernorm.scale_input),
                        float(next_input_layernorm.eps),
                        bool(next_input_layernorm.scale_input),
                    )
                if tok_sharded_stream and "_w7_wpost_w8k" in self.mlp._buffers:
                    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                        get_moe_post_tok_sharded_final_norm_op,
                        get_moe_to_attn_tok_sharded_bridge_op,
                    )

                    assert sharded_in
                    w_post_p = self.mlp._buffers["_w7_wpost_w8k"]
                    s_post_p = self.mlp._buffers["_w7_spost"]
                    if b2_kind == 3:
                        assert (
                            next_input_layernorm is not None
                            and next_layer_attn is not None
                        )
                        next_in_gain = next_input_layernorm.gain()
                        assert next_in_gain is not None
                        next_has_rope = next_layer_attn.rotary_emb is not None
                        wq_ts = resolve_kn_weight(next_layer_attn, "_w7_wqkv_w8k")
                        wg_ts = resolve_kn_weight(next_layer_attn, "_w7_wgate_w8k")
                        if use_qkv_epi:
                            k_sc = float(
                                getattr(next_layer_attn.attn, "k_scale_float", None)
                                or 1.0
                            )
                            v_sc = float(
                                getattr(next_layer_attn.attn, "v_scale_float", None)
                                or 1.0
                            )
                            epi_op = get_moe_to_attn_tok_sharded_bridge_op(
                                tp, fuse_qkv_epi=True, has_rope=next_has_rope
                            )
                            if next_has_rope:
                                return epi_op(
                                    stream,
                                    moe_out,
                                    w_post_p,
                                    s_post_p,
                                    post_ff_gain,
                                    pf_alpha_arg,
                                    pf_beta_arg,
                                    next_in_gain,
                                    wq_ts,
                                    next_layer_attn._buffers["_w7_sqkv"],
                                    wg_ts,
                                    next_layer_attn._buffers["_w7_sgate"],
                                    cos_sin_step,
                                    float(self.post_feedforward_layernorm.eps),
                                    bool(self.post_feedforward_layernorm.scale_input),
                                    float(next_input_layernorm.eps),
                                    bool(next_input_layernorm.scale_input),
                                    float(next_layer_attn.norm_eps),
                                    float(next_layer_attn.query_scale),
                                    k_sc,
                                    v_sc,
                                )
                            return epi_op(
                                stream,
                                moe_out,
                                w_post_p,
                                s_post_p,
                                post_ff_gain,
                                pf_alpha_arg,
                                pf_beta_arg,
                                next_in_gain,
                                wq_ts,
                                next_layer_attn._buffers["_w7_sqkv"],
                                wg_ts,
                                next_layer_attn._buffers["_w7_sgate"],
                                float(self.post_feedforward_layernorm.eps),
                                bool(self.post_feedforward_layernorm.scale_input),
                                float(next_input_layernorm.eps),
                                bool(next_input_layernorm.scale_input),
                                float(next_layer_attn.norm_eps),
                                float(next_layer_attn.query_scale),
                                k_sc,
                                v_sc,
                            )
                        return get_moe_to_attn_tok_sharded_bridge_op(
                            tp, fuse_qkv_epi=False
                        )(
                            stream,
                            moe_out,
                            w_post_p,
                            s_post_p,
                            post_ff_gain,
                            pf_alpha_arg,
                            pf_beta_arg,
                            next_in_gain,
                            wq_ts,
                            next_layer_attn._buffers["_w7_sqkv"],
                            wg_ts,
                            next_layer_attn._buffers["_w7_sgate"],
                            float(self.post_feedforward_layernorm.eps),
                            bool(self.post_feedforward_layernorm.scale_input),
                            float(next_input_layernorm.eps),
                            bool(next_input_layernorm.scale_input),
                        )
                    if final_layernorm is not None:
                        fin_gain = final_layernorm.gain()
                        assert fin_gain is not None
                        hid_f = get_moe_post_tok_sharded_final_norm_op(
                            tp, return_stream_too=False
                        )(
                            stream,
                            moe_out,
                            w_post_p,
                            s_post_p,
                            post_ff_gain,
                            pf_alpha_arg,
                            pf_beta_arg,
                            fin_gain,
                            float(self.post_feedforward_layernorm.eps),
                            bool(self.post_feedforward_layernorm.scale_input),
                            float(final_layernorm.eps),
                            bool(final_layernorm.scale_input),
                        )
                        return (hid_f,)
                    assert next_input_layernorm is not None
                    next_in_gain = next_input_layernorm.gain()
                    assert next_in_gain is not None
                    return get_moe_post_tok_sharded_final_norm_op(
                        tp, return_stream_too=True
                    )(
                        stream,
                        moe_out,
                        w_post_p,
                        s_post_p,
                        post_ff_gain,
                        pf_alpha_arg,
                        pf_beta_arg,
                        next_in_gain,
                        float(self.post_feedforward_layernorm.eps),
                        bool(self.post_feedforward_layernorm.scale_input),
                        float(next_input_layernorm.eps),
                        bool(next_input_layernorm.scale_input),
                    )

                w_post = self.mlp._buffers["_w7_wpost_w8k"]
                s_post = self.mlp._buffers["_w7_spost"]
                if b2_kind == 3:
                    assert (
                        next_input_layernorm is not None and next_layer_attn is not None
                    )
                    next_in_gain = next_input_layernorm.gain()
                    assert next_in_gain is not None
                    wq_next = resolve_kn_weight(next_layer_attn, "_w7_wqkv_w8k")
                    wg_next = resolve_kn_weight(next_layer_attn, "_w7_wgate_w8k")
                    if use_qkv_epi:
                        from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                            get_moe_to_attn_qkv_epi_bridge_op,
                        )

                        next_has_rope = next_layer_attn.rotary_emb is not None
                        k_sc = float(
                            getattr(next_layer_attn.attn, "k_scale_float", None) or 1.0
                        )
                        v_sc = float(
                            getattr(next_layer_attn.attn, "v_scale_float", None) or 1.0
                        )
                        epi_w7_op = get_moe_to_attn_qkv_epi_bridge_op(
                            tp, sharded_moe_in=sharded_in, has_rope=next_has_rope
                        )
                        if next_has_rope:
                            return epi_w7_op(
                                stream,
                                moe_out,
                                w_post,
                                s_post,
                                post_ff_gain,
                                pf_alpha_arg,
                                pf_beta_arg,
                                next_in_gain,
                                wq_next,
                                next_layer_attn._buffers["_w7_sqkv"],
                                wg_next,
                                next_layer_attn._buffers["_w7_sgate"],
                                cos_sin_step,
                                float(self.post_feedforward_layernorm.eps),
                                bool(self.post_feedforward_layernorm.scale_input),
                                float(next_input_layernorm.eps),
                                bool(next_input_layernorm.scale_input),
                                float(next_layer_attn.norm_eps),
                                float(next_layer_attn.query_scale),
                                k_sc,
                                v_sc,
                            )
                        return epi_w7_op(
                            stream,
                            moe_out,
                            w_post,
                            s_post,
                            post_ff_gain,
                            pf_alpha_arg,
                            pf_beta_arg,
                            next_in_gain,
                            wq_next,
                            next_layer_attn._buffers["_w7_sqkv"],
                            wg_next,
                            next_layer_attn._buffers["_w7_sgate"],
                            float(self.post_feedforward_layernorm.eps),
                            bool(self.post_feedforward_layernorm.scale_input),
                            float(next_input_layernorm.eps),
                            bool(next_input_layernorm.scale_input),
                            float(next_layer_attn.norm_eps),
                            float(next_layer_attn.query_scale),
                            k_sc,
                            v_sc,
                        )
                    overlap_epi = bool(
                        _env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE2_OVERLAP_EPI", False)
                    )
                    use_direct_b2_epi = (
                        bool(
                            _env_get(
                                "SGLANG_TPU_MUSE_DECODE_BRIDGE2_DIRECT_QKV_EPI", False
                            )
                        )
                        and tp == 8
                        and getattr(next_layer_attn, "decode_qkv_epilogue", False)
                        and wq_next.shape[1] == 1280
                        and wg_next.shape[1] == 1024
                        and can_use_muse_decode_qkv_epilogue(
                            torch.empty(
                                (n_tok, 1280),
                                dtype=torch.bfloat16,
                                device=stream.device,
                            ),
                            next_layer_attn.rotary_emb,
                            next_layer_attn.attn,
                            forward_batch,
                        )
                    )
                    if use_direct_b2_epi:
                        from sglang_tpu.kernels.decode_collective_bridges_carb import (
                            get_moe_to_attn_direct_qkv_epi_bridge_op,
                        )

                        next_has_rope = next_layer_attn.rotary_emb is not None
                        k_sc_n = float(
                            getattr(next_layer_attn.attn, "k_scale_float", None) or 1.0
                        )
                        v_sc_n = float(
                            getattr(next_layer_attn.attn, "v_scale_float", None) or 1.0
                        )
                        if next_has_rope:
                            cs_n = (
                                cos_sin_step
                                if cos_sin_step is not None
                                else get_decode_rope_step_op()(
                                    positions.to(torch.int32),
                                    next_layer_attn.rotary_emb.cos_sin_pairs,
                                )
                            )
                            return get_moe_to_attn_direct_qkv_epi_bridge_op(
                                tp,
                                has_rope=True,
                                sharded_moe_in=sharded_in,
                                overlap_mate_epi=overlap_epi,
                            )(
                                stream,
                                moe_out,
                                w_post,
                                s_post,
                                post_ff_gain,
                                pf_alpha_arg,
                                pf_beta_arg,
                                next_in_gain,
                                wq_next,
                                next_layer_attn._buffers["_w7_sqkv"],
                                wg_next,
                                next_layer_attn._buffers["_w7_sgate"],
                                cs_n,
                                float(self.post_feedforward_layernorm.eps),
                                bool(self.post_feedforward_layernorm.scale_input),
                                float(next_input_layernorm.eps),
                                bool(next_input_layernorm.scale_input),
                                float(next_layer_attn.norm_eps),
                                float(next_layer_attn.query_scale),
                                k_sc_n,
                                v_sc_n,
                            )
                        return get_moe_to_attn_direct_qkv_epi_bridge_op(
                            tp,
                            has_rope=False,
                            sharded_moe_in=sharded_in,
                            overlap_mate_epi=overlap_epi,
                        )(
                            stream,
                            moe_out,
                            w_post,
                            s_post,
                            post_ff_gain,
                            pf_alpha_arg,
                            pf_beta_arg,
                            next_in_gain,
                            wq_next,
                            next_layer_attn._buffers["_w7_sqkv"],
                            wg_next,
                            next_layer_attn._buffers["_w7_sgate"],
                            float(self.post_feedforward_layernorm.eps),
                            bool(self.post_feedforward_layernorm.scale_input),
                            float(next_input_layernorm.eps),
                            bool(next_input_layernorm.scale_input),
                            float(next_layer_attn.norm_eps),
                            float(next_layer_attn.query_scale),
                            k_sc_n,
                            v_sc_n,
                        )
                    if (
                        overlap_epi
                        and wq_next.shape[1] % 256 == 0
                        and wg_next.shape[1] % 256 == 0
                    ):
                        from sglang_tpu.kernels.decode_collective_bridges_carb import (
                            get_moe_to_attn_overlap_bridge_op,
                        )

                        b2_op = get_moe_to_attn_overlap_bridge_op(
                            tp, sharded_moe_in=sharded_in
                        )
                    else:
                        b2_op = get_moe_to_attn_bridge_op(tp, sharded_moe_in=sharded_in)
                    return b2_op(
                        stream,
                        moe_out,
                        w_post,
                        s_post,
                        post_ff_gain,
                        pf_alpha_arg,
                        pf_beta_arg,
                        next_in_gain,
                        wq_next,
                        next_layer_attn._buffers["_w7_sqkv"],
                        wg_next,
                        next_layer_attn._buffers["_w7_sgate"],
                        float(self.post_feedforward_layernorm.eps),
                        bool(self.post_feedforward_layernorm.scale_input),
                        float(next_input_layernorm.eps),
                        bool(next_input_layernorm.scale_input),
                    )
                if b2_kind == 2:
                    assert next_input_layernorm is not None
                    next_in_gain = next_input_layernorm.gain()
                    assert next_in_gain is not None
                    return get_moe_post_ag_res_norm_op(tp, sharded_moe_in=sharded_in)(
                        stream,
                        moe_out,
                        w_post,
                        s_post,
                        post_ff_gain,
                        pf_alpha_arg,
                        pf_beta_arg,
                        next_in_gain,
                        float(self.post_feedforward_layernorm.eps),
                        bool(self.post_feedforward_layernorm.scale_input),
                        float(next_input_layernorm.eps),
                        bool(next_input_layernorm.scale_input),
                    )
                if final_layernorm is not None:
                    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                        get_moe_post_ag_final_norm_op,
                    )

                    fin_gain = final_layernorm.gain()
                    assert fin_gain is not None
                    hid_w7 = get_moe_post_ag_final_norm_op(
                        tp, sharded_moe_in=sharded_in
                    )(
                        stream,
                        moe_out,
                        w_post,
                        s_post,
                        post_ff_gain,
                        pf_alpha_arg,
                        pf_beta_arg,
                        fin_gain,
                        float(self.post_feedforward_layernorm.eps),
                        bool(self.post_feedforward_layernorm.scale_input),
                        float(final_layernorm.eps),
                        bool(final_layernorm.scale_input),
                    )
                    return (hid_w7,)
                return get_moe_post_ag_res_only_op(tp, sharded_moe_in=sharded_in)(
                    stream,
                    moe_out,
                    w_post,
                    s_post,
                    post_ff_gain,
                    pf_alpha_arg,
                    pf_beta_arg,
                    float(self.post_feedforward_layernorm.eps),
                    bool(self.post_feedforward_layernorm.scale_input),
                )

            # b1_kind > 0 with b2_kind == 0: reuse standard post-FFN epilogue.
            use_tp_ag_fuse = (
                self._decode_norm_layout >= 4
                and self.mlp.tp_size > 1
                and 16 <= n_tok <= _decode_max_tokens()
                and n_tok % 16 == 0
                and not self.mlp.fuses_post_gather(n_tok, decode=is_dec_step)
            )
            ffn_output = self.mlp(
                None,
                None,
                return_untransposed_gather=use_tp_ag_fuse,
                decode=is_dec_step,
                **moe_kw,
            )
            if self._decode_norm_layout > 0:
                from sglang_tpu.moe.pallas.fused_rs_muse.decode_norm_router import (
                    get_muse_decode_res_norm_op,
                    get_muse_decode_res_only_op,
                    get_muse_decode_rmsnorm_op,
                    get_muse_decode_tp_ag_res_norm_op,
                    get_muse_decode_tp_ag_res_only_op,
                )

                post_ff_gain = self.post_feedforward_layernorm.gain()
                assert post_ff_gain is not None
                if use_tp_ag_fuse:
                    if (
                        self._decode_norm_layout >= 5
                        and next_input_layernorm is not None
                    ):
                        next_in_gain = next_input_layernorm.gain()
                        assert next_in_gain is not None
                        return get_muse_decode_tp_ag_res_norm_op()(
                            stream,
                            ffn_output,
                            post_ff_gain,
                            self.post_feedforward_residual_gate.alpha,
                            self.post_feedforward_residual_gate.beta,
                            next_in_gain,
                            int(self.mlp.tp_size),
                            float(self.post_feedforward_layernorm.eps),
                            True,
                            bool(self.post_feedforward_layernorm.scale_input),
                            float(next_input_layernorm.eps),
                            True,
                        )
                    return get_muse_decode_tp_ag_res_only_op()(
                        stream,
                        ffn_output,
                        post_ff_gain,
                        self.post_feedforward_residual_gate.alpha,
                        self.post_feedforward_residual_gate.beta,
                        int(self.mlp.tp_size),
                        float(self.post_feedforward_layernorm.eps),
                        True,
                        bool(self.post_feedforward_layernorm.scale_input),
                    )
                if (
                    self._decode_norm_layout in (3, 5)
                    and next_input_layernorm is not None
                ):
                    next_in_gain = next_input_layernorm.gain()
                    assert next_in_gain is not None
                    return get_muse_decode_res_norm_op()(
                        stream,
                        ffn_output,
                        post_ff_gain,
                        self.post_feedforward_residual_gate.alpha,
                        self.post_feedforward_residual_gate.beta,
                        next_in_gain,
                        float(self.post_feedforward_layernorm.eps),
                        True,
                        bool(self.post_feedforward_layernorm.scale_input),
                        float(next_input_layernorm.eps),
                        True,
                    )
                if self._decode_norm_layout >= 2:
                    return get_muse_decode_res_only_op()(
                        stream,
                        ffn_output,
                        post_ff_gain,
                        self.post_feedforward_residual_gate.alpha,
                        self.post_feedforward_residual_gate.beta,
                        float(self.post_feedforward_layernorm.eps),
                        True,
                        bool(self.post_feedforward_layernorm.scale_input),
                    )
                pf_norm = get_muse_decode_rmsnorm_op()(
                    ffn_output,
                    post_ff_gain,
                    float(self.post_feedforward_layernorm.eps),
                    True,
                    bool(self.post_feedforward_layernorm.scale_input),
                    False,
                )
                return self.post_feedforward_residual_gate(stream, pf_norm)
            return self.post_feedforward_residual_gate(
                stream, self.post_feedforward_layernorm(ffn_output)
            )
        if (
            self._decode_norm_layout > 0
            and forward_batch.forward_mode != ForwardMode.EXTEND
            and 8 <= n_tok <= _decode_max_tokens()
            and n_tok % 8 == 0
        ):
            from sglang_tpu.moe.pallas.fused_rs_muse.decode_norm_router import (
                get_muse_decode_res_norm_op,
                get_muse_decode_res_only_op,
                get_muse_decode_rmsnorm_op,
                get_muse_decode_tp_ag_res_norm_op,
                get_muse_decode_tp_ag_res_only_op,
            )

            has_precomp_attn = (
                precomputed_gated is not None
                or precomputed_prepared_qkvg is not None
                or precomputed_qkv_gate is not None
            )
            if has_precomp_attn:
                attn_input = None
            elif precomputed_attn_input is not None:
                attn_input = precomputed_attn_input
            else:
                in_gain = self.input_layernorm.gain()
                assert in_gain is not None
                attn_input = get_muse_decode_rmsnorm_op()(
                    stream,
                    in_gain,
                    float(self.input_layernorm.eps),
                    True,
                    bool(self.input_layernorm.scale_input),
                    True,
                )
            ar_mode = (
                0
                if has_precomp_attn
                else self._active_fused_o_proj_ar_mode(n_tok, forward_batch)
            )
            if ar_mode in (1, 3):
                stream, router_input, ffn_hidden = self._run_fused_o_proj_ar_post_attn(
                    ar_mode, positions, attn_input, stream, forward_batch, **cs_kw
                )
            else:
                if ar_mode == 2:
                    from sglang_tpu.moe.pallas.fused_rs_muse.attn_ar_res_norm import (
                        get_muse_decode_bridge_ar_op,
                    )

                    o_part = self._forward_attn_with_precomputed(
                        positions,
                        attn_input,
                        forward_batch,
                        skip_o_proj_all_reduce=True,
                        precomputed_gated=precomputed_gated,
                        precomputed_qkv_gate=precomputed_qkv_gate,
                        precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                        cs_kw=cs_kw,
                    )
                    attn_output = get_muse_decode_bridge_ar_op(
                        _layer_tp_size(self.self_attn.o_proj)
                    )(o_part)
                else:
                    attn_output = self._forward_attn_with_precomputed(
                        positions,
                        attn_input,
                        forward_batch,
                        skip_o_proj_all_reduce=False,
                        precomputed_gated=precomputed_gated,
                        precomputed_qkv_gate=precomputed_qkv_gate,
                        precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                        cs_kw=cs_kw,
                    )
                if self._decode_norm_layout >= 2:
                    pre_ff_gain = self.pre_feedforward_layernorm.gain()
                    assert pre_ff_gain is not None
                    stream, router_input = get_muse_decode_res_norm_op()(
                        stream,
                        attn_output,
                        self._dummy_gain,
                        self.post_attention_residual_gate.alpha,
                        self.post_attention_residual_gate.beta,
                        pre_ff_gain,
                        float(self.post_attention_layernorm.eps),
                        False,
                        False,
                        float(self.pre_feedforward_layernorm.eps),
                        False,
                    )
                else:
                    pa_norm = get_muse_decode_rmsnorm_op()(
                        attn_output,
                        self._dummy_gain,
                        float(self.post_attention_layernorm.eps),
                        False,
                        False,
                        False,
                    )
                    stream = self.post_attention_residual_gate(stream, pa_norm)
                    pre_ff_gain = self.pre_feedforward_layernorm.gain()
                    assert pre_ff_gain is not None
                    router_input = get_muse_decode_rmsnorm_op()(
                        stream,
                        pre_ff_gain,
                        float(self.pre_feedforward_layernorm.eps),
                        True,
                        bool(self.pre_feedforward_layernorm.scale_input),
                        False,
                    )
                ffn_hidden = router_input.to(torch.bfloat16)
            is_dec_step = forward_batch.forward_mode.is_decode() or (
                getattr(self, "_decode_fuse_target_verify", False)
                and forward_batch.forward_mode.is_target_verify()
            )
            use_tp_ag_fuse = (
                self._decode_norm_layout >= 4
                and self.mlp.tp_size > 1
                and 16 <= n_tok <= _decode_max_tokens()
                and n_tok % 16 == 0
                and not self.mlp.fuses_post_gather(n_tok, decode=is_dec_step)
            )
            ffn_output = self.mlp(
                ffn_hidden,
                router_input,
                return_untransposed_gather=use_tp_ag_fuse,
                decode=is_dec_step,
            )
            post_ff_gain = self.post_feedforward_layernorm.gain()
            assert post_ff_gain is not None
            if use_tp_ag_fuse:
                if self._decode_norm_layout >= 5 and next_input_layernorm is not None:
                    next_in_gain = next_input_layernorm.gain()
                    assert next_in_gain is not None
                    return get_muse_decode_tp_ag_res_norm_op()(
                        stream,
                        ffn_output,
                        post_ff_gain,
                        self.post_feedforward_residual_gate.alpha,
                        self.post_feedforward_residual_gate.beta,
                        next_in_gain,
                        int(self.mlp.tp_size),
                        float(self.post_feedforward_layernorm.eps),
                        True,
                        bool(self.post_feedforward_layernorm.scale_input),
                        float(next_input_layernorm.eps),
                        True,
                    )
                return get_muse_decode_tp_ag_res_only_op()(
                    stream,
                    ffn_output,
                    post_ff_gain,
                    self.post_feedforward_residual_gate.alpha,
                    self.post_feedforward_residual_gate.beta,
                    int(self.mlp.tp_size),
                    float(self.post_feedforward_layernorm.eps),
                    True,
                    bool(self.post_feedforward_layernorm.scale_input),
                )
            if self._decode_norm_layout in (3, 5) and next_input_layernorm is not None:
                next_in_gain = next_input_layernorm.gain()
                assert next_in_gain is not None
                return get_muse_decode_res_norm_op()(
                    stream,
                    ffn_output,
                    post_ff_gain,
                    self.post_feedforward_residual_gate.alpha,
                    self.post_feedforward_residual_gate.beta,
                    next_in_gain,
                    float(self.post_feedforward_layernorm.eps),
                    True,
                    bool(self.post_feedforward_layernorm.scale_input),
                    float(next_input_layernorm.eps),
                    True,
                )
            if self._decode_norm_layout >= 2:
                return get_muse_decode_res_only_op()(
                    stream,
                    ffn_output,
                    post_ff_gain,
                    self.post_feedforward_residual_gate.alpha,
                    self.post_feedforward_residual_gate.beta,
                    float(self.post_feedforward_layernorm.eps),
                    True,
                    bool(self.post_feedforward_layernorm.scale_input),
                )
            pf_norm = get_muse_decode_rmsnorm_op()(
                ffn_output,
                post_ff_gain,
                float(self.post_feedforward_layernorm.eps),
                True,
                bool(self.post_feedforward_layernorm.scale_input),
                False,
            )
            return self.post_feedforward_residual_gate(stream, pf_norm)

        has_precomp_attn = (
            precomputed_gated is not None
            or precomputed_prepared_qkvg is not None
            or precomputed_qkv_gate is not None
        )
        attn_input = (
            None
            if has_precomp_attn
            else (
                precomputed_attn_input
                if precomputed_attn_input is not None
                else self.input_layernorm(stream).to(torch.bfloat16)
            )
        )
        ar_mode = (
            0
            if has_precomp_attn
            else self._active_fused_o_proj_ar_mode(n_tok, forward_batch)
        )
        if ar_mode in (1, 3):
            stream, router_input, ffn_hidden = self._run_fused_o_proj_ar_post_attn(
                ar_mode, positions, attn_input, stream, forward_batch, **cs_kw
            )
        else:
            if ar_mode == 2:
                from sglang_tpu.moe.pallas.fused_rs_muse.attn_ar_res_norm import (
                    get_muse_decode_bridge_ar_op,
                )

                o_part = self._forward_attn_with_precomputed(
                    positions,
                    attn_input,
                    forward_batch,
                    skip_o_proj_all_reduce=True,
                    precomputed_gated=precomputed_gated,
                    precomputed_qkv_gate=precomputed_qkv_gate,
                    precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                    cs_kw=cs_kw,
                )
                attn_output = get_muse_decode_bridge_ar_op(
                    _layer_tp_size(self.self_attn.o_proj)
                )(o_part)
            else:
                attn_output = self._forward_attn_with_precomputed(
                    positions,
                    attn_input,
                    forward_batch,
                    skip_o_proj_all_reduce=False,
                    precomputed_gated=precomputed_gated,
                    precomputed_qkv_gate=precomputed_qkv_gate,
                    precomputed_prepared_qkvg=precomputed_prepared_qkvg,
                    cs_kw=cs_kw,
                )
            stream = self.post_attention_residual_gate(
                stream, self.post_attention_layernorm(attn_output)
            )
            router_input = self.pre_feedforward_layernorm(stream)
            ffn_hidden = router_input.to(torch.bfloat16)
        ffn_output = self.mlp(
            ffn_hidden,
            router_input,
            decode=(
                forward_batch.forward_mode.is_decode()
                or (
                    getattr(self, "_decode_fuse_target_verify", False)
                    and forward_batch.forward_mode.is_target_verify()
                )
            ),
        )
        return self.post_feedforward_residual_gate(
            stream, self.post_feedforward_layernorm(ffn_output)
        )


class _FusedGreedyLogits:
    """Carrier for fused ``kn_k62_fnorm -> fp8_lm_head_argmax`` greedy outputs."""

    __slots__ = ("top_logits", "top_ids")

    def __init__(self, top_logits: torch.Tensor, top_ids: torch.Tensor) -> None:
        self.top_logits = top_logits
        self.top_ids = top_ids


def _select_kn_fused_lm_head_tn(
    *,
    tp: int,
    n_tok: int,
    pps_ful: int,
    is_shared_ful: bool,
    hoist_2s_en: bool = False,
    sh_grp_ful: int = 0,
) -> Optional[int]:
    """Return optimal ``lmh_tn`` (256, 512, or 1024) for 2-scope ``kn_k62_fnorm -> lm_head`` fusion, or None.

    Strictly gated to silicon-verified 2-scope (``use_3scope=False``) winning regimes:
    - TP=8 B=128: shared prefix (``tn=512`` when ``hoist_2s_en=True``, ``tn=1024`` otherwise)
      or non-shared ``5 < pps <= 8`` (3K..4K: ``tn=1024``) / ``pps > 8`` (5K..256K: ``tn=512``);
      non-shared ``pps <= 5`` (1K..2K) uses 3-scope;
    - TP=8 B=64: shared prefix with ``sh_grp_ful != 32`` (``SH64/SH128``) or non-shared
      ``0 < pps_ful <= 2`` (``1/1k``, ``MB``) -> ``tn=1024``; non-shared ``pps_ful > 2``
      (``2k/1k..16k/1k``) and ``sh_grp_ful == 32`` (``SH32``) use standalone (return None).
    - TP=8 B=32: ``tn=1024`` for non-shared ``8 < pps_ful <= 32`` (6K..16K, ``-384..-483us``,
      ``0-ULP``) or shared ``sh_grp_ful >= 64`` (SH64..256: ``-494..-648us`` with ``m_buckets=(16,)``),
      ``tn=256`` for non-shared ``0 < pps_ful <= 5`` (1K..2K), and ``tn=512`` across
      ``5 < pps_ful <= 8``, ``>= 20K``, and ``SH32`` (-173..-183.5KB IMEM).
    All 3-scope regimes (``B in {256, 384, 512}``, TP=8 B=128 non-shared ``pps<=5``,
    TP=16 B=128 ``pps>=8``) and TP=16 stay unfused by default (return None).
    """
    if tp == 8 and n_tok == 128:
        if is_shared_ful:
            return 512 if hoist_2s_en else 1024
        if 5 < pps_ful <= 8:
            return 1024
        if pps_ful > 8:
            return 512
        return None
    if tp == 8 and n_tok == 64:
        if is_shared_ful:
            return None if sh_grp_ful == 32 else 1024
        if 0 < pps_ful <= 2:
            return 1024
        return None
    if tp == 8 and n_tok == 32:
        if (not is_shared_ful) and (8 < pps_ful <= 32):
            return 1024
        if (not is_shared_ful) and (0 < pps_ful <= 5):
            return 256
        if is_shared_ful and sh_grp_ful >= 64:
            return 1024
        if is_shared_ful or pps_ful > 0:
            return 512
        return None
    return None


class MuseSparkTextModel(nn.Module):
    def __init__(
        self,
        config: MuseSparkTextConfig,
        max_position: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.config = config
        self.pp_group = get_parallel().pp_group
        # Layers whose output stream feeds a DFlash draft.
        self.layers_to_capture: List[int] = []
        # SGLANG_TPU_MUSE_KERNEL_ENABLED: set after weight loading when the layout fits.
        self.prefill_kernels = None
        self._capture_slots_by_layer: dict[int, List[int]] = {}
        self.embed_tokens = (
            VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=None,
                prefix=add_prefix("embed_tokens", prefix),
            )
            if self.pp_group.is_first_rank
            else PPMissingLayer()
        )
        rope_thetas = {theta for theta in config.layer_rope_theta if theta > 0}
        if len(rope_thetas) != 1:
            raise NotImplementedError("Muse Spark RoPE layers must share one theta")
        self.rotary_emb = MuseSparkInterleavedRope(
            config.head_dim, max_position=max_position, base=rope_thetas.pop()
        )
        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: MuseSparkDecoderLayer(
                config,
                idx,
                self.rotary_emb,
                quant_config,
                prefix,
            ),
            prefix=add_prefix("layers", prefix),
        )
        # The output norm's gain is centered on zero, unlike the per-layer norms.
        self.norm = (
            MuseSparkRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )
        self._decode_norm_layout = (
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_NORM_LAYOUT.get()
        )
        self._decode_col_bridges = int(
            _env_get("SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES", 0)
        )

    def _set_layers_to_capture(self, layer_ids: List[int]) -> None:
        self.layers_to_capture = list(layer_ids)
        slots_by_layer: dict[int, List[int]] = {}
        for slot, layer_id in enumerate(self.layers_to_capture):
            if self.start_layer <= layer_id < self.end_layer:
                slots_by_layer.setdefault(layer_id, []).append(slot)
        self._capture_slots_by_layer = slots_by_layer

    def _relay_aux_hidden_states(
        self,
        incoming: Optional[torch.Tensor],
        captured_by_slot: dict[int, torch.Tensor],
        num_tokens: int,
        device: torch.device,
    ) -> torch.Tensor:
        hidden = self.config.hidden_size
        if incoming is None:
            unfilled = torch.zeros(
                (num_tokens, hidden), dtype=torch.bfloat16, device=device
            )
            slots = [unfilled] * len(self.layers_to_capture)
        else:
            slots = list(torch.split(incoming, hidden, dim=-1))
        for slot, captured in captured_by_slot.items():
            slots[slot] = captured
        return torch.cat(slots, dim=-1)

    def _maybe_forward_embed_l0_rpad(
        self,
        *,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        cos_sin_step: Optional[torch.Tensor],
        n_tok: int,
        tp: int,
        replicated: bool,
        pending_step_c_kv_writes: list,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Run fused L0 ``[embed + norms + QKV/RoPE/gate + L0 RPAd]`` megakernel when eligible."""
        ready_key = (
            "_w18_fuse_l0_rep_b16_ready" if replicated else "_w18_fuse_l0_rpad_ready"
        )
        if not bool(self.__dict__.get(ready_key, False)):
            return None
        if not (
            bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L0.get())
            and bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL.get())
            and forward_batch is not None
            and forward_batch.forward_mode.is_decode()
            and not bool(_env_get("SGLANG_TPU_MUSE_MK_M2M", False))
        ):
            return None
        max_dec = _decode_max_tokens()
        allow_b384 = max_dec >= 384
        allow_b512 = max_dec >= 512
        valid_b = (
            (8, 16)
            if replicated
            else _chip_sharded_decode_batches(
                tp,
                allow_b384=allow_b384,
                allow_b512=allow_b512,
                has_small_tp8_b32=(tp == 8),
                superkernel=True,
            )
        )
        if n_tok not in valid_b:
            return None
        emb_w = self.embed_tokens.weight
        if (
            emb_w.ndim != 2
            or emb_w.shape[0] < 16
            or emb_w.shape[0] % 2 != 0
            or emb_w.shape[1] % 1024 != 0
        ):
            return None
        l0 = self.layers[self.start_layer]
        l0_ln = l0.input_layernorm
        l0_attn = l0.self_attn
        l0_gain = l0_ln.gain()
        if (
            l0_gain is None
            or "_w7_wqkv_w8k" not in l0_attn._buffers
            or "_w7_wgate_w8k" not in l0_attn._buffers
            or not getattr(l0_attn, "decode_attn_gate_fuse", False)
        ):
            return None
        capture_mode = getattr(
            forward_batch, "capture_hidden_mode", CaptureHiddenMode.NULL
        )
        if capture_mode is not None and capture_mode.is_full():
            return None
        use_qkv_epi = (
            (tp == 8 or bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI.get()))
            and bool(l0.__dict__.get("_w8_bridge_qkv_epi", False))
            and _can_use_bridge_qkv_epi(
                n_tok, l0_attn, cos_sin_step, forward_batch
            )
        )
        l0_has_rope = l0_attn.rotary_emb is not None
        if not use_qkv_epi or (l0_has_rope and cos_sin_step is None):
            return None

        from sglang_tpu.attention_pallas_rpa_base import _fused_kv_operands
        from sglang_tpu.decode_qkv_epilogue_tpu import _resolve_decode_attn_backend
        from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
            resolve_step_c_rpa_plan,
        )
        from sglang_tpu.muse_megakernel.decode.b1_moe_ops import (
            get_embed_l0_rpad_chip_sharded_op,
            get_embed_l0_rpad_replicated_b16_op,
        )

        backend = _resolve_decode_attn_backend(forward_batch)
        md = getattr(backend, "forward_metadata", None) if backend is not None else None
        sw = getattr(l0_attn.attn, "sliding_window_size", None)
        if sw is not None and sw <= 0:
            sw = None
        elif sw is not None:
            sw = int(sw) + 1
        rpa_mode_str = _resolve_step_c_layer_rpa_mode(
            str(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST.get()).strip(),
            is_swa=(sw is not None),
            full_layer_ord=getattr(l0_attn, "_w9_full_layer_ord", None),
            num_full_layers=getattr(l0_attn, "_w9_num_full_layers", 0),
        )
        lc_swa_step_c = bool(tpu_envs.SGLANG_TPU_MUSE_MK_STEP_C_LC_SWA.get())
        lc_full_step_c = bool(tpu_envs.SGLANG_TPU_MUSE_MK_STEP_C_LC_FULL.get())
        has_shared_lc = md is not None and (
            getattr(md, "full_decode_distribution", None) is not None
            or int(getattr(getattr(md, "distribution", None), "shape", (3,))[0]) > 3
        )
        if not (
            rpa_mode_str
            and backend is not None
            and md is not None
            and getattr(backend, "_decode_prepared_gated_op", None) is not None
            and getattr(md, "decode_query_size", 0) == 1
            and (
                (not has_shared_lc)
                or (lc_swa_step_c and sw is not None)
                or (lc_full_step_c and sw is None)
            )
            and backend.can_forward_decode_prepared(l0_attn.attn, forward_batch)
        ):
            return None

        kv_cache, kv_layer_idx = _fused_kv_operands(
            backend.token_to_kv_pool, l0_attn.attn.layer_id
        )
        kv_lens = backend._kv_lens(forward_batch)
        page_indices = backend._layer_page_indices(
            l0_attn.attn.layer_id, is_swa_layer=(sw is not None)
        )
        cu_q_lens = md.cu_q_lens
        cu_kv_lens = md.cu_kv_lens
        distribution = backend._layer_distribution(is_swa_layer=(sw is not None))
        sub_pool = getattr(
            backend.token_to_kv_pool,
            "swa_kv_pool" if sw is not None else "full_kv_pool",
            None,
        )
        dense2 = bool(
            getattr(
                sub_pool,
                "kv_pack_dense2",
                getattr(backend, "_kv_pack_dense2", False),
            )
        )
        bd4 = bool(
            getattr(
                sub_pool,
                "kv_pack_bd4",
                getattr(backend, "_kv_pack_bd4", False),
            )
        )
        phys_rows = int(kv_cache.shape[1 if kv_layer_idx is None else 2])
        pages_per_seq = int(page_indices.shape[0]) // max(1, int(kv_lens.shape[0]))
        dist_len = int(distribution.shape[0])
        n_seqs_l0 = int(kv_lens.shape[0])
        shared_grp_l0 = (
            n_seqs_l0 // (dist_len - 3)
            if (dist_len > 3 and (n_seqs_l0 % (dist_len - 3)) == 0)
            else 0
        )
        cfg_l0_rpa, _, _, _, l0_rpa_ok = resolve_step_c_rpa_plan(
            rpa_mode_str,
            sliding_window=sw,
            pages_per_seq=pages_per_seq,
            phys_page_rows=phys_rows,
            kv_pack_dense2=dense2,
            kv_pack_bd4=bd4,
            b_tokens=n_tok,
            max_num_seqs=n_seqs_l0,
            shared_group_size=shared_grp_l0,
            has_shared_prefix=(dist_len > 3),
            allow_large_b=(not replicated),
        )
        if not l0_rpa_ok or (tp == 16 and cfg_l0_rpa.num_slots > 8):
            return None

        op_l0 = (
            get_embed_l0_rpad_replicated_b16_op
            if replicated
            else get_embed_l0_rpad_chip_sharded_op
        )(
            tp,
            has_rope=l0_has_rope,
            has_layer_idx=(kv_layer_idx is not None),
            kv_pack_dense2=dense2,
            kv_pack_bd4=bd4,
            rpa_mode_str=rpa_mode_str,
        )
        cs_tail = (cos_sin_step,) if l0_has_rope else ()
        lidx_tail = (kv_layer_idx,) if kv_layer_idx is not None else ()
        k_sc = float(getattr(l0_attn.attn, "k_scale_float", None) or 1.0)
        v_sc = float(getattr(l0_attn.attn, "v_scale_float", None) or 1.0)
        stream_l0, gated_l0, kv_merged_l0 = op_l0(
            input_ids.to(torch.int32),
            emb_w,
            l0_gain,
            l0_attn._buffers["_w7_wqkv_w8k"],
            l0_attn._buffers["_w7_sqkv"],
            l0_attn._buffers["_w7_wgate_w8k"],
            l0_attn._buffers["_w7_sgate"],
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            cu_kv_lens,
            distribution,
            *cs_tail,
            *lidx_tail,
            float(self.config.rms_norm_eps),
            float(l0_ln.eps),
            bool(l0_ln.scale_input),
            float(l0_attn.norm_eps),
            float(l0_attn.query_scale),
            k_sc,
            v_sc,
            float(l0_attn.attn.scaling),
            int(sw) if sw is not None else -1,
            k_sc,
            v_sc,
            float(l0_attn.norm_eps),
        )
        swa_groups = getattr(backend, "_swa_layer_groups", None)
        if sw is not None and getattr(md, "swa_page_indices", None) is not None:
            g_id = (
                int(swa_groups.get(l0_attn.attn.layer_id, 0))
                if swa_groups is not None
                else 0
            )
            swa_grp = (
                0
                if (g_id == 0 or getattr(md, "swa_group_page_indices", None) is None)
                else g_id
            )
        else:
            swa_grp = -1
        grp_key = (
            kv_layer_idx is not None,
            sw is not None,
            swa_grp,
            bool(dense2),
            bool(bd4),
        )
        q_ksum_l0 = _quest_step_c_k_summary(
            backend.token_to_kv_pool,
            l0_attn.attn.layer_id,
            is_swa=(sw is not None),
            kv_layer_idx=kv_layer_idx,
        )
        pending_step_c_kv_writes.append(
            (
                kv_cache,
                kv_lens,
                page_indices,
                cu_q_lens,
                cu_kv_lens,
                distribution,
                kv_layer_idx,
                kv_merged_l0,
                dense2,
                bd4,
                grp_key,
                int(l0_attn.attn.layer_id),
                *(() if q_ksum_l0 is None else (q_ksum_l0,)),
            )
        )
        return stream_l0, gated_l0

    @staticmethod
    def _pack_step_c_vecs_f32_torch(
        lyr: MuseSparkDecoderLayer,
        next_ln: MuseSparkRMSNorm,
        next_attn: MuseSparkAttention,
        *,
        replicated: bool,
    ) -> Optional[torch.Tensor]:
        """Pack one layer's 14 static ``f32`` Step (c) vectors into ``(1, total_cols)`` own-storage ``f32``."""
        mlp = lyr.mlp
        pre_s_key = "_w7_spre" if replicated else "_w8_spre_pair"
        post_s_key = "_w7_spost" if replicated else "_w9_spost_pair"
        pre_w_key = "_w7_wpre_w8k" if replicated else "_w8_wpre_pair_w8k"
        post_w_key = "_w7_wpost_w8k" if replicated else "_w9_wpost_pair_w8k"
        if (
            lyr.self_attn._o_proj_scale is None
            or pre_s_key not in mlp._buffers
            or post_s_key not in mlp._buffers
            or not has_kn_weight(mlp, pre_w_key)
            or not has_kn_weight(mlp, post_w_key)
            or not has_kn_weight(next_attn, "_w7_wqkv_w8k")
            or not has_kn_weight(next_attn, "_w7_wgate_w8k")
            or "_w7_sqkv" not in next_attn._buffers
            or "_w7_sgate" not in next_attn._buffers
            or (
                "_fused_decode_norm" not in mlp._buffers
                and "_fused_decode_norm_2d" not in mlp._buffers
            )
        ):
            return None
        pre_ff_gain = lyr.pre_feedforward_layernorm.gain()
        pre_exp_gain = mlp.pre_expert_norm.gain()
        post_ff_gain = lyr.post_feedforward_layernorm.gain()
        next_in_gain = next_ln.gain()
        if any(
            g is None
            for g in (pre_ff_gain, pre_exp_gain, post_ff_gain, next_in_gain)
        ):
            return None
        from sglang_tpu.muse_megakernel.decode.b1_moe_b2_k2_kernel import (
            step_c_vecs_f32_layout,
        )

        raw_pre_cols = int(resolve_kn_weight(mlp, pre_w_key).shape[1])
        raw_post_cols = int(resolve_kn_weight(mlp, post_w_key).shape[1])
        pre_cols = (
            raw_pre_cols // 2
            if ((not replicated) and raw_pre_cols == 4096)
            else raw_pre_cols
        )
        post_cols = (
            raw_post_cols // 2
            if ((not replicated) and raw_post_cols == 8192)
            else raw_post_cols
        )
        layout = step_c_vecs_f32_layout(
            pre_cols=pre_cols,
            post_cols=post_cols,
            qkv_cols=int(resolve_kn_weight(next_attn, "_w7_wqkv_w8k").shape[1]),
            gate_cols=int(resolve_kn_weight(next_attn, "_w7_wgate_w8k").shape[1]),
        )
        parts = (
            lyr.self_attn._o_proj_scale,
            lyr.post_attention_residual_gate.alpha,
            lyr.post_attention_residual_gate.beta,
            pre_ff_gain,
            mlp._buffers[pre_s_key],
            pre_exp_gain,
            mlp._norm_2d(),
            mlp._buffers[post_s_key],
            post_ff_gain,
            lyr.post_feedforward_residual_gate.alpha,
            lyr.post_feedforward_residual_gate.beta,
            next_in_gain,
            next_attn._buffers["_w7_sqkv"],
            next_attn._buffers["_w7_sgate"],
        )
        vecs_1d = [t.detach().to(torch.float32).reshape(1, -1) for t in parts]
        for (nm, _, w), t in zip(layout, vecs_1d):
            if int(t.shape[1]) != int(w):
                return None
        return torch.cat(vecs_1d, dim=1).contiguous().clone()

    @staticmethod
    def _layer_step_c_scalars(
        lyr: MuseSparkDecoderLayer,
        next_ln: MuseSparkRMSNorm,
        next_attn: MuseSparkAttention,
    ) -> tuple:
        return (
            float(lyr.post_attention_layernorm.eps),
            float(lyr.pre_feedforward_layernorm.eps),
            bool(lyr.pre_feedforward_layernorm.scale_input),
            float(lyr.mlp.router_multiplier),
            float(lyr.mlp.pre_expert_norm.eps),
            bool(lyr.mlp.pre_expert_norm.scale_input),
            float(lyr.post_feedforward_layernorm.eps),
            bool(lyr.post_feedforward_layernorm.scale_input),
            float(next_ln.eps),
            bool(next_ln.scale_input),
            float(next_attn.norm_eps),
            float(next_attn.query_scale),
        )

    @staticmethod
    def _step_c_k2_scalar_cfg(
        lyr_a: MuseSparkDecoderLayer,
        next_ln_a: MuseSparkRMSNorm,
        next_attn_a: MuseSparkAttention,
        lyr_b: MuseSparkDecoderLayer,
        next_ln_b: MuseSparkRMSNorm,
        next_attn_b: MuseSparkAttention,
        *,
        final_norm_only_b: bool = False,
    ) -> Optional[tuple]:
        """Return baked 16-tuple of layer-pair static scalars if both layers share identical norm/router config."""
        shared_a = MuseSparkTextModel._layer_step_c_scalars(lyr_a, next_ln_a, next_attn_a)
        shared_b = MuseSparkTextModel._layer_step_c_scalars(lyr_b, next_ln_b, next_attn_b)
        if (shared_a[:8] != shared_b[:8]) if final_norm_only_b else (shared_a != shared_b):
            return None
        return (
            *shared_a,
            float(next_attn_a.attn.scaling),
            float(next_attn_a.norm_eps),
            float(next_attn_b.attn.scaling),
            float(next_attn_b.norm_eps),
        )

    @staticmethod
    def _step_c_kn_scalar_cfg(
        layers: list[MuseSparkDecoderLayer],
        next_lns: list[MuseSparkRMSNorm],
        next_attns: list[MuseSparkAttention],
        *,
        final_norm_only_last: bool = False,
    ) -> Optional[tuple]:
        """Return uniform 16-tuple of Step (c) K=N static scalars or None if layers diverge."""
        if not layers or not next_lns or not next_attns:
            return None
        check_layers = layers[:-1] if final_norm_only_last else layers
        if len(check_layers) != len(next_lns) or len(check_layers) != len(next_attns):
            return None
        shared0 = MuseSparkTextModel._layer_step_c_scalars(check_layers[0], next_lns[0], next_attns[0])
        swa_pair = None
        ful_pair = None
        k_v_scale = None
        for lyr, nln, na in zip(check_layers, next_lns, next_attns):
            if MuseSparkTextModel._layer_step_c_scalars(lyr, nln, na) != shared0:
                return None
            kv_sc = (
                float(getattr(na.attn, "k_scale_float", None) or 1.0),
                float(getattr(na.attn, "v_scale_float", None) or 1.0),
            )
            if k_v_scale is None:
                k_v_scale = kv_sc
            elif kv_sc != k_v_scale:
                return None
            sw_raw = getattr(na.attn, "sliding_window_size", None)
            is_swa = sw_raw is not None and sw_raw > 0
            pair = (float(na.attn.scaling), float(na.norm_eps))
            if is_swa:
                if swa_pair is None:
                    swa_pair = pair
                elif pair != swa_pair:
                    return None
            else:
                if ful_pair is None:
                    ful_pair = pair
                elif pair != ful_pair:
                    return None
        if final_norm_only_last:
            shared_last = MuseSparkTextModel._layer_step_c_scalars(layers[-1], next_lns[0], next_attns[0])
            if shared_last[:8] != shared0[:8]:
                return None
        if swa_pair is None:
            swa_pair = ful_pair
        if ful_pair is None:
            ful_pair = swa_pair
        return (*shared0, *swa_pair, *ful_pair)

    def _maybe_forward_step_c_k2(
        self,
        *,
        layer_idx: int,
        stream: torch.Tensor,
        carried_gated: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        cos_sin_step: Optional[torch.Tensor],
        n_tok: int,
        replicated: bool,
        pending_step_c_kv_writes: list,
    ) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """Run fused K=2 two-layer Step (c) superkernel for ``(layer_idx, layer_idx + 1)`` when eligible."""
        k2_flag = getattr(tpu_envs, "SGLANG_TPU_MUSE_DECODE_STEP_C_K2", None)
        step_c_flag = getattr(tpu_envs, "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL", None)
        fuse_l61_flag = getattr(tpu_envs, "SGLANG_TPU_MUSE_DECODE_FUSE_L61", None)
        is_fnorm_b = (
            layer_idx + 2 == self.end_layer
            and self.pp_group.is_last_rank
            and (fuse_l61_flag is not None and bool(fuse_l61_flag.get()))
        )
        if (
            k2_flag is None
            or not bool(k2_flag.get())
            or step_c_flag is None
            or not bool(step_c_flag.get())
            or carried_gated is None
            or (layer_idx + 2 >= self.end_layer and not is_fnorm_b)
            or layer_idx in self._capture_slots_by_layer
            or (layer_idx + 1) in self._capture_slots_by_layer
            or forward_batch is None
            or not forward_batch.forward_mode.is_decode()
        ):
            return None
        capture_mode = getattr(forward_batch, "capture_hidden_mode", CaptureHiddenMode.NULL)
        if capture_mode is not None and capture_mode.is_full():
            return None
        if replicated:
            if not bool(self.__dict__.get("_w20_step_c_k2_rep_b16_ready", False)) or n_tok not in (1, 2, 4, 8, 16, 32):
                return None
        else:
            if not bool(self.__dict__.get("_w20_step_c_k2_chip_ready", False)):
                return None

        lyr_a = self.layers[layer_idx]
        lyr_b = self.layers[layer_idx + 1]
        next_ln_a = lyr_b.input_layernorm
        next_attn_a = lyr_b.self_attn
        next_ln_b = (
            self.norm if is_fnorm_b else self.layers[layer_idx + 2].input_layernorm
        )
        next_attn_b = (
            next_attn_a if is_fnorm_b else self.layers[layer_idx + 2].self_attn
        )
        tp = _layer_tp_size(lyr_a.self_attn.o_proj)
        if tp not in (8, 16) or _layer_tp_size(lyr_b.self_attn.o_proj) != tp:
            return None
        if replicated and n_tok == 32 and tp != 16:
            return None
        eff_tok = 8 if (replicated and n_tok in (1, 2, 4)) else n_tok
        if not replicated:
            from sglang_tpu.muse_megakernel.decode.b1_moe_b2_k2_kernel import (
                _CHIP_B1_SUPPORTS_PRESTARTED_WO,
            )

            max_dec = _decode_max_tokens()
            allow_b384 = max_dec >= 384 and _CHIP_B1_SUPPORTS_PRESTARTED_WO
            allow_b512 = max_dec >= 512 and _CHIP_B1_SUPPORTS_PRESTARTED_WO
            allowed_chip_b = _chip_sharded_decode_batches(
                tp,
                allow_b384=allow_b384,
                allow_b512=allow_b512,
                has_small_tp8_b32=(tp == 8),
                superkernel=_CHIP_B1_SUPPORTS_PRESTARTED_WO,
                include_tp16_b128=_CHIP_B1_SUPPORTS_PRESTARTED_WO,
            )
            if n_tok not in allowed_chip_b:
                return None
        tp_epi_ok = tp == 8 or bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI.get())
        if not (
            tp_epi_ok
            and bool(lyr_a.__dict__.get("_w8_bridge_qkv_epi", False))
            and bool(lyr_b.__dict__.get("_w8_bridge_qkv_epi", False))
            and getattr(next_attn_a, "decode_attn_gate_fuse", False)
            and getattr(next_attn_b, "decode_attn_gate_fuse", False)
            and lyr_a._can_run_b1_moe_superkernel(
                n_tok, tp=tp, is_dec_step=True, replicated=replicated
            )
            and lyr_b._can_run_b1_moe_superkernel(
                n_tok, tp=tp, is_dec_step=True, replicated=replicated
            )
        ):
            return None

        vecs_key = "_w9_step_c_vecs_f32_rep" if replicated else "_w9_step_c_vecs_f32_chip"
        w_pre_key = "_w7_wpre_w8k" if replicated else "_w8_wpre_pair_w8k"
        w_post_key = "_w7_wpost_w8k" if replicated else "_w9_wpost_pair_w8k"
        mlp_a, mlp_b = lyr_a.mlp, lyr_b.mlp
        if (
            vecs_key not in lyr_a._buffers
            or vecs_key not in lyr_b._buffers
            or not has_kn_weight(mlp_a, w_pre_key)
            or not has_kn_weight(mlp_b, w_pre_key)
            or not has_kn_weight(mlp_a, w_post_key)
            or not has_kn_weight(mlp_b, w_post_key)
            or not has_kn_weight(next_attn_a, "_w7_wqkv_w8k")
            or not has_kn_weight(next_attn_a, "_w7_wgate_w8k")
            or not has_kn_weight(next_attn_b, "_w7_wqkv_w8k")
            or not has_kn_weight(next_attn_b, "_w7_wgate_w8k")
        ):
            return None

        has_rope_a = next_attn_a.rotary_emb is not None
        has_rope_b = (not is_fnorm_b) and (next_attn_b.rotary_emb is not None)
        if (has_rope_a or has_rope_b) and cos_sin_step is None:
            return None
        if not (
            _can_use_bridge_qkv_epi(eff_tok, next_attn_a, cos_sin_step, forward_batch)
            and (
                is_fnorm_b
                or _can_use_bridge_qkv_epi(eff_tok, next_attn_b, cos_sin_step, forward_batch)
            )
        ):
            return None

        scalar_cfg = self._step_c_k2_scalar_cfg(
            lyr_a,
            next_ln_a,
            next_attn_a,
            lyr_b,
            next_ln_b,
            next_attn_b,
            final_norm_only_b=is_fnorm_b,
        )
        if scalar_cfg is None:
            return None

        w_rtr_a = resolve_kn_weight(mlp_a, "_w7_wrouter_km")
        w_rtr_b = resolve_kn_weight(mlp_b, "_w7_wrouter_km")
        bf16_router = w_rtr_a.dtype == torch.bfloat16
        num_rep = int(mlp_a.__dict__.get("_fused_decode_num_replicas", 0))
        has_spec = bool(mlp_a.__dict__.get("_fused_decode_has_spec_slot", False))
        cost_mode = str(mlp_a.__dict__.get("_fused_decode_replica_cost_mode", "tiles"))
        blk_a = int(getattr(mlp_a, "_fused_decode_block", 512))
        blk_b = int(getattr(mlp_b, "_fused_decode_block", 512))
        fp_a = mlp_a._free_params_for_batch(eff_tok)
        fp_b = mlp_b._free_params_for_batch(eff_tok)
        if (
            (w_rtr_b.dtype == torch.bfloat16) != bf16_router
            or int(mlp_b.__dict__.get("_fused_decode_num_replicas", 0)) != num_rep
            or bool(mlp_b.__dict__.get("_fused_decode_has_spec_slot", False)) != has_spec
            or str(mlp_b.__dict__.get("_fused_decode_replica_cost_mode", "tiles")) != cost_mode
            or blk_a != blk_b
            or (fp_a is None) != (fp_b is None)
        ):
            return None

        allow_lb_k2 = None if replicated else (eff_tok >= 128)
        ctx_a = lyr_a._resolve_step_c_rpa_context(
            next_attn_a, forward_batch, n_tok=eff_tok, tp=tp, allow_large_b=allow_lb_k2
        )
        ctx_b = (
            ctx_a
            if is_fnorm_b
            else lyr_b._resolve_step_c_rpa_context(
                next_attn_b, forward_batch, n_tok=eff_tok, tp=tp, allow_large_b=allow_lb_k2
            )
        )
        if ctx_a is None or ctx_b is None:
            return None
        if (
            ctx_a["dense2"] != ctx_b["dense2"]
            or ctx_a["bd4"] != ctx_b["bd4"]
            or (ctx_a["kv_layer_idx"] is None) != (ctx_b["kv_layer_idx"] is None)
        ):
            return None
        use_tp2_wo = (
            (not replicated)
            and tp in (8, 16)
            and (n_tok >= 256)
            and ((n_tok // (tp // 2)) % 16 == 0)
            and has_kn_weight(lyr_a.self_attn, "_w9_wo_tp2_w8k")
            and has_kn_weight(lyr_b.self_attn, "_w9_wo_tp2_w8k")
        )

        def _lay_tensors(lyr_obj, mlp_obj, next_attn_obj, ctx_obj):
            ex = mlp_obj.experts
            has_sh = has_kn_weight(mlp_obj, "_decode_fp4_w1")
            w1_t = resolve_kn_weight(mlp_obj, "_decode_fp4_w1") if has_sh else resolve_kn_weight(ex, "w13_weight")
            s1_t = resolve_kn_weight(mlp_obj, "_decode_fp4_s1") if has_sh else resolve_kn_weight(ex, "w13_weight_scale")
            w2_t = resolve_kn_weight(mlp_obj, "_decode_fp4_w2") if has_sh else resolve_kn_weight(ex, "w2_weight")
            s2_t = resolve_kn_weight(mlp_obj, "_decode_fp4_s2") if has_sh else resolve_kn_weight(ex, "w2_weight_scale")
            wo_t = (
                resolve_kn_weight(lyr_obj.self_attn, "_w9_wo_tp2_w8k")
                if use_tp2_wo
                else resolve_kn_weight(lyr_obj.self_attn, "_o_proj_w8k")
            )
            return (
                wo_t,
                resolve_kn_weight(mlp_obj, w_pre_key),
                resolve_kn_weight(mlp_obj, "_w7_wrouter_km"),
                mlp_obj._bias_2d(),
                w1_t,
                s1_t,
                w2_t,
                s2_t,
                resolve_kn_weight(mlp_obj, w_post_key),
                resolve_kn_weight(next_attn_obj, "_w7_wqkv_w8k"),
                resolve_kn_weight(next_attn_obj, "_w7_wgate_w8k"),
                lyr_obj._buffers[vecs_key],
                ctx_obj["kv_cache"],
            )

        lay_a_t = _lay_tensors(lyr_a, mlp_a, next_attn_a, ctx_a)
        lay_b_t = _lay_tensors(lyr_b, mlp_b, next_attn_b, ctx_b)
        if any(
            ta is None or tb is None or ta.shape != tb.shape or ta.dtype != tb.dtype
            for ta, tb in zip(lay_a_t[:-1], lay_b_t[:-1])
        ):
            return None
        if num_rep > 0:
            rep_a_t = (
                resolve_kn_weight(mlp_a, "_fused_decode_rep_w1"),
                resolve_kn_weight(mlp_a, "_fused_decode_rep_s1"),
                resolve_kn_weight(mlp_a, "_fused_decode_rep_w2"),
                resolve_kn_weight(mlp_a, "_fused_decode_rep_s2"),
                resolve_kn_weight(mlp_a, "_fused_decode_replica_meta"),
            )
            rep_b_t = (
                resolve_kn_weight(mlp_b, "_fused_decode_rep_w1"),
                resolve_kn_weight(mlp_b, "_fused_decode_rep_s1"),
                resolve_kn_weight(mlp_b, "_fused_decode_rep_w2"),
                resolve_kn_weight(mlp_b, "_fused_decode_rep_s2"),
                resolve_kn_weight(mlp_b, "_fused_decode_replica_meta"),
            )
            if any(
                ta is None or tb is None or ta.shape != tb.shape or ta.dtype != tb.dtype
                for ta, tb in zip(rep_a_t, rep_b_t)
            ):
                return None
            rep_tail = (*rep_a_t, *rep_b_t)
        else:
            rep_tail = ()

        has_lidx = ctx_a["kv_layer_idx"] is not None
        has_pg_b = ctx_b["page_indices"] is not ctx_a["page_indices"]
        has_dist_b = ctx_b["distribution"] is not ctx_a["distribution"]
        ksum_a = ctx_a.get("k_summary")
        ksum_b = None if is_fnorm_b else ctx_b.get("k_summary")
        has_qa = ksum_a is not None
        has_qb = ksum_b is not None

        from sglang_tpu.muse_megakernel.decode.b1_moe_ops import (
            get_b1_moe_b2_rpad_k2_chip_sharded_op,
            get_b1_moe_b2_rpad_k2_replicated_b16_op,
        )

        fp4_scale = _decode_pre_exp_fp4_scale()
        op_fn = (
            get_b1_moe_b2_rpad_k2_replicated_b16_op
            if replicated
            else get_b1_moe_b2_rpad_k2_chip_sharded_op
        )
        op_k2 = op_fn(
            tp,
            bf16_router=bf16_router,
            num_replicas=num_rep,
            has_spec_slot=has_spec,
            replica_cost_mode=cost_mode,
            has_rope_a=has_rope_a,
            has_rope_b=has_rope_b,
            has_page_indices_b=has_pg_b,
            has_distribution_b=has_dist_b,
            has_free_params=(fp_a is not None),
            has_layer_idx=has_lidx,
            has_k_summary_a=has_qa,
            has_k_summary_b=has_qb,
            kv_pack_dense2=ctx_a["dense2"],
            kv_pack_bd4=ctx_a["bd4"],
            **({"allow_large_b": allow_lb_k2} if allow_lb_k2 is not None else {}),
            rpa_mode_str_a=ctx_a["rpa_mode_str"],
            rpa_mode_str_b=ctx_b["rpa_mode_str"],
            rpa_sliding_window_a=ctx_a["sw"],
            rpa_sliding_window_b=(None if is_fnorm_b else ctx_b["sw"]),
            scalar_cfg=scalar_cfg,
            **(
                {"pre_exp_fp4_act_scale": fp4_scale}
                if (not replicated and fp4_scale > 0.0)
                else {}
            ),
            **(
                {
                    "final_norm_only_b": True,
                    "final_eps_b": float(self.norm.eps),
                    "final_scale_input_b": bool(self.norm.scale_input),
                }
                if is_fnorm_b
                else {}
            ),
        )

        cs_tail = (cos_sin_step,) if (has_rope_a or has_rope_b) else ()
        pg_b_tail = (ctx_b["page_indices"],) if has_pg_b else ()
        dist_b_tail = (ctx_b["distribution"],) if has_dist_b else ()
        spec_tail = (
            (
                resolve_kn_weight(mlp_a, "_fused_decode_spec_slot"),
                resolve_kn_weight(mlp_b, "_fused_decode_spec_slot"),
            )
            if has_spec
            else ()
        )
        fp_tail = (fp_a, fp_b) if fp_a is not None else ()
        lidx_tail = (ctx_a["kv_layer_idx"], ctx_b["kv_layer_idx"]) if has_lidx else ()
        ksum_tail = (*((ksum_a,) if has_qa else ()), *((ksum_b,) if has_qb else ()))

        k2_res = op_k2(
            mlp_a._fused_decode_rank,
            stream,
            carried_gated,
            ctx_a["kv_lens"],
            ctx_a["page_indices"],
            ctx_a["cu_q_lens"],
            ctx_a["cu_kv_lens"],
            ctx_a["distribution"],
            *lay_a_t,
            *lay_b_t,
            *cs_tail,
            *pg_b_tail,
            *dist_b_tail,
            *rep_tail,
            *spec_tail,
            *fp_tail,
            *lidx_tail,
            *ksum_tail,
            float(getattr(next_attn_a.attn, "k_scale_float", None) or 1.0),
            float(getattr(next_attn_a.attn, "v_scale_float", None) or 1.0),
            float(getattr(next_attn_b.attn, "k_scale_float", None) or 1.0),
            float(getattr(next_attn_b.attn, "v_scale_float", None) or 1.0),
        )
        if is_fnorm_b:
            final_hidden_b, kv_merged_a = k2_res
            MuseSparkDecoderLayer._enqueue_or_write_step_c_kv(
                ctx_a, kv_merged_a, next_attn_a, pending_step_c_kv_writes
            )
            return final_hidden_b, None
        next_stream, next_gated, kv_merged_a, kv_merged_b = k2_res
        MuseSparkDecoderLayer._enqueue_or_write_step_c_kv(
            ctx_a, kv_merged_a, next_attn_a, pending_step_c_kv_writes
        )
        MuseSparkDecoderLayer._enqueue_or_write_step_c_kv(
            ctx_b, kv_merged_b, next_attn_b, pending_step_c_kv_writes
        )
        return next_stream, next_gated

    def _resolve_step_c_kn_plan(
        self,
        *,
        layer_idx: int,
        forward_batch: ForwardBatch,
        cos_sin_step: Optional[torch.Tensor],
        n_tok: int,
        fused_lm_head_ctx: Optional[dict] = None,
        require_l0_first: bool = False,
    ) -> Optional[dict]:
        """Validate Step (c) K=N preconditions and resolve RPA contexts before running embed/kn."""
        kn_flag = getattr(tpu_envs, "SGLANG_TPU_MUSE_DECODE_STEP_C_KN", None)
        step_c_flag = getattr(tpu_envs, "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL", None)
        kn_state = self.__dict__.get("_w75_step_c_kn_state")
        if (
            kn_flag is None
            or not bool(kn_flag.get())
            or step_c_flag is None
            or not bool(step_c_flag.get())
            or not bool(self.__dict__.get("_w75_step_c_kn_ready", False))
            or kn_state is None
            or layer_idx != kn_state["start_layer"]
            or self._capture_slots_by_layer
            or forward_batch is None
            or not forward_batch.forward_mode.is_decode()
        ):
            return None
        l0_first = bool(kn_state.get("l0_attn_first", False))
        if l0_first != bool(require_l0_first):
            return None
        capture_mode = getattr(forward_batch, "capture_hidden_mode", CaptureHiddenMode.NULL)
        if capture_mode is not None and capture_mode.is_full():
            return None
        try:
            from sglang.srt.server_args import get_global_server_args

            sargs = get_global_server_args()
            if sargs is not None and getattr(sargs, "disaggregation_mode", "null") != "null":
                disagg_backend = str(
                    getattr(sargs, "disaggregation_transfer_backend", "") or ""
                ).lower()
                pp_ws = int(getattr(self.pp_group, "world_size", 1))
                raiden_pipe_flag = getattr(
                    tpu_envs, "SGLANG_RAIDEN_PIPELINE_TRANSFER", None
                )
                raiden_pipe_on = bool(
                    raiden_pipe_flag is not None and raiden_pipe_flag.get()
                )
                if disagg_backend != "raiden" or pp_ws > 1 or raiden_pipe_on:
                    return None
        except Exception:
            pass

        tp = kn_state["tp"]
        from sglang_tpu.muse_megakernel.decode.b1_moe_b2_k2_kernel import (
            _CHIP_B1_SUPPORTS_PRESTARTED_WO,
        )

        max_dec = _decode_max_tokens()
        allow_b384 = max_dec >= 384 and _CHIP_B1_SUPPORTS_PRESTARTED_WO
        allow_b512 = max_dec >= 512 and _CHIP_B1_SUPPORTS_PRESTARTED_WO
        allowed_chip_b = _chip_sharded_decode_batches(
            tp,
            allow_b384=allow_b384,
            allow_b512=allow_b512,
            has_small_tp8_b32=(tp == 8),
            superkernel=_CHIP_B1_SUPPORTS_PRESTARTED_WO,
            include_tp16_b128=_CHIP_B1_SUPPORTS_PRESTARTED_WO,
        )
        if n_tok not in allowed_chip_b:
            return None
        if not (tp == 8 or bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI.get())):
            return None

        use_tp2_wo = (
            tp in (8, 16)
            and (n_tok >= 256)
            and ((n_tok // (tp // 2)) % 16 == 0)
        )
        wo_stack = kn_state["wo_tp2_stack"] if use_tp2_wo else kn_state["wo_stack"]
        if wo_stack is None:
            return None

        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang_tpu.decode_qkv_epilogue_tpu import _resolve_decode_attn_backend
        from sglang_tpu.kv_pool import TpuLayerMajorMHATokenToKVPool

        backend = _resolve_decode_attn_backend(forward_batch)
        pool = getattr(backend, "token_to_kv_pool", None) if backend is not None else None

        def _pool_kv_bundle(p_obj):
            flat = getattr(p_obj, "kv_layer_flat", None)
            if flat is not None:
                return flat.reshape(
                    int(p_obj.layer_num), int(p_obj.num_blocks), *flat.shape[1:]
                )
            return p_obj.kv_layer_bundle

        if isinstance(pool, SWAKVPool):
            swa_pool = pool.swa_kv_pool
            ful_pool = pool.full_kv_pool
            if not (
                isinstance(swa_pool, TpuLayerMajorMHATokenToKVPool)
                and isinstance(ful_pool, TpuLayerMajorMHATokenToKVPool)
            ):
                return None
            kv_swa_bundle = _pool_kv_bundle(swa_pool)
            kv_full_bundle = _pool_kv_bundle(ful_pool)
            swa_start = int(swa_pool.start_layer)
            ful_start = int(ful_pool.start_layer)
        elif isinstance(pool, TpuLayerMajorMHATokenToKVPool):
            swa_pool = ful_pool = pool
            kv_swa_bundle = kv_full_bundle = _pool_kv_bundle(pool)
            swa_start = ful_start = int(pool.start_layer)
        else:
            return None

        kn_k = kn_state["k_layers"]
        kn_start = kn_state["start_layer"]
        is_fn_last = bool(kn_state.get("final_norm_only_last", False))
        n_kv = (kn_k - 1) if is_fn_last else kn_k
        allow_lb = n_tok >= 128
        ctxs: list[dict] = []
        next_attns: list[MuseSparkAttention] = []
        actual_meta_rows: list[tuple[int, int, int, int]] = []
        swa_ctx0 = None
        ful_ctx0 = None
        has_rope_any = bool(kn_state["has_rope_any"])
        if has_rope_any and cos_sin_step is None:
            return None

        def _append_attn_ctx(holder_lyr: MuseSparkDecoderLayer, attn_mod: MuseSparkAttention) -> bool:
            nonlocal swa_ctx0, ful_ctx0
            if not (
                getattr(attn_mod, "decode_attn_gate_fuse", False)
                and _can_use_bridge_qkv_epi(n_tok, attn_mod, cos_sin_step, forward_batch)
            ):
                return False
            ctx_i = holder_lyr._resolve_step_c_rpa_context(
                attn_mod, forward_batch, n_tok=n_tok, tp=tp, allow_large_b=allow_lb
            )
            if ctx_i is None:
                return False
            if ctxs and (
                ctx_i["dense2"] != ctxs[0]["dense2"] or ctx_i["bd4"] != ctxs[0]["bd4"]
            ):
                return False
            is_swa_i = ctx_i["sw"] is not None
            if isinstance(pool, SWAKVPool):
                sub_lid, map_swa = pool.layers_mapping[attn_mod.attn.layer_id]
                if bool(map_swa) != is_swa_i:
                    return False
                kv_lid = int(sub_lid - (swa_start if is_swa_i else ful_start))
            else:
                kv_lid = int(attn_mod.attn.layer_id - swa_start)
            if is_swa_i:
                if swa_ctx0 is None:
                    swa_ctx0 = ctx_i
                elif (
                    ctx_i["page_indices"] is not swa_ctx0["page_indices"]
                    or ctx_i["distribution"] is not swa_ctx0["distribution"]
                    or ctx_i["rpa_mode_str"] != swa_ctx0["rpa_mode_str"]
                    or ctx_i["sw"] != swa_ctx0["sw"]
                ):
                    return False
            else:
                if ful_ctx0 is None:
                    ful_ctx0 = ctx_i
                elif (
                    ctx_i["page_indices"] is not ful_ctx0["page_indices"]
                    or ctx_i["distribution"] is not ful_ctx0["distribution"]
                    or ctx_i["rpa_mode_str"] != ful_ctx0["rpa_mode_str"]
                    or (ctx_i.get("k_summary") is not None)
                    != (ful_ctx0.get("k_summary") is not None)
                ):
                    return False
            is_full_i = 0 if is_swa_i else 1
            actual_meta_rows.append(
                (
                    is_full_i,
                    kv_lid,
                    kv_lid if is_full_i else 0,
                    1 if attn_mod.rotary_emb is not None else 0,
                )
            )
            ctxs.append(ctx_i)
            next_attns.append(attn_mod)
            return True

        if l0_first:
            l0_lyr = self.layers[kn_start]
            if not (
                bool(l0_lyr.__dict__.get("_w8_bridge_qkv_epi", False))
                and _append_attn_ctx(l0_lyr, l0_lyr.self_attn)
                and swa_ctx0 is not None
            ):
                return None

        for i in range(n_kv):
            lyr_i = self.layers[kn_start + i]
            na_i = self.layers[kn_start + i + 1].self_attn
            if not (
                bool(lyr_i.__dict__.get("_w8_bridge_qkv_epi", False))
                and lyr_i._can_run_b1_moe_superkernel(
                    n_tok, tp=tp, is_dec_step=True, replicated=False
                )
                and _append_attn_ctx(lyr_i, na_i)
            ):
                return None

        if is_fn_last:
            lyr_last = self.layers[kn_start + kn_k - 1]
            if not (
                bool(lyr_last.__dict__.get("_w8_bridge_qkv_epi", False))
                and lyr_last._can_run_b1_moe_superkernel(
                    n_tok, tp=tp, is_dec_step=True, replicated=False
                )
            ):
                return None
        if tuple(actual_meta_rows) != kn_state["expected_meta_rows"]:
            return None

        fp_stack = None
        if kn_state["has_free_params"]:
            fp_stacks_by_b = kn_state.get("fp_stacks_by_b")
            fp_stack = fp_stacks_by_b.get(n_tok) if fp_stacks_by_b is not None else None
            if fp_stack is None:
                fp_list = [
                    self.layers[kn_start + i].mlp._free_params_for_batch(n_tok)
                    for i in range(kn_k)
                ]
                if all(fp is not None for fp in fp_list):
                    fp_stack = torch.stack(
                        [fp.reshape(4).float() for fp in fp_list], dim=0
                    ).contiguous()
                elif any(fp is not None for fp in fp_list):
                    return None

        ref_swa = swa_ctx0 if swa_ctx0 is not None else ful_ctx0
        ref_ful = ful_ctx0 if ful_ctx0 is not None else swa_ctx0
        assert ref_swa is not None and ref_ful is not None
        if (
            ref_swa["rpa_mode_str"] != kn_state["rm_swa"]
            or ref_ful["rpa_mode_str"] not in kn_state["rm_ful_opts"]
        ):
            return None
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import get_shared_group_size

        for _ctx in (ref_swa, ref_ful):
            _sh_req = get_shared_group_size(_ctx["rpa_mode_str"])
            if int(_ctx["distribution"].shape[0]) > 3 and _sh_req > 0 and (n_tok % _sh_req) != 0:
                return None

        k_sum_bundle = None
        if ful_ctx0 is not None and ful_ctx0.get("k_summary") is not None:
            ks_flat = getattr(ful_pool, "quest_k_summary_flat", None)
            if ks_flat is not None:
                k_sum_bundle = ks_flat.reshape(
                    int(ful_pool.layer_num), int(ful_pool.num_blocks), *ks_flat.shape[1:]
                )
            else:
                k_sum_bundle = getattr(ful_pool, "quest_k_summary_bundle", None)
            if k_sum_bundle is None:
                return None

        lmh_cfg: Optional[tuple] = None
        lmh_tail: tuple = ()
        if (
            fused_lm_head_ctx is not None
            and is_fn_last
            and int(fused_lm_head_ctx["world_size"]) == tp
        ):
            pps_ful_kn = int(ref_ful["page_indices"].shape[0]) // max(
                1, int(ctxs[0]["kv_lens"].shape[0])
            )
            is_sh_ful_kn = int(ref_ful["distribution"].shape[0]) > 3
            sh_grp_ful_kn = (
                get_shared_group_size(ref_ful["rpa_mode_str"])
                if is_sh_ful_kn
                else 0
            )
            hoist_2s_kn = False
            if tp == 8 and n_tok == 128 and is_sh_ful_kn:
                from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
                    default_sparse_decode_config,
                )

                kv_pack_dense2_kn = bool(ctxs[0]["dense2"]) and (
                    not bool(ctxs[0]["bd4"])
                )
                sh_grp_swa_kn = (
                    get_shared_group_size(ref_swa["rpa_mode_str"])
                    if int(ref_swa["distribution"].shape[0]) > 3
                    else 0
                )
                ful_toks_kn = set(
                    ref_ful["rpa_mode_str"]
                    .strip()
                    .lower()
                    .replace(",", "_")
                    .replace("-", "_")
                    .split("_")
                )
                sh_fp8_ful_kn = "shfp8" in ful_toks_kn
                w1_st_kn = kn_state.get("w1_stack")
                s1_st_kn = kn_state.get("s1_stack")
                sb_kn = (
                    (int(w1_st_kn.shape[2]) // max(1, int(s1_st_kn.shape[2])))
                    if (w1_st_kn is not None and s1_st_kn is not None)
                    else 512
                )
                lhs_fp8_kn = bool(
                    getattr(
                        default_sparse_decode_config(n_tok, tp, sb_kn),
                        "lhs_fp8",
                        False,
                    )
                )
                hoist_2s_kn = bool(
                    kv_pack_dense2_kn
                    and sh_grp_swa_kn == 0
                    and pps_ful_kn > 5
                    and sh_grp_ful_kn in (64, 128)
                    and (lhs_fp8_kn or (sh_grp_ful_kn == 64 and sh_fp8_ful_kn))
                )
            lmh_tn = _select_kn_fused_lm_head_tn(
                tp=tp,
                n_tok=n_tok,
                pps_ful=pps_ful_kn,
                is_shared_ful=is_sh_ful_kn,
                hoist_2s_en=hoist_2s_kn,
                sh_grp_ful=sh_grp_ful_kn,
            )
            if lmh_tn is not None:
                lmh_cfg = (
                    int(fused_lm_head_ctx["local_width"]),
                    int(fused_lm_head_ctx["org_vocab_size"]),
                    int(fused_lm_head_ctx["global_vocab_size"]),
                    int(fused_lm_head_ctx["org_vocab_padded_count"]),
                    float(fused_lm_head_ctx["logit_scale"]),
                    int(lmh_tn),
                    True,
                )
                lmh_tail = (fused_lm_head_ctx["w8k"], fused_lm_head_ctx["scale"])

        base_num_rep = int(kn_state["num_replicas"])
        r0_min_tok = _step_c_kn_r0_min_tokens(tp)
        eff_num_replicas = (
            0
            if (base_num_rep > 0 and r0_min_tok > 0 and int(n_tok) >= r0_min_tok)
            else base_num_rep
        )

        return dict(
            kn_state=kn_state,
            tp=tp,
            kn_k=kn_k,
            num_replicas=eff_num_replicas,
            is_fn_last=is_fn_last,
            l0_first=l0_first,
            allow_lb=allow_lb,
            wo_stack=wo_stack,
            kv_swa_bundle=kv_swa_bundle,
            kv_full_bundle=kv_full_bundle,
            ctxs=ctxs,
            next_attns=next_attns,
            ref_swa=ref_swa,
            ref_ful=ref_ful,
            fp_stack=fp_stack,
            k_sum_bundle=k_sum_bundle,
            lmh_cfg=lmh_cfg,
            lmh_tail=lmh_tail,
        )

    def _execute_step_c_kn_plan(
        self,
        plan: dict,
        *,
        stream: torch.Tensor,
        carried_gated: Optional[torch.Tensor],
        cos_sin_step: Optional[torch.Tensor],
        pending_step_c_kv_writes: list,
    ) -> Tuple[torch.Tensor | _FusedGreedyLogits, Optional[torch.Tensor], int]:
        """Execute a resolved Step (c) K=N plan (`l0_attn_first` or standard)."""
        from sglang_tpu.muse_megakernel.decode.b1_moe_ops import (
            get_b1_moe_b2_rpad_kn_chip_sharded_op,
        )

        kn_state = plan["kn_state"]
        is_fn_last = plan["is_fn_last"]
        l0_first = plan["l0_first"]
        ref_swa = plan["ref_swa"]
        ref_ful = plan["ref_ful"]
        fp_stack = plan["fp_stack"]
        k_sum_bundle = plan["k_sum_bundle"]
        ctxs = plan["ctxs"]
        next_attns = plan["next_attns"]
        lmh_cfg = plan["lmh_cfg"]
        lmh_tail = plan["lmh_tail"]

        fp4_scale = _decode_pre_exp_fp4_scale()
        eff_num_replicas = int(plan.get("num_replicas", kn_state["num_replicas"]))
        op_kn = get_b1_moe_b2_rpad_kn_chip_sharded_op(
            plan["tp"],
            bf16_router=kn_state["bf16_router"],
            num_replicas=eff_num_replicas,
            has_spec_slot=kn_state["has_spec_slot"],
            replica_cost_mode=kn_state["replica_cost_mode"],
            swa_has_rope=kn_state["swa_has_rope"],
            ful_has_rope=kn_state["ful_has_rope"],
            has_free_params=(fp_stack is not None),
            has_k_summary=(k_sum_bundle is not None),
            kv_pack_dense2=bool(ctxs[0]["dense2"]),
            kv_pack_bd4=bool(ctxs[0]["bd4"]),
            allow_large_b=plan["allow_lb"],
            rpa_mode_str_swa=ref_swa["rpa_mode_str"],
            rpa_mode_str_ful=ref_ful["rpa_mode_str"],
            rpa_sliding_window_swa=kn_state["sw_swa"],
            scalar_cfg=kn_state["scalar_cfg"],
            **({"pre_exp_fp4_act_scale": fp4_scale} if fp4_scale > 0.0 else {}),
            **(
                {
                    "final_norm_only_last": True,
                    "final_eps": kn_state["final_eps"],
                    "final_scale_input": kn_state["final_scale_input"],
                }
                if is_fn_last
                else {}
            ),
            **({"lm_head_argmax_cfg": lmh_cfg} if lmh_cfg is not None else {}),
            **({"l0_attn_first": True} if l0_first else {}),
        )

        gated_head = () if l0_first else (carried_gated,)
        cs_tail = (cos_sin_step,) if bool(kn_state["has_rope_any"]) else ()
        rep_tail = kn_state["rep_tail"] if eff_num_replicas > 0 else ()
        spec_tail = (kn_state["spec_slot_stack"],) if kn_state["has_spec_slot"] else ()
        fp_tail = (fp_stack,) if fp_stack is not None else ()
        ksum_tail = (k_sum_bundle,) if k_sum_bundle is not None else ()
        op_out = op_kn(
            kn_state["rank"],
            stream,
            *gated_head,
            kn_state["layer_meta_i32"],
            ctxs[0]["kv_lens"],
            ref_swa["page_indices"],
            ref_ful["page_indices"],
            ctxs[0]["cu_q_lens"],
            ctxs[0]["cu_kv_lens"],
            ref_swa["distribution"],
            ref_ful["distribution"],
            plan["wo_stack"],
            kn_state["w_pre_stack"],
            kn_state["w_rtr_stack"],
            kn_state["w1_stack"],
            kn_state["s1_stack"],
            kn_state["w2_stack"],
            kn_state["s2_stack"],
            kn_state["w_post_stack"],
            kn_state["w_qkv_stack"],
            kn_state["w_gate_stack"],
            kn_state["vecs_stack"],
            plan["kv_swa_bundle"],
            plan["kv_full_bundle"],
            *cs_tail,
            *rep_tail,
            *spec_tail,
            *fp_tail,
            *ksum_tail,
            *lmh_tail,
            kn_state["k_scale"],
            kn_state["v_scale"],
        )
        if lmh_cfg is not None:
            top_logits, top_ids, kv_merged_stack = op_out
            next_stream: torch.Tensor | _FusedGreedyLogits = _FusedGreedyLogits(
                top_logits, top_ids
            )
            next_gated = None
        elif is_fn_last:
            next_stream, kv_merged_stack = op_out
            next_gated = None
        else:
            next_stream, next_gated, kv_merged_stack = op_out
        for i, (ctx_i, na_i) in enumerate(zip(ctxs, next_attns)):
            MuseSparkDecoderLayer._enqueue_or_write_step_c_kv(
                ctx_i,
                kv_merged_stack,
                na_i,
                pending_step_c_kv_writes,
                stack_layer_idx=i,
            )
        return next_stream, next_gated, plan["kn_k"]

    def _maybe_forward_step_c_kn(
        self,
        *,
        layer_idx: int,
        stream: torch.Tensor,
        carried_gated: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        cos_sin_step: Optional[torch.Tensor],
        n_tok: int,
        pending_step_c_kv_writes: list,
        fused_lm_head_ctx: Optional[dict] = None,
    ) -> Optional[Tuple[torch.Tensor | _FusedGreedyLogits, Optional[torch.Tensor], int]]:
        """Run fused K=N ``@pl.loop(0, K)`` Step (c) superkernel when LayerMajor KV pool is active."""
        if carried_gated is None:
            return None
        plan = self._resolve_step_c_kn_plan(
            layer_idx=layer_idx,
            forward_batch=forward_batch,
            cos_sin_step=cos_sin_step,
            n_tok=n_tok,
            fused_lm_head_ctx=fused_lm_head_ctx,
            require_l0_first=False,
        )
        if plan is None:
            return None
        return self._execute_step_c_kn_plan(
            plan,
            stream=stream,
            carried_gated=carried_gated,
            cos_sin_step=cos_sin_step,
            pending_step_c_kv_writes=pending_step_c_kv_writes,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        fused_lm_head_ctx: Optional[dict] = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor] | PPProxyTensors | _FusedGreedyLogits:
        n_tok_in = input_ids.shape[0] if input_embeds is None else input_embeds.shape[0]
        prefill_handles_in = (
            self.prefill_kernels is not None
            and self.prefill_kernels.handles(
                forward_batch, n_tok_in, capturing=bool(self.layers_to_capture)
            )
        )
        col_bridges_mode = self.__dict__.get("_decode_col_bridges", 0)
        pallas_emb_tp = int(self.__dict__.get("_w8_pallas_embed_tp", 0))
        is_dec_or_verify = forward_batch is not None and (
            forward_batch.forward_mode.is_decode()
            or (
                forward_batch.forward_mode.is_target_verify()
                and bool(_env_get("SGLANG_TPU_MUSE_VERIFY_BRIDGE_LIFT", False))
            )
        )
        max_emb_tok = 512 if (pallas_emb_tp in (8, 16) and _decode_max_tokens() >= 512) else 384
        can_pallas_embed = (
            pallas_emb_tp in (8, 16)
            and bool(self.__dict__.get("_w8_pallas_embed_enabled", False))
            and self.pp_group.is_first_rank
            and self.pp_group.is_last_rank
            and input_embeds is None
            and not prefill_handles_in
            and is_dec_or_verify
            and (n_tok_in == 8 or (16 <= n_tok_in <= max_emb_tok and n_tok_in % 16 == 0))
        )
        br_max_tok = _decode_bridge_max_tokens()
        explicit_br_cap = int(_env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS", 0) or 0)
        chip_br_max_tok = (
            br_max_tok
            if explicit_br_cap > 0
            else max(br_max_tok, _decode_max_tokens())
        )
        chip_sh_tp = int(self.__dict__.get("_w9_chip_sharded_tp", 8))
        chip_sh_batches = self.__dict__.get("_w9_chip_sharded_batches", ())
        use_chip_sharded_relay = (
            bool(self.__dict__.get("_w9_chip_sharded_bridges", False))
            and bool(self.__dict__.get("_w9_all_layers_chip_sharded_ready", False))
            and chip_sh_tp in (8, 16)
            and self.pp_group.is_first_rank
            and self.pp_group.is_last_rank
            and not prefill_handles_in
            and is_dec_or_verify
            and isinstance(col_bridges_mode, int)
            and col_bridges_mode in (3, 5)
            and n_tok_in <= chip_br_max_tok
            and n_tok_in in chip_sh_batches
            and (self.end_layer - 1) not in self._capture_slots_by_layer
            and (
                not bool(_env_get("SGLANG_TPU_MUSE_MK_M2M", False))
                or bool(self.__dict__.get("_w9_m2m_supports_chip_sh", False))
            )
            and int(os.environ.get("WORLD_SIZE", str(chip_sh_tp))) == chip_sh_tp
        )
        tok_sh_batches = self.__dict__.get("_w8_tok_sharded_batches", (64, 128))
        use_tok_sharded_relay = (
            not use_chip_sharded_relay
            and bool(self.__dict__.get("_w8_tok_sharded_bridges", False))
            and bool(self.__dict__.get("_w8_all_layers_tok_sharded_ready", False))
            and self.pp_group.is_first_rank
            and self.pp_group.is_last_rank
            and not prefill_handles_in
            and is_dec_or_verify
            and isinstance(col_bridges_mode, int)
            and col_bridges_mode in (3, 5)
            and n_tok_in <= br_max_tok
            and n_tok_in in tok_sh_batches
            and (self.end_layer - 1) not in self._capture_slots_by_layer
        )
        if can_pallas_embed or use_tok_sharded_relay or use_chip_sharded_relay:
            from sglang.srt.runtime_context import get_forward

            if getattr(get_forward(), "sp_active", False):
                can_pallas_embed = False
                use_tok_sharded_relay = False
                use_chip_sharded_relay = False

        carried_attn_input: Optional[torch.Tensor] = None
        carried_gated: Optional[torch.Tensor] = None
        cos_sin_step: Optional[torch.Tensor] = None
        kn_l0_plan: Optional[dict] = None
        pending_step_c_kv_writes: list = []
        if (
            can_pallas_embed
            and self.pp_group.is_first_rank
            and forward_batch is not None
            and forward_batch.forward_mode != ForwardMode.EXTEND
            and getattr(self.rotary_emb, "cos_sin_pairs", None) is not None
        ):
            first_rope_attn = None
            for i in range(self.start_layer, self.end_layer):
                sa = getattr(self.layers[i], "self_attn", None)
                if (
                    sa is not None
                    and getattr(sa, "decode_qkv_epilogue", False)
                    and getattr(sa, "rotary_emb", None) is not None
                ):
                    first_rope_attn = sa
                    break
            if first_rope_attn is not None and can_use_muse_decode_rope_step(
                n_tok_in,
                self.rotary_emb,
                first_rope_attn.attn,
                forward_batch,
            ):
                cos_sin_step = get_decode_rope_step_op()(
                    positions.to(torch.int32), self.rotary_emb.cos_sin_pairs
                )
        if self.pp_group.is_first_rank:
            if (
                input_embeds is None
                and self.prefill_kernels is not None
                and getattr(self.prefill_kernels, "sp_entry", False)
                and prefill_handles_in
            ):
                stream = self.prefill_kernels.embed_stream(self, input_ids)
            elif (
                use_chip_sharded_relay
                and can_pallas_embed
                and pallas_emb_tp == chip_sh_tp
                and chip_sh_tp in (8, 16)
                and n_tok_in >= (32 if chip_sh_tp == 8 else 64)
            ):
                if (
                    isinstance(col_bridges_mode, int)
                    and col_bridges_mode in (3, 5)
                    and self.__dict__.get("_w75_step_c_kn_ready", False)
                    and (
                        self.prefill_kernels is None
                        or not self.prefill_kernels.handles(
                            forward_batch, n_tok_in, capturing=bool(self.layers_to_capture)
                        )
                    )
                    and not (
                        is_dec_or_verify
                        and bool(_env_get("SGLANG_TPU_MUSE_MK_M2M", False))
                    )
                ):
                    kn_l0_plan = self._resolve_step_c_kn_plan(
                        layer_idx=self.start_layer,
                        forward_batch=forward_batch,
                        cos_sin_step=cos_sin_step,
                        n_tok=n_tok_in,
                        fused_lm_head_ctx=fused_lm_head_ctx,
                        require_l0_first=True,
                    )
                if kn_l0_plan is not None:
                    from sglang_tpu.muse_megakernel.decode.b1_moe_ops import (
                        get_embed_gather_chip_sharded_op,
                    )

                    stream = get_embed_gather_chip_sharded_op(chip_sh_tp)(
                        input_ids.to(torch.int32),
                        self.embed_tokens.weight,
                        float(self.config.rms_norm_eps),
                    )
                else:
                    fused_l0 = self._maybe_forward_embed_l0_rpad(
                        input_ids=input_ids,
                        positions=positions,
                        forward_batch=forward_batch,
                        cos_sin_step=cos_sin_step,
                        n_tok=n_tok_in,
                        tp=chip_sh_tp,
                        replicated=False,
                        pending_step_c_kv_writes=pending_step_c_kv_writes,
                    )
                    if fused_l0 is not None:
                        stream, carried_gated = fused_l0
                    else:
                        from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                            get_decode_vocab_embed_chip_sharded_op,
                        )

                        l0_ln = self.layers[self.start_layer].input_layernorm
                        l0_gain = l0_ln.gain()
                        assert l0_gain is not None
                        stream, carried_attn_input = get_decode_vocab_embed_chip_sharded_op(
                            chip_sh_tp
                        )(
                            input_ids.to(torch.int32),
                            self.embed_tokens.weight,
                            l0_gain,
                            float(self.config.rms_norm_eps),
                            float(l0_ln.eps),
                            bool(l0_ln.scale_input),
                        )
            elif use_chip_sharded_relay:
                from sglang_tpu.rank_local import rank_slice

                if input_embeds is None:
                    embeds = self.embed_tokens(input_ids)
                    input_embeds = _rms_normalize(embeds, self.config.rms_norm_eps).to(
                        embeds.dtype
                    )
                full_stream = input_embeds.float()
                carried_attn_input = (
                    self.layers[self.start_layer]
                    .input_layernorm(full_stream)
                    .to(torch.bfloat16)
                )
                n_chips_tp = chip_sh_tp // 2
                stream = rank_slice(
                    full_stream,
                    0,
                    n_chips_tp,
                    get_parallel().tp_rank // 2,
                    rank_stride=2,
                ).contiguous()
            elif use_tok_sharded_relay and can_pallas_embed and pallas_emb_tp == 8:
                from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                    get_decode_vocab_embed_tok_sharded_op,
                )

                l0_ln = self.layers[self.start_layer].input_layernorm
                l0_gain = l0_ln.gain()
                assert l0_gain is not None
                stream, carried_attn_input = get_decode_vocab_embed_tok_sharded_op(8)(
                    input_ids.to(torch.int32),
                    self.embed_tokens.weight,
                    l0_gain,
                    float(self.config.rms_norm_eps),
                    float(l0_ln.eps),
                    bool(l0_ln.scale_input),
                )
            elif use_tok_sharded_relay:
                from sglang_tpu.rank_local import rank_slice

                if input_embeds is None:
                    embeds = self.embed_tokens(input_ids)
                    input_embeds = _rms_normalize(embeds, self.config.rms_norm_eps).to(
                        embeds.dtype
                    )
                full_stream = input_embeds.float()
                carried_attn_input = (
                    self.layers[self.start_layer]
                    .input_layernorm(full_stream)
                    .to(torch.bfloat16)
                )
                stream = rank_slice(
                    full_stream, 0, 8, get_parallel().tp_rank
                ).contiguous()
            elif can_pallas_embed and 8 <= n_tok_in <= 384 and n_tok_in % 8 == 0:
                fused_l0_rep = (
                    self._maybe_forward_embed_l0_rpad(
                        input_ids=input_ids,
                        positions=positions,
                        forward_batch=forward_batch,
                        cos_sin_step=cos_sin_step,
                        n_tok=n_tok_in,
                        tp=pallas_emb_tp,
                        replicated=True,
                        pending_step_c_kv_writes=pending_step_c_kv_writes,
                    )
                    if (
                        isinstance(col_bridges_mode, int)
                        and col_bridges_mode in (3, 5)
                        and n_tok_in <= min(16, br_max_tok)
                    )
                    else None
                )
                if fused_l0_rep is not None:
                    stream, carried_gated = fused_l0_rep
                else:
                    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                        get_decode_vocab_embed_norm_op,
                    )

                    stream = get_decode_vocab_embed_norm_op(pallas_emb_tp)(
                        input_ids.to(torch.int32),
                        self.embed_tokens.weight,
                        float(self.config.rms_norm_eps),
                    )
            else:
                if input_embeds is None:
                    # The decoder reads weightless-RMS-normalized token embeddings.
                    embeds = self.embed_tokens(input_ids)
                    input_embeds = _rms_normalize(embeds, self.config.rms_norm_eps).to(
                        embeds.dtype
                    )
                stream = input_embeds.float()
            aux_buffer = None
        else:
            assert pp_proxy_tensors is not None
            stream = (
                pp_proxy_tensors.tensors["hidden_states"].float()
                + pp_proxy_tensors.tensors["residual"].float()
            )
            aux_buffer = pp_proxy_tensors.tensors.get(AUX_HIDDEN_STATES_PROXY_KEY)

        captured_by_slot: dict[int, torch.Tensor] = {}
        kernels = self.prefill_kernels
        if kernels is not None and not kernels.handles(
            forward_batch, stream.shape[0], capturing=bool(self.layers_to_capture)
        ):
            kernels = None
        l61_prune = bool(_env_get("SGLANG_TPU_MUSE_L61_PRUNE", False))
        can_prune_exit = (
            self.pp_group.is_last_rank
            and not self.layers_to_capture
            and forward_batch.forward_mode == ForwardMode.EXTEND
            and not getattr(forward_batch, "return_logprob", False)
            and getattr(forward_batch, "capture_hidden_mode", CaptureHiddenMode.NULL)
            == CaptureHiddenMode.NULL
            and getattr(forward_batch, "token_indices_to_pool", None) is None
            and getattr(forward_batch, "multi_item_delimiter_indices", None) is None
            and getattr(forward_batch, "extend_seq_lens", None) is not None
            and get_parallel().attn_cp_size == 1
        )
        exit_last_index = None
        if can_prune_exit and (
            l61_prune
            or (
                kernels is not None
                and kernels.exit_owner_gather
                and kernels.end == self.end_layer
            )
        ):
            exit_last_index = (
                torch.cumsum(
                    forward_batch.extend_seq_lens,
                    dim=0,
                    dtype=torch.int32,
                )
                - 1
            )
        n_tok_eff = (
            positions.shape[0]
            if (use_tok_sharded_relay or use_chip_sharded_relay)
            else stream.shape[0]
        )
        use_cross_layer_norm = (
            self._decode_norm_layout in (3, 5)
            and forward_batch.forward_mode != ForwardMode.EXTEND
            and kernels is None
            and 8 <= n_tok_eff <= _decode_max_tokens()
            and n_tok_eff % 8 == 0
        )
        rep_small_b_ok = (
            (not use_chip_sharded_relay)
            and (not use_tok_sharded_relay)
            and n_tok_eff in (1, 2, 4)
            and isinstance(col_bridges_mode, int)
            and col_bridges_mode in (2, 3, 5)
            and is_dec_or_verify
            and bool(self.__dict__.get("_w20_step_c_k2_rep_b16_ready", False))
        )
        use_w7_relay = (
            isinstance(col_bridges_mode, int)
            and col_bridges_mode in (2, 3, 4, 5, 6)
            and forward_batch.forward_mode != ForwardMode.EXTEND
            and kernels is None
            and (
                rep_small_b_ok
                or (
                    (
                        use_chip_sharded_relay
                        or 8 <= n_tok_eff <= _decode_bridge_max_tokens()
                    )
                    and n_tok_eff % 8 == 0
                )
            )
        )
        carried_qkv_gate: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        carried_prepared_qkvg: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None
        final_hidden: Optional[torch.Tensor] = None
        fused_greedy_out: Optional[_FusedGreedyLogits] = None
        if (
            cos_sin_step is None
            and kernels is None
            and forward_batch is not None
            and forward_batch.forward_mode != ForwardMode.EXTEND
            and stream.ndim == 2
            and getattr(self.rotary_emb, "cos_sin_pairs", None) is not None
        ):
            first_rope_attn = None
            for i in range(self.start_layer, self.end_layer):
                sa = getattr(self.layers[i], "self_attn", None)
                if (
                    sa is not None
                    and getattr(sa, "decode_qkv_epilogue", False)
                    and getattr(sa, "rotary_emb", None) is not None
                ):
                    first_rope_attn = sa
                    break
            if first_rope_attn is not None and can_use_muse_decode_rope_step(
                n_tok_eff,
                self.rotary_emb,
                first_rope_attn.attn,
                forward_batch,
            ):
                cos_sin_step = get_decode_rope_step_op()(
                    positions.to(torch.int32), self.rotary_emb.cos_sin_pairs
                )
        cs_layer_kw = {"cos_sin_step": cos_sin_step} if cos_sin_step is not None else {}
        fuse_final_ln = bool(self.__dict__.get("_w8_fuse_final_norm", False))
        if (
            kernels is None
            and is_dec_or_verify
            and bool(_env_get("SGLANG_TPU_MUSE_MK_M2M", False))
        ):
            from sglang_tpu.muse_megakernel.decode.m2m.ops import (
                maybe_forward_m2m_decode,
            )

            m2m_extra_kw = (
                {"chip_sharded_stream": use_chip_sharded_relay}
                if bool(self.__dict__.get("_w9_m2m_supports_chip_sh", False))
                else {}
            )
            m2m_hidden = maybe_forward_m2m_decode(
                self,
                positions=positions,
                stream=stream,
                carried_attn_input=carried_attn_input,
                cos_sin_step=cos_sin_step,
                forward_batch=forward_batch,
                tok_sharded_stream=use_tok_sharded_relay,
                **m2m_extra_kw,
            )
            if m2m_hidden is not None:
                return m2m_hidden
        layer_idx = self.start_layer
        while layer_idx < self.end_layer:
            if kernels is not None and layer_idx == kernels.start:
                stream = kernels(
                    self,
                    positions,
                    stream,
                    forward_batch,
                    exit_last_index=exit_last_index,
                    exit_bf16=(
                        self.pp_group.is_last_rank
                        and not self.layers_to_capture
                        and kernels.end == self.end_layer
                    ),
                    captured_by_slot=captured_by_slot
                    if self.layers_to_capture
                    else None,
                )
                carried_attn_input = None
                carried_qkv_gate = None
                carried_prepared_qkvg = None
                carried_gated = None
                layer_idx = kernels.end
                continue
            if (
                l61_prune
                and can_prune_exit
                and layer_idx == self.end_layer - 1
                and exit_last_index is not None
                and exit_last_index.shape[0] <= 256
                and stream.ndim == 2
                and stream.shape[0] > (128 if exit_last_index.shape[0] <= 128 else 256)
            ):
                pruned_stream = self._maybe_forward_l61_pruned(
                    self.layers[layer_idx],
                    positions,
                    stream,
                    forward_batch,
                    exit_last_index,
                )
                if pruned_stream is not None:
                    stream = pruned_stream
                    layer_idx += 1
                    continue
            if use_cross_layer_norm or use_w7_relay:
                kn_st_fwd = self.__dict__.get("_w75_step_c_kn_state")
                if (
                    use_w7_relay
                    and use_chip_sharded_relay
                    and self.__dict__.get("_w75_step_c_kn_ready", False)
                    and kn_st_fwd is not None
                    and forward_batch is not None
                    and forward_batch.forward_mode.is_decode()
                    and carried_gated is None
                    and layer_idx == kn_st_fwd["start_layer"]
                    and not kn_st_fwd.get("l0_attn_first", False)
                    and (carried_prepared_qkvg is not None or carried_qkv_gate is not None)
                ):
                    carried_gated = self.layers[layer_idx].self_attn(
                        positions,
                        None,
                        forward_batch,
                        precomputed_qkv_gate=carried_qkv_gate,
                        precomputed_prepared_qkvg=carried_prepared_qkvg,
                        return_gated_attn=True,
                        **cs_layer_kw,
                    )
                    carried_prepared_qkvg = None
                    carried_qkv_gate = None
                if (
                    use_w7_relay
                    and use_chip_sharded_relay
                    and (carried_gated is not None or (kn_l0_plan is not None and layer_idx == self.start_layer))
                    and self.__dict__.get("_w75_step_c_kn_ready", False)
                ):
                    if kn_l0_plan is not None and layer_idx == self.start_layer:
                        kn_out = self._execute_step_c_kn_plan(
                            kn_l0_plan,
                            stream=stream,
                            carried_gated=None,
                            cos_sin_step=cos_sin_step,
                            pending_step_c_kv_writes=pending_step_c_kv_writes,
                        )
                    else:
                        kn_out = self._maybe_forward_step_c_kn(
                            layer_idx=layer_idx,
                            stream=stream,
                            carried_gated=carried_gated,
                            forward_batch=forward_batch,
                            cos_sin_step=cos_sin_step,
                            n_tok=n_tok_in,
                            pending_step_c_kv_writes=pending_step_c_kv_writes,
                            fused_lm_head_ctx=fused_lm_head_ctx,
                        )
                    if kn_out is not None:
                        stream, carried_gated, kn_step = kn_out
                        if isinstance(stream, _FusedGreedyLogits):
                            fused_greedy_out = stream
                            carried_gated = None
                            layer_idx += kn_step
                            break
                        if layer_idx + kn_step == self.end_layer and self.pp_group.is_last_rank:
                            final_hidden = stream
                            carried_gated = None
                        carried_prepared_qkvg = None
                        carried_qkv_gate = None
                        carried_attn_input = None
                        layer_idx += kn_step
                        continue
                if (
                    use_w7_relay
                    and carried_gated is not None
                    and not use_tok_sharded_relay
                    and (
                        layer_idx + 2 < self.end_layer
                        or (
                            layer_idx + 2 == self.end_layer
                            and self.pp_group.is_last_rank
                        )
                    )
                ):
                    k2_out = self._maybe_forward_step_c_k2(
                        layer_idx=layer_idx,
                        stream=stream,
                        carried_gated=carried_gated,
                        forward_batch=forward_batch,
                        cos_sin_step=cos_sin_step,
                        n_tok=n_tok_in,
                        replicated=(not use_chip_sharded_relay),
                        pending_step_c_kv_writes=pending_step_c_kv_writes,
                    )
                    if k2_out is not None:
                        if layer_idx + 2 == self.end_layer:
                            final_hidden = k2_out[0]
                            stream = k2_out[0]
                            carried_gated = None
                        else:
                            stream, carried_gated = k2_out
                        carried_prepared_qkvg = None
                        carried_qkv_gate = None
                        carried_attn_input = None
                        layer_idx += 2
                        continue
                has_next = layer_idx + 1 < self.end_layer
                next_ln = (
                    self.layers[layer_idx + 1].input_layernorm if has_next else None
                )
                relay_kw: dict = {}
                if use_w7_relay:
                    if carried_gated is not None:
                        relay_kw["precomputed_gated"] = carried_gated
                    elif carried_prepared_qkvg is not None:
                        relay_kw["precomputed_prepared_qkvg"] = carried_prepared_qkvg
                    elif carried_qkv_gate is not None:
                        relay_kw["precomputed_qkv_gate"] = carried_qkv_gate
                    if has_next:
                        relay_kw["next_layer_attn"] = self.layers[
                            layer_idx + 1
                        ].self_attn
                    elif (
                        (
                            fuse_final_ln
                            or use_tok_sharded_relay
                            or use_chip_sharded_relay
                        )
                        and self.pp_group.is_last_rank
                        and layer_idx not in self._capture_slots_by_layer
                    ):
                        relay_kw["final_layernorm"] = self.norm
                    if use_chip_sharded_relay:
                        relay_kw["chip_sharded_stream"] = True
                        relay_kw["pending_step_c_kv_writes"] = pending_step_c_kv_writes
                    elif use_tok_sharded_relay:
                        relay_kw["tok_sharded_stream"] = True
                    else:
                        relay_kw["pending_step_c_kv_writes"] = pending_step_c_kv_writes
                layer_out = self.layers[layer_idx](
                    positions,
                    stream,
                    forward_batch,
                    precomputed_attn_input=carried_attn_input,
                    next_input_layernorm=next_ln,
                    **relay_kw,
                    **cs_layer_kw,
                )
                if isinstance(layer_out, tuple):
                    if len(layer_out) == 5:
                        stream, carried_gated, _, _, _ = layer_out
                        carried_prepared_qkvg = None
                        carried_qkv_gate = None
                        carried_attn_input = None
                    elif len(layer_out) == 4:
                        stream, nq5, nkv, ng = layer_out
                        carried_prepared_qkvg = (nq5, nkv, ng)
                        carried_qkv_gate = None
                        carried_attn_input = None
                        carried_gated = None
                    elif len(layer_out) == 3:
                        stream, nq, ng = layer_out
                        carried_qkv_gate = (nq, ng)
                        carried_prepared_qkvg = None
                        carried_attn_input = None
                        carried_gated = None
                    elif len(layer_out) == 1:
                        (final_hidden,) = layer_out
                        carried_attn_input = None
                        carried_qkv_gate = None
                        carried_prepared_qkvg = None
                        carried_gated = None
                    else:
                        stream, carried_attn_input = layer_out
                        carried_qkv_gate = None
                        carried_prepared_qkvg = None
                        carried_gated = None
                else:
                    stream = layer_out
                    carried_attn_input = None
                    carried_qkv_gate = None
                    carried_prepared_qkvg = None
                    carried_gated = None
            else:
                stream = self.layers[layer_idx](
                    positions, stream, forward_batch, **cs_layer_kw
                )
            slots = self._capture_slots_by_layer.get(layer_idx)
            if slots is not None:
                # Drafts read the operator dtype, not the fp32 residual.
                snap = stream.to(torch.bfloat16)
                if not use_chip_sharded_relay and use_tok_sharded_relay:
                    snap = tensor_model_parallel_all_gather(snap.contiguous(), dim=0)
                for slot in slots:
                    captured_by_slot[slot] = snap
            layer_idx += 1

        if pending_step_c_kv_writes:
            from sglang_tpu.muse_megakernel.decode.b1_moe_ops import (
                flush_pending_step_c_kv_writes,
            )

            flush_pending_step_c_kv_writes(pending_step_c_kv_writes)

        if fused_greedy_out is not None:
            return fused_greedy_out

        if not self.pp_group.is_last_rank:
            proxy = {
                "hidden_states": stream,
                "residual": torch.zeros_like(stream),
            }
            if self.layers_to_capture:
                proxy[AUX_HIDDEN_STATES_PROXY_KEY] = self._relay_aux_hidden_states(
                    aux_buffer, captured_by_slot, stream.shape[0], stream.device
                )
            return PPProxyTensors(proxy)

        hidden = (
            final_hidden
            if final_hidden is not None
            else self.norm(stream.to(torch.bfloat16))
        )
        if not self.layers_to_capture:
            return hidden
        # One tensor, not a list: packing a list happens outside the compiled
        # graph and costs a separate eager program on every decode step.
        if use_chip_sharded_relay and aux_buffer is None:
            r_pair_cap = stream.shape[0]
            h_dim = self.config.hidden_size
            unfilled = None
            cap_slots: List[torch.Tensor] = []
            for s in range(len(self.layers_to_capture)):
                t = captured_by_slot.get(s)
                if t is None:
                    if unfilled is None:
                        unfilled = torch.zeros(
                            (r_pair_cap, h_dim),
                            dtype=torch.bfloat16,
                            device=hidden.device,
                        )
                    t = unfilled
                cap_slots.append(t)
            local_cat = (
                cap_slots[0]
                if len(cap_slots) == 1
                else torch.cat(cap_slots, dim=-1)
            ).contiguous()
            tot_cols = local_cat.shape[1]
            half_cols = tot_cols // 2
            ag_w = min(half_cols, 1024 if r_pair_cap <= 16 else 512) if tot_cols >= 256 else 0
            vmem_need = (
                r_pair_cap + n_tok_eff + (n_tok_eff // 2 if r_pair_cap == 8 else 0)
            ) * tot_cols * 2
            if (
                r_pair_cap >= 8
                and r_pair_cap % 8 == 0
                and tot_cols % 256 == 0
                and half_cols % 128 == 0
                and ag_w > 0
                and half_cols % ag_w == 0
                and vmem_need <= 48 * 1024 * 1024
            ):
                from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                    get_ag_chip_sharded_capture_op,
                )

                return hidden, get_ag_chip_sharded_capture_op(chip_sh_tp)(local_cat)
            ag_cat = tensor_model_parallel_all_gather(local_cat, dim=0)
            aux = (
                ag_cat.view(chip_sh_tp // 2, 2, r_pair_cap, tot_cols)[:, 0]
                .reshape(n_tok_eff, tot_cols)
                .contiguous()
            )
            return hidden, aux
        aux = self._relay_aux_hidden_states(
            aux_buffer, captured_by_slot, hidden.shape[0], hidden.device
        )
        return hidden, aux

    @staticmethod
    def _maybe_forward_l61_pruned(
        layer: nn.Module,
        positions: torch.Tensor,
        stream: torch.Tensor,
        forward_batch: ForwardBatch,
        exit_last_index: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Fallback L61 pruning when ``MusePrefillKernels`` is inactive on last layer."""
        if not isinstance(layer, MuseSparkDecoderLayer) or not isinstance(
            layer.self_attn, MuseSparkAttention
        ):
            return None
        attn = layer.self_attn
        qkv_w = getattr(attn.qkv_proj, "weight", None)
        gate_w = getattr(attn.gate_proj, "weight", None)
        if (
            (attn.num_heads, attn.num_kv_heads) not in ((16, 2), (8, 1))
            or attn.head_dim != 64
            or attn.attn.k_scale_float not in (None, 1.0)
            or attn.attn.v_scale_float not in (None, 1.0)
            or (
                attn._qkvg_weight is None
                and (
                    (isinstance(qkv_w, torch.Tensor) and qkv_w.shape[0] == 0)
                    or (isinstance(gate_w, torch.Tensor) and gate_w.shape[0] == 0)
                )
            )
        ):
            return None
        from sglang.srt.model_executor.forward_context import get_attn_backend

        be = get_attn_backend()
        if (
            be is None
            or not hasattr(be, "write_kv_only")
            or getattr(be, "_prepared_op", None) is None
            or getattr(be, "kv_cache_quant_dtype", None) != torch.float8_e4m3fn
            or getattr(be, "_dcp", 1) != 1
            or getattr(getattr(be, "forward_metadata", None), "cp_write_segments", None)
            is not None
        ):
            return None
        from sglang_tpu.attention_pallas_rpa_base import (
            _fused_kv_operands,
            _pack_qkv_heads,
            _quantize_kv_to_fp8,
        )
        from sglang_tpu.cp_forward import fused_kv_rows
        from sglang_tpu.muse_prefill_kernels.causal_chunk_stream import (
            ChunkRpaMetaTorch,
        )

        t_total = stream.shape[0]
        bs = exit_last_index.shape[0]
        pad_bs = 128 if bs <= 128 else 256
        mlp_batches = getattr(layer.mlp, "_fused_decode_batches", ())
        bs_pad_mlp = next(
            (b for b in (16, 32, 64, 128, 256) if b >= bs and b in mlp_batches), None
        )
        if getattr(layer.mlp, "_fused_decode_op", None) is None or bs_pad_mlp is None:
            return None
        attn_in = layer.input_layernorm(stream).to(torch.bfloat16)
        if attn._qkvg_weight is not None:
            qkvg = F.linear(attn_in, attn._qkvg_weight)
            qkv, gate = qkvg.split(
                [attn.q_size + 2 * attn.kv_size, attn.q_size], dim=-1
            )
        else:
            qkv, _ = attn.qkv_proj(attn_in)
            gate, _ = attn.gate_proj(attn_in)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = (attn._per_head_normalize(q) * attn.query_scale).to(qkv.dtype)
        k = attn._per_head_normalize(k).to(qkv.dtype)
        if attn.rotary_emb is not None:
            q, k = attn.rotary_emb(positions, q, k)
        kv_cache, _ = _fused_kv_operands(be.token_to_kv_pool, attn.attn.layer_id)
        k_fp8 = _quantize_kv_to_fp8(
            k.view(t_total, attn.num_kv_heads, attn.head_dim), 1.0, torch.float8_e4m3fn
        )
        v_fp8 = _quantize_kv_to_fp8(
            v.view(t_total, attn.num_kv_heads, attn.head_dim), 1.0, torch.float8_e4m3fn
        )
        kv_packed = fused_kv_rows(k_fp8, v_fp8, kv_cache).view(torch.float8_e4m3fn)
        be.write_kv_only(kv_packed, attn.attn, forward_batch)

        ext_lens = forward_batch.extend_seq_lens
        active = ext_lens > 0
        eff_idx = torch.where(active, exit_last_index, 0).clamp(0, t_total - 1)
        idx_128 = torch.nn.functional.pad(eff_idx.long(), (0, pad_bs - bs))
        q_128 = q.index_select(0, idx_128).view(pad_bs, attn.num_heads, attn.head_dim)
        k_128 = k_fp8.index_select(0, idx_128)
        v_128 = v_fp8.index_select(0, idx_128)
        q_packed, _, _ = _pack_qkv_heads(q_128, k_128, v_128, attn.num_kv_heads)
        if attn.num_kv_heads == 1:
            q_packed = torch.nn.functional.pad(q_packed, (0, attn.head_dim))
        q_packed = q_packed.reshape(
            1, pad_bs, attn.num_heads // 2, 2, 128
        )
        kv_128 = kv_packed.index_select(0, idx_128)
        gate_128 = gate.index_select(0, idx_128)
        residual_128 = stream.index_select(0, idx_128)

        md = be.forward_metadata
        zero_i32 = md.kv_lens.new_zeros((1,), dtype=torch.int32)
        q_lens_pruned = active.to(torch.int32)
        cu_q_lens_pruned = torch.cat(
            [zero_i32, torch.cumsum(q_lens_pruned, dim=0, dtype=torch.int32)], dim=0
        )
        n_act = q_lens_pruned.sum()
        dist_pruned = torch.stack([zero_i32[0], zero_i32[0], n_act]).to(torch.int32)
        pruned_meta = ChunkRpaMetaTorch(
            kv_lens=md.kv_lens,
            cu_q_lens=cu_q_lens_pruned,
            cu_kv_lens=md.cu_kv_lens,
            page_indices=md.page_indices,
            swa_page_indices=md.swa_page_indices,
            swa_group_page_indices=md.swa_group_page_indices,
            distribution=dist_pruned,
            decode_pruned=True,
        )
        out_128 = be.forward_prepared(
            q_packed, kv_128, attn.attn, forward_batch, chunk_meta=pruned_meta
        )
        attn_out = attn._per_head_normalize(out_128).to(torch.bfloat16)
        gated = torch.sigmoid(gate_128) * attn_out
        attn_proj = attn._forward_o_proj(gated, forward_batch)
        valid_mask_128 = (
            (torch.arange(pad_bs, device=attn_proj.device) < bs)
            & torch.nn.functional.pad(active, (0, pad_bs - bs))
        ).unsqueeze(1)
        attn_proj = torch.where(valid_mask_128, attn_proj, 0)
        residual_128 = layer.post_attention_residual_gate(
            residual_128, layer.post_attention_layernorm(attn_proj)
        )
        router_in = layer.pre_feedforward_layernorm(residual_128[:bs_pad_mlp])
        ffn_out = layer.mlp(router_in.to(torch.bfloat16), router_in, decode=True)
        residual_out = layer.post_feedforward_residual_gate(
            residual_128[:bs_pad_mlp], layer.post_feedforward_layernorm(ffn_out)
        )
        return residual_out[:bs]


class MuseSparkForConditionalGeneration(nn.Module):
    """Muse Spark served text-only."""

    # Parameters a subclass loads itself (perception towers); the checkpoint
    # completeness check here skips them.
    tower_param_prefixes: Tuple[str, ...] = ()
    # Norm-preserving gated residuals accumulate in fp32 across stage boundaries.
    pp_transfer_dtype = torch.float32
    relays_pp_aux_hidden_states = True

    def __init__(
        self,
        config: MuseSparkConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        text_config = config.text_config
        if set(text_config.mlp_layer_types) != {"sparse"}:
            raise NotImplementedError("Muse Spark on TPU supports MoE layers only")
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.pp_group = get_parallel().pp_group
        # The fp32 RoPE table must cover the served context: positions past its
        # end rotate with the last row. 2^17 rows = 32 MiB floor.
        max_position = min(
            text_config.max_position_embeddings,
            max(1 << 17, process_model_config().context_len),
        )
        self.model = MuseSparkTextModel(
            text_config, max_position, quant_config, add_prefix("model", prefix)
        )
        if text_config.tie_word_embeddings and self.pp_group.world_size > 1:
            raise NotImplementedError(
                "Muse Spark pipeline parallelism does not support tied word embeddings"
            )
        self.lm_head = (
            ParallelLMHead(
                text_config.vocab_size,
                text_config.hidden_size,
                quant_config=None,
                prefix=add_prefix("lm_head", prefix),
            )
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )
        if text_config.tie_word_embeddings:
            self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(
            text_config, logit_scale=text_config.output_multiplier
        )
        # The checkpoint's output GEMM accumulates in fp32.
        self.logits_processor.use_fp32_lm_head = True
        parallel = get_parallel()
        if tpu_envs.SGLANG_TPU_MUSE_KERNEL_ENABLED.get() and parallel.tp_size > 1:
            self.logits_processor._logits_gatherer = _OneshotLogitsGatherer(
                self.logits_processor._logits_gatherer,
                tp_rank=parallel.tp_rank,
                tp_size=parallel.tp_size,
            )
        self.capture_aux_hidden_states = False
        self._megakernel_enabled = (
            tpu_envs.SGLANG_TPU_MUSE_MEGAKERNEL.get() and self.pp_group.world_size == 1
        )
        self._megakernel = None

    @property
    def start_layer(self) -> int:
        return self.model.start_layer

    @property
    def end_layer(self) -> int:
        return self.model.end_layer

    def precompile_kernels_after_loading(self) -> None:
        """Build the megakernel's and prefill kernels' weights once quant post-processing
        has laid out the experts they read, and before the KV pool is sized, so the budget
        counts them."""
        decode_fuse_all = bool(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_FUSE_ALL", False)
        )
        decode_full_moe = bool(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_FULL_MOE", False)
        )
        full_moe_mode = str(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_FULL_MOE_MODE", "full")
        )
        decode_ep_tp2 = bool(_env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_EP_TP2", False))
        decode_chipmate = bool(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_CHIPMATE_REBALANCE", False)
        )
        decode_replicas = int(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS", 0)
        )
        replica_cost_mode = str(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE", "tiles")
        )
        decode_allow_prefill_eplb = bool(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB", False)
        )
        if decode_ep_tp2 and decode_chipmate:
            raise ValueError(
                "SGLANG_TPU_MUSE_KERNEL_DECODE_CHIPMATE_REBALANCE is pure-EP only "
                "and cannot be combined with SGLANG_TPU_MUSE_KERNEL_DECODE_EP_TP2"
            )
        if decode_full_moe:
            if full_moe_mode not in ("full", "stage_a", "stage_b"):
                raise ValueError(
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FULL_MOE_MODE must be one of "
                    f"('full', 'stage_a', 'stage_b'), got {full_moe_mode!r}"
                )
            if decode_ep_tp2 or decode_chipmate:
                raise ValueError(
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FULL_MOE requires pure EP8/EP16 "
                    "and cannot be combined with DECODE_EP_TP2 or DECODE_CHIPMATE_REBALANCE"
                )
        if decode_replicas not in (0, 1, 2, 4, 6, 8, 12, 16):
            raise ValueError(
                "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS must be one of "
                f"(0, 1, 2, 4, 6, 8, 12, 16), got {decode_replicas}"
            )
        prefill_eplb_mode = str(
            _env_get("SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE", "")
        ).strip()
        if decode_allow_prefill_eplb and prefill_eplb_mode:
            if decode_ep_tp2:
                raise ValueError(
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB requires pure EP "
                    "and cannot be combined with SGLANG_TPU_MUSE_KERNEL_DECODE_EP_TP2"
                )
            if (
                int(_env_get("SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_CALIB_FORWARDS", 0))
                > 0
            ):
                raise ValueError(
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB requires static "
                    "prefill EPLB (PREFILL_EPLB_CALIB_FORWARDS must be 0)"
                )
            sync_decode_eplb = bool(
                _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_SYNC_PREFILL_EPLB", False)
            )
            if (
                decode_replicas > 0
                and not sync_decode_eplb
                and bool(_env_get("SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_STATS_PATH", ""))
            ):
                raise ValueError(
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB cannot combine "
                    "DECODE_REPLICA_SLOTS > 0 with PREFILL_EPLB_STATS_PATH unless "
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_SYNC_PREFILL_EPLB=1 is set"
                )
        is_non_prefill = get_disagg().disaggregation_mode != "prefill"
        compact_k256 = bool(tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES.get())
        if (
            decode_ep_tp2
            and tpu_envs.SGLANG_TPU_MUSE_KERNEL_ENABLED.get()
            and not self._megakernel_enabled
            and is_non_prefill
        ):
            for layer_idx in range(self.start_layer, self.end_layer):
                mlp = self.model.layers[layer_idx].mlp
                if getattr(mlp, "quantized_experts", False) and hasattr(mlp, "experts"):
                    _convert_gmm_v2_nvfp4_to_fused_rs_layout(mlp.experts)
        if compact_k256:
            self._compact_block256_expert_scales()
        elif tpu_envs.SGLANG_TPU_MUSE_PROBE_BLOCK256_SCALES.get():
            self._probe_block256_expert_scales()
        q_bound = int(_env_get("SGLANG_TPU_MUSE_QUANT_BOUNDARY_MOE_FP4", 0))
        if q_bound != 0 and not self._megakernel_enabled:
            if abs(q_bound) not in (16, 256):
                raise ValueError(
                    "SGLANG_TPU_MUSE_QUANT_BOUNDARY_MOE_FP4 must be 0 or +-16 / +-256, "
                    f"got {q_bound}"
                )
            if q_bound < 0 or is_non_prefill:
                self._convert_boundary_fp8_experts(q_bound)
        if (
            (decode_full_moe or decode_fuse_all or decode_ep_tp2)
            and tpu_envs.SGLANG_TPU_MUSE_KERNEL_ENABLED.get()
            and not self._megakernel_enabled
            and is_non_prefill
        ):
            if decode_full_moe:
                mode = (
                    "full_moe" if full_moe_mode == "full" else f"full_{full_moe_mode}"
                )
            elif decode_ep_tp2:
                mode = "ep_tp2"
            else:
                mode = "chipmate" if decode_chipmate else "sparse"
            self._finalize_decode_replica_banks(compact_k256=compact_k256)
            w8_inplace_decode = self._prepare_w8_sparse_v2_weights()
            for layer_idx in range(self.start_layer, self.end_layer):
                mlp = self.model.layers[layer_idx].mlp
                layer_replicas = (
                    decode_replicas
                    if decode_replicas > 0
                    and "_fused_decode_replica_meta" in getattr(mlp, "_buffers", {})
                    else 0
                )
                mlp.prepare_fused_decode(
                    mode=mode,
                    num_replicas=layer_replicas,
                    replica_cost_mode=replica_cost_mode,
                )
        else:
            w8_inplace_decode = False
            compact_ep16 = (
                tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_FUSED_EP16.get()
                and tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES.get()
            )
            native_ep8 = (
                tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_FUSED_NATIVE_EP8.get()
                and not tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES.get()
                and not tpu_envs.SGLANG_TPU_MUSE_PROBE_BLOCK256_SCALES.get()
                and not tpu_envs.SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES.get()
            )
            if (
                (compact_ep16 or native_ep8)
                and tpu_envs.SGLANG_TPU_MUSE_KERNEL_ENABLED.get()
                and not self._megakernel_enabled
                and is_non_prefill
            ):
                for layer_idx in range(self.start_layer, self.end_layer):
                    self.model.layers[layer_idx].mlp.prepare_fused_decode(
                        target_ep=16 if compact_ep16 else 8
                    )
        # The prefill kernels run EXTEND batches only; on a P/D decode engine their
        # weight copies would only shrink the KV pool. The decode MoE path keeps the env.
        if (
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_ENABLED.get()
            and get_disagg().disaggregation_mode != "decode"
            and not w8_inplace_decode
        ):
            from sglang_tpu.muse_prefill_kernels.integration import MusePrefillKernels

            self.model.prefill_kernels = MusePrefillKernels.from_model(self)
            if (
                self.model.prefill_kernels is not None
                and get_disagg().disaggregation_mode == "prefill"
                and not self._megakernel_enabled
                and tpu_envs.SGLANG_TPU_MUSE_PREFILL_FREE_BF16.get()
            ):
                self._release_prefill_bf16_dense_weights()
        if not self._megakernel_enabled and is_non_prefill:
            col_bridges = int(_env_get("SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES", 0))
            combo_qkv_tpar = bool(
                _env_get("SGLANG_TPU_MUSE_DECODE_ATTN_QKV_TPAR", False)
            )
            fuse_qkvg = (
                bool(_env_get("SGLANG_TPU_MUSE_FUSE_QKVG_PROJ", False))
                or combo_qkv_tpar
            )
            fp8_attn = bool(_env_get("SGLANG_TPU_MUSE_DECODE_FP8_ATTN_PROJ", False))
            fused_o_ar = int(_env_get("SGLANG_TPU_MUSE_DECODE_FUSED_O_PROJ_AR", 0))
            if fuse_qkvg or fp8_attn or fused_o_ar == 3:
                for layer_idx in range(self.start_layer, self.end_layer):
                    attn = self.model.layers[layer_idx].self_attn
                    # When Wave-7 Bridge 2b owns QKV+Gate, skip duplicate _qkvg_weight/_qkvg_w8k!
                    if (fuse_qkvg or fp8_attn) and col_bridges not in (2, 3, 5):
                        attn.prepare_fused_qkvg(fp8_wo=fp8_attn)
                    if fused_o_ar == 3 or fp8_attn:
                        attn.prepare_fused_o_proj_tail(fp8_wo=fp8_attn)
            if col_bridges > 0 or bool(
                _env_get("SGLANG_TPU_MUSE_DECODE_PALLAS_EMBED", False)
            ):
                self._prepare_decode_collective_bridges(col_bridges)
            self._log_decode_batch_cap_status()
        if (
            _env_get("SGLANG_TPU_MUSE_FP8_LM_HEAD", False)
            or _env_get("SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK", False)
        ) and hasattr(getattr(self, "lm_head", None), "weight"):
            from sglang_tpu.fp8_lm_head import TpuFp8LmHeadMethod

            if not isinstance(
                getattr(self.lm_head, "quant_method", None), TpuFp8LmHeadMethod
            ):
                self.lm_head.quant_method = TpuFp8LmHeadMethod(
                    self.lm_head, use_zsp_kernel=True, tn=1024
                )
            self._prewarm_step_c_kn_lm_head_ops()
        if not self._megakernel_enabled:
            self._release_fp8_lm_head_bf16_weight()
            return
        from sglang_tpu.fp8_lm_head import TpuFp8LmHeadMethod
        from sglang_tpu.muse_megakernel.ops import MuseMegakernel

        self._megakernel = MuseMegakernel.from_model(self)
        # The megakernel path also takes the fp8 weight-only LM head.
        if not isinstance(
            getattr(self.lm_head, "quant_method", None), TpuFp8LmHeadMethod
        ):
            self.lm_head.quant_method = TpuFp8LmHeadMethod(self.lm_head)
        self._release_fp8_lm_head_bf16_weight()

    def _convert_boundary_fp8_experts(self, q_bound: int) -> None:
        """Convert boundary FP8 MoE layers (``L0`` / ``L61``) to NVFP4 either as a
        decode-only shadow cache (``q_bound > 0``, preserving exact FP8 prefill) or
        in-place (``q_bound < 0``, freeing 3.0 GiB/rank FP8 buffers across prefill+decode)."""
        from sglang_tpu.fused_rs_sequence_parallel import (
            has_tpu_fused_rs_post_expert_norm,
            prepare_tpu_fused_rs_post_expert_norm,
        )
        from sglang_tpu.moe.nvfp4_requant import convert_tpu_fp8_moe_to_nvfp4
        from sglang_tpu.moe.pallas.fused_moe_rs_op import prepare_fused_moe_rs

        block = abs(q_bound)
        in_place = q_bound < 0
        errs = []
        for layer_idx in range(self.start_layer, self.end_layer):
            mlp = self.model.layers[layer_idx].mlp
            ex = mlp.experts
            if (
                getattr(mlp, "quantized_experts", False)
                or ex.w13_weight.dtype != fp8_dtype
            ):
                continue
            shadow, layer_errs = convert_tpu_fp8_moe_to_nvfp4(
                ex, block, in_place=in_place
            )
            errs.extend(layer_errs)
            if in_place:
                if _is_decode_ep_tp2_layout(get_parallel()):
                    ex.__dict__["_tpu_ep_tp2_packed_fp4"] = True
                if ex.handles_moe_reduction:
                    if has_tpu_fused_rs_post_expert_norm(ex):
                        prepare_tpu_fused_rs_post_expert_norm(ex)
                    prepare_fused_moe_rs(ex)
                mlp.quantized_experts = True
            else:
                mlp.register_buffer(
                    "_decode_fp4_w1", shadow["w13_weight"], persistent=False
                )
                mlp.register_buffer(
                    "_decode_fp4_s1", shadow["w13_weight_scale"], persistent=False
                )
                mlp.register_buffer(
                    "_decode_fp4_w2", shadow["w2_weight"], persistent=False
                )
                mlp.register_buffer(
                    "_decode_fp4_s2", shadow["w2_weight_scale"], persistent=False
                )
        if errs and torch.accelerator.is_available():
            torch.accelerator.synchronize()
        if errs:
            logger.info(
                "Muse boundary FP8->NVFP4 (mode=%s, block=%d): %d tensors, mean rel err %.4g",
                "in_place" if in_place else "decode_shadow",
                block,
                len(errs),
                sum(errs) / len(errs),
            )

    def _release_prefill_bf16_dense_weights(self) -> int:
        """Drop idle BF16 dense weights already captured as FP8 in ``prefill_kernels`` on 1P."""
        pk = self.model.prefill_kernels
        if (
            pk is None
            or getattr(pk, "ep_tp2_mode", False)
            or not hasattr(pk, "tp_rank")
            or not hasattr(pk, "weights")
        ):
            return 0
        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3
        from sglang_tpu.muse_prefill_kernels.integration import _HYBRID_A1_VARIANTS

        wo_step_idx = pk.tp_rank
        if pk.a3_variant == "v16" and pk.a1_variant != "v10_sp":
            ss_mode = tpu_envs.SGLANG_TPU_MUSE_KERNEL_A3_STAGE_SENDS.get()
            parity_stagger = pk.tp_size == 8 and ss_mode in (1, 2)
            order = [
                kernel_a3.a3_v16_step_peer(
                    pk.tp_rank, d, pk.tp_size, parity_stagger=parity_stagger
                )
                for d in range(pk.tp_size)
            ]
            wo_step_idx = order.index(pk.tp_rank)

        freed_bytes = 0
        fp8_dt = torch.float8_e4m3fn
        for layer_idx in range(pk.start, pk.end):
            layer = self.model.layers[layer_idx]
            pk_w = pk.weights[layer_idx - pk.start]
            attn = layer.self_attn
            if (
                pk.a1_variant not in _HYBRID_A1_VARIANTS
                and attn.qkv_proj.bias is None
                and attn.gate_proj.bias is None
                and attn.qkv_proj.weight.dtype == torch.bfloat16
                and attn.gate_proj.weight.dtype == torch.bfloat16
                and attn.qkv_proj.weight.shape[0] > 0
                and attn.gate_proj.weight.shape[0] > 0
                and attn.qkv_proj.weight.device.type != "meta"
                and attn._buffers.get("_w7_wqkv_w8k") is None
            ):
                freed_bytes += (
                    attn.qkv_proj.weight.numel() * attn.qkv_proj.weight.element_size()
                    + attn.gate_proj.weight.numel() * attn.gate_proj.weight.element_size()
                )
                attn.__dict__["_pk_qkvg_ctx"] = (
                    pk_w,
                    pk.a1_variant,
                    pk.tp_rank,
                    pk.tp16_owner_a1,
                )
                _free_param_storage(attn.qkv_proj)
                _free_param_storage(attn.gate_proj)

            if (
                pk_w.wo.dtype == fp8_dt
                and attn.o_proj.bias is None
                and attn.o_proj.weight.dtype == torch.bfloat16
                and attn.o_proj.weight.shape[0] > 0
                and attn.o_proj.weight.device.type != "meta"
                and attn._o_proj_w8k is None
            ):
                freed_bytes += (
                    attn.o_proj.weight.numel() * attn.o_proj.weight.element_size()
                )
                attn.__dict__["_pk_wo_ctx"] = (
                    pk_w,
                    pk.a1_variant,
                    pk.a3_variant,
                    pk.tp_rank,
                    wo_step_idx,
                )
                _free_param_storage(attn.o_proj)

            mlp = layer.mlp
            if (
                pk_w.wpool.dtype == fp8_dt
                and mlp.pre_expert_proj.bias is None
                and mlp.pre_expert_proj.weight.dtype == torch.bfloat16
                and mlp.pre_expert_proj.weight.shape[0] > 0
                and mlp.pre_expert_proj.weight.device.type != "meta"
                and mlp.tp_size == pk.tp_size
                and mlp._buffers.get("_w7_wpre_w8k") is None
                and mlp.__dict__.get("_fused_w_pre_km") is None
            ):
                freed_bytes += (
                    mlp.pre_expert_proj.weight.numel()
                    * mlp.pre_expert_proj.weight.element_size()
                )
                mlp.__dict__["_pk_pre_ctx"] = (pk_w, pk.tp_size, pk.tp_rank)
                _free_param_storage(mlp.pre_expert_proj)

            if (
                pk_w.wunpool.dtype == fp8_dt
                and mlp.post_expert_proj.bias is None
                and mlp.post_expert_proj.weight.dtype == torch.bfloat16
                and mlp.post_expert_proj.weight.shape[0] > 0
                and mlp.post_expert_proj.weight.device.type != "meta"
                and mlp.tp_size == pk.tp_size
                and mlp._buffers.get("_w7_wpost_w8k") is None
                and mlp.__dict__.get("_fused_w_post_km") is None
            ):
                freed_bytes += (
                    mlp.post_expert_proj.weight.numel()
                    * mlp.post_expert_proj.weight.element_size()
                )
                mlp.__dict__["_pk_post_ctx"] = (pk_w, pk.tp_size, pk.tp_rank)
                _free_param_storage(mlp.post_expert_proj)

        if freed_bytes > 0:
            if torch.accelerator.is_available():
                torch.accelerator.synchronize()
            logger.info(
                "Muse 1P prefill BF16 dense-weight release: freed %.2f GiB per device across layers [%d, %d)",
                freed_bytes / 2**30,
                pk.start,
                pk.end,
            )
        return freed_bytes

    def _release_fp8_lm_head_bf16_weight(self) -> int:
        """Drop idle BF16 ``lm_head.weight`` once ``TpuFp8LmHeadMethod`` owns FP8 buffers."""
        from sglang_tpu.fp8_lm_head import TpuFp8LmHeadMethod

        lm_head = getattr(self, "lm_head", None)
        if (
            lm_head is None
            or not isinstance(getattr(lm_head, "quant_method", None), TpuFp8LmHeadMethod)
            or "fp8_w8k" not in getattr(lm_head, "_buffers", {})
            or "fp8_scale" not in getattr(lm_head, "_buffers", {})
            or getattr(getattr(self, "text_config", None), "tie_word_embeddings", False)
            or getattr(self, "capture_aux_hidden_states", False)
            or getattr(getattr(self, "logits_processor", None), "rl_on_policy_target", None) is not None
            or (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
        ):
            return 0
        try:
            from sglang.srt.runtime_context import get_lora

            lora_cfg = get_lora()
            if bool(getattr(lora_cfg, "enable_lora", False)) or bool(
                getattr(lora_cfg, "lora_paths", None)
            ):
                return 0
        except Exception:
            pass
        try:
            from sglang.srt.runtime_context import get_exec

            if (
                getattr(
                    getattr(get_exec(), "features", None),
                    "aux_hidden_state_capture",
                    None,
                )
                is not None
            ):
                return 0
        except Exception:
            pass
        try:
            from sglang.srt.runtime_context import get_spec

            spec_algo = getattr(get_spec(), "speculative_algorithm", None)
        except Exception:
            spec_algo = None
        if spec_algo is not None and str(spec_algo).upper() != "NONE":
            return 0
        w = getattr(lm_head, "weight", None)
        if not isinstance(w, nn.Parameter) or w.shape[0] == 0 or w.device.type == "meta":
            return 0
        embed = getattr(getattr(self, "model", None), "embed_tokens", None)
        ew = getattr(embed, "weight", None)
        if (
            isinstance(ew, torch.Tensor)
            and w.untyped_storage().data_ptr() == ew.untyped_storage().data_ptr()
        ):
            return 0
        freed_bytes = w.numel() * w.element_size()
        _free_param_storage(lm_head)
        if freed_bytes > 0:
            if torch.accelerator.is_available():
                torch.accelerator.synchronize()
            logger.info(
                "Muse FP8 lm_head BF16-weight release: freed %.2f GiB per device",
                freed_bytes / 2**30,
            )
        return freed_bytes

    def _prepare_decode_collective_bridges(self, mode: int) -> None:
        """Prepare K-major FP8 bridge buffers and eagerly register custom ops outside compile."""
        from sglang_tpu.kernels.decode_collective_bridges import (
            SUPPORTED_WORLD_SIZES,
            prewarm_decode_collective_bridge_ops,
        )
        from sglang_tpu.kernels.decode_collective_bridges_w8 import (
            prewarm_w8_decode_bridge_ops,
        )

        router_bf16 = bool(_env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16", False))
        free_bf16 = bool(_env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16", False))
        chip_sharded = bool(
            _env_get("SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES", False)
        )
        m2m_enabled = bool(_env_get("SGLANG_TPU_MUSE_MK_M2M", False))
        m2m_supports_chip_sh = False
        if chip_sharded and m2m_enabled:
            try:
                import inspect as _insp
                from sglang_tpu.muse_megakernel.decode.m2m.ops import (
                    maybe_forward_m2m_decode as _m2m_fn,
                )

                m2m_supports_chip_sh = (
                    "chip_sharded_stream" in _insp.signature(_m2m_fn).parameters
                )
            except Exception:
                m2m_supports_chip_sh = False
            if not m2m_supports_chip_sh:
                # Until M2M exposes chip_sharded_stream, keep tok_sharded active for M2M (#2698).
                chip_sharded = False
        tok_sharded = (
            bool(_env_get("SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES", False))
            and not chip_sharded
        )
        b1_moe_b2_super = bool(
            _env_get("SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL", False)
        )
        fuse_b1_tk = bool(
            _env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE1_FUSE_TOPK", False)
        )
        eff_superkernel_base = (
            mode in (3, 5)
            and b1_moe_b2_super
            and not m2m_enabled
            and not fuse_b1_tk
        )
        eff_b1_moe_b2_super = eff_superkernel_base and chip_sharded
        chip_b2_tp2_wpost = bool(
            chip_sharded
            and (
                tpu_envs.SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST.get()
                or eff_b1_moe_b2_super
            )
        )
        def _has_tp2_wo_decode_batch_budget(min_batch: int = 256) -> bool:
            from sglang.srt.runtime_context import get_exec, get_schedule

            try:
                sched = get_schedule()
                ex = get_exec()
                par = get_parallel()
            except Exception:
                return True
            attn_dp = max(int(getattr(par, "attn_dp_size", 1) or 1), 1)
            mrr = getattr(sched, "max_running_requests", None)
            if mrr is not None:
                return max(int(mrr) // attn_dp, 1) >= min_batch
            limits = []
            tcmb = getattr(ex, "torch_compile_max_bs", None)
            if tcmb is not None:
                limits.append(int(tcmb))
            tcbs = getattr(ex, "tpu_compile_bs", None)
            if tcbs:
                limits.extend(int(b) for b in tcbs)
            return (max(limits) >= min_batch) if limits else True

        chip_b1_tp2_wo = bool(
            chip_b2_tp2_wpost
            and _env_get("SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL", False)
            and _env_get("SGLANG_TPU_MUSE_DECODE_STEP_C_K2", True)
            and _has_tp2_wo_decode_batch_budget(256)
        )
        bridge_qkv_epi = bool(_env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI", False))
        tp16_qkv_epi = bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI.get())
        fuse_final_norm = bool(
            _env_get("SGLANG_TPU_MUSE_DECODE_FUSE_FINAL_NORM", False)
        )
        pallas_embed = bool(_env_get("SGLANG_TPU_MUSE_DECODE_PALLAS_EMBED", False))

        from sglang_tpu.fused_rs_sequence_parallel import (
            get_fused_moe_sequence_parallel_plan,
        )

        sp_moe_active = any(get_fused_moe_sequence_parallel_plan())
        do_b1 = mode in (1, 3, 4, 5, 6)
        do_b2 = mode in (2, 3, 4, 5, 6)
        do_qkvg = mode in (2, 3, 5)
        pk = self.model.prefill_kernels
        tp_seen = 0
        all_tok_sh_ready = mode in (3, 5) and tok_sharded and not sp_moe_active
        all_chip_sh_ready = mode in (3, 5) and chip_sharded and not sp_moe_active
        all_rep_ready = mode in (3, 5) and not sp_moe_active
        if (
            eff_b1_moe_b2_super
            and chip_sharded
            and (not tok_sharded)
            and pk is not None
            and not getattr(pk, "ep_tp2_mode", False)
            and hasattr(pk, "weights")
            and hasattr(pk, "tp_rank")
            and torch.distributed.is_initialized()
        ):
            from sglang_tpu.fp8_moe import _own_storage

            _text_cfg_pk = getattr(self, "text_config", None) or getattr(
                self.config, "text_config", self.config
            )
            h_dim_pk = int(_text_cfg_pk.hidden_size)
            side_pk = int(pk.tp_rank) & 1
            for layer_idx in range(
                max(self.start_layer, int(pk.start)),
                min(self.end_layer, int(pk.end)),
            ):
                mlp_pk = self.model.layers[layer_idx].mlp
                if int(getattr(mlp_pk, "tp_size", 0)) != int(getattr(pk, "tp_size", -1)):
                    continue
                if int(mlp_pk.tp_size) not in (8, 16):
                    continue
                pk_w = pk.weights[layer_idx - pk.start]
                wp_full = getattr(pk_w, "wpool", None)
                wp_sc_raw = getattr(pk_w, "wpool_scale", None)
                if (
                    do_b1
                    and isinstance(wp_full, torch.Tensor)
                    and isinstance(wp_sc_raw, torch.Tensor)
                    and wp_full.dtype == torch.float8_e4m3fn
                    and tuple(wp_full.shape) == (h_dim_pk, h_dim_pk // 2)
                    and "_w8_wpre_pair_w8k" not in mlp_pk._buffers
                ):
                    wp_sc = _as_1d_fp8_scale(wp_sc_raw)
                    if tuple(wp_sc.shape) == (h_dim_pk // 2,):
                        half_pre = h_dim_pk // 4
                        mlp_pk.register_buffer("_w8_wpre_pair_w8k", wp_full, persistent=False)
                        mlp_pk.register_buffer(
                            "_w8_spre_pair",
                            _own_storage(
                                wp_sc[side_pk * half_pre : (side_pk + 1) * half_pre].contiguous()
                            ),
                            persistent=False,
                        )
                wu_full = getattr(pk_w, "wunpool", None)
                wu_sc_raw = getattr(pk_w, "wunpool_scale", None)
                if (
                    do_b2
                    and chip_b2_tp2_wpost
                    and isinstance(wu_full, torch.Tensor)
                    and isinstance(wu_sc_raw, torch.Tensor)
                    and wu_full.dtype == torch.float8_e4m3fn
                    and tuple(wu_full.shape) == (h_dim_pk // 2, h_dim_pk)
                    and "_w9_wpost_pair_w8k" not in mlp_pk._buffers
                ):
                    wu_sc_1d_src = (
                        wu_sc_raw[0]
                        if (wu_sc_raw.ndim == 2 and int(wu_sc_raw.shape[0]) > 1)
                        else wu_sc_raw
                    )
                    wu_sc = _as_1d_fp8_scale(wu_sc_1d_src)
                    if tuple(wu_sc.shape) == (h_dim_pk,):
                        half_post = h_dim_pk // 2
                        mlp_pk.register_buffer("_w9_wpost_pair_w8k", wu_full, persistent=False)
                        mlp_pk.register_buffer(
                            "_w9_spost_pair",
                            _own_storage(
                                wu_sc[side_pk * half_post : (side_pk + 1) * half_post].contiguous()
                            ),
                            persistent=False,
                        )
        for layer_idx in range(self.start_layer, self.end_layer):
            layer = self.model.layers[layer_idx]
            can_free = free_bf16 and (pk is None or (pk.start <= layer_idx < pk.end))
            if do_b1:
                layer.self_attn.prepare_w7_o_proj_fp8(
                    free_bf16=can_free, tp2_wo=chip_b1_tp2_wo
                )
            if do_qkvg:
                layer.self_attn.prepare_w7_qkv_gate_fp8(free_bf16=can_free)
            if do_b1 or do_b2:
                layer.mlp.prepare_w7_moe_bridges(
                    do_pre=do_b1,
                    do_post=do_b2,
                    router_bf16=router_bf16,
                    free_bf16=can_free,
                    tok_sharded=tok_sharded,
                    chip_sharded=chip_sharded,
                    tp2_wpost=chip_b2_tp2_wpost,
                )
            want_ret_sh = bool(
                tok_sharded
                or chip_sharded
                or _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED", False)
                or os.environ.get("SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED", "")
                in ("1", "true", "True")
            )
            if (
                do_b2
                and want_ret_sh
                and callable(getattr(layer.mlp, "enable_sharded_moe_out", None))
            ):
                layer.mlp.enable_sharded_moe_out()
            if all_tok_sh_ready:
                has_pair_w = (
                    "_w8_wpre_pair_w8k" in layer.mlp._buffers
                    and "_w7_wpost_w8k" in layer.mlp._buffers
                )
                has_sh = layer.mlp.__dict__.get("_fused_decode_sharded_op") is not None
                if not (has_pair_w and has_sh):
                    all_tok_sh_ready = False
            if all_chip_sh_ready:
                has_b1_b2_w = (
                    layer.self_attn._o_proj_w8k is not None
                    and "_w8_wpre_pair_w8k" in layer.mlp._buffers
                    and "_w7_wrouter_km" in layer.mlp._buffers
                    and "_w7_wpost_w8k" in layer.mlp._buffers
                )
                has_qkvg_w = layer_idx == self.start_layer or (
                    "_w7_wqkv_w8k" in layer.self_attn._buffers
                    and "_w7_wgate_w8k" in layer.self_attn._buffers
                )
                if not (has_b1_b2_w and has_qkvg_w):
                    all_chip_sh_ready = False
            if all_rep_ready:
                has_rep_w = (
                    layer.self_attn._o_proj_w8k is not None
                    and "_w7_wpre_w8k" in layer.mlp._buffers
                    and "_w7_wrouter_km" in layer.mlp._buffers
                    and "_w7_wpost_w8k" in layer.mlp._buffers
                    and (
                        layer_idx == self.start_layer
                        or (
                            "_w7_wqkv_w8k" in layer.self_attn._buffers
                            and "_w7_wgate_w8k" in layer.self_attn._buffers
                        )
                    )
                )
                if not has_rep_w:
                    all_rep_ready = False
            op = getattr(layer.self_attn, "o_proj", None)
            if op is not None and tp_seen == 0:
                tp_seen = int(getattr(op, "tp_size", 0))

        tok_sh_common = {64, 128, 256, 384}
        if all_tok_sh_ready:
            for layer_idx in range(self.start_layer, self.end_layer):
                l_b = set(
                    self.model.layers[layer_idx].mlp.__dict__.get(
                        "_fused_decode_batches", ()
                    )
                )
                tok_sh_common &= l_b
            if not tok_sh_common:
                all_tok_sh_ready = False

        # Validate VocabParallelEmbedding shard contiguity for Pallas entry lookup.
        emb = self.model.embed_tokens
        parallel = get_parallel()
        emb_tp = int(getattr(parallel, "tp_size", tp_seen))
        emb_si = getattr(emb, "shard_indices", None)
        emb_w = getattr(emb, "weight", None)
        dist_ok = torch.distributed.is_initialized()
        can_pallas_emb = (
            pallas_embed
            and dist_ok
            and emb_tp in SUPPORTED_WORLD_SIZES
            and torch.distributed.get_world_size() == emb_tp
            and emb_si is not None
            and emb_w is not None
            and emb_w.ndim == 2
            and emb_w.shape[0] >= 16
            and emb_w.shape[0] % 2 == 0
            and emb_w.shape[1] % 512 == 0
            and emb_w.dtype == torch.bfloat16
            and emb_si.num_added_elements_padded == 0
            and emb_si.num_org_vocab_padding == 0
            and emb_si.org_vocab_start_index == parallel.tp_rank * emb_w.shape[0]
        )

        # Eagerly register all custom ops BEFORE torch.compile traces forward() (#1025/#1098/#1454).
        warm_tp = tp_seen if tp_seen in SUPPORTED_WORLD_SIZES else emb_tp
        if all_chip_sh_ready and (
            not dist_ok
            or warm_tp not in SUPPORTED_WORLD_SIZES
            or torch.distributed.get_world_size() != warm_tp
        ):
            all_chip_sh_ready = False
        if all_rep_ready and (
            not dist_ok
            or warm_tp not in SUPPORTED_WORLD_SIZES
            or torch.distributed.get_world_size() != warm_tp
        ):
            all_rep_ready = False
        # Require r_pair >= 16 on standard chip-sharded bridges (B=64 TP=16 uses W7+W8 unless
        # Step (b) [b1+MoE+b2] superkernel is enabled, which fuses B=64 TP=16 end-to-end!).
        max_dec_warm = _decode_max_tokens()
        chip_sh_batches = _chip_sharded_decode_batches(
            warm_tp,
            allow_b384=True,
            allow_b512=(max_dec_warm >= 512),
            has_small_tp8_b32=(warm_tp == 8 and eff_b1_moe_b2_super),
            superkernel=eff_b1_moe_b2_super,
            include_tp16_b128=True,
        )
        eff_bridge_qkv_epi = bridge_qkv_epi and (warm_tp == 8 or tp16_qkv_epi)
        prewarm_ok = warm_tp in SUPPORTED_WORLD_SIZES and dist_ok
        b1_moe_b2_layer_flags = [False] * (self.end_layer - self.start_layer)
        can_fuse_l0_base = False
        step_c_k2_cfgs: list[tuple] = []
        if prewarm_ok:
            if (tok_sharded and all_tok_sh_ready) or (
                chip_sharded and all_chip_sh_ready
            ):
                from sglang_tpu.rank_local import _slice_op

                _slice_op(None)
            if mode > 0:
                prewarm_decode_collective_bridge_ops(
                    warm_tp, mode, bf16_router=router_bf16
                )
            prewarm_w8_decode_bridge_ops(
                warm_tp,
                mode,
                bf16_router=router_bf16,
                tok_sharded=tok_sharded and all_tok_sh_ready,
                chip_sharded=chip_sharded and all_chip_sh_ready,
                bridge_qkv_epi=eff_bridge_qkv_epi,
                fuse_final_norm=fuse_final_norm,
                pallas_embed=can_pallas_emb,
            )
            if m2m_enabled:
                import inspect as _insp_pw
                from sglang_tpu.muse_megakernel.decode.m2m.ops import (
                    prewarm_m2m_decode_ops,
                )

                m2m_pw_kw = (
                    {"chip_sharded": chip_sharded and all_chip_sh_ready}
                    if "chip_sharded"
                    in _insp_pw.signature(prewarm_m2m_decode_ops).parameters
                    else {}
                )
                prewarm_m2m_decode_ops(
                    warm_tp,
                    tok_sharded=tok_sharded and all_tok_sh_ready,
                    **m2m_pw_kw,
                )
            if eff_superkernel_base and (
                (eff_b1_moe_b2_super and all_chip_sh_ready) or all_rep_ready
            ):
                from sglang_tpu.muse_megakernel.decode.b1_moe_ops import (
                    prewarm_b1_moe_superkernel_ops,
                )

                super_cfgs = set()
                rope_vars = set()
                has_free_params = False
                for idx_off, layer_idx in enumerate(range(self.start_layer, self.end_layer)):
                    lyr = self.model.layers[layer_idx]
                    mlp = lyr.mlp
                    has_super_w = (
                        has_kn_weight(mlp, "_w8_wpre_pair_w8k")
                        if (eff_b1_moe_b2_super and all_chip_sh_ready)
                        else "_w7_wpre_w8k" in mlp._buffers
                    )
                    if (
                        mlp.__dict__.get("_fused_decode_mode", "") == "sparse"
                        and mlp.__dict__.get("_fused_decode_op") is not None
                        and has_super_w
                        and has_kn_weight(mlp, "_w7_wrouter_km")
                    ):
                        b1_moe_b2_layer_flags[idx_off] = True
                        if bool(mlp.__dict__.get("_fused_decode_has_free_params", False)):
                            has_free_params = True
                        super_cfgs.add(
                            (
                                int(mlp.__dict__.get("_fused_decode_num_replicas", 0)),
                                bool(mlp.__dict__.get("_fused_decode_has_spec_slot", False)),
                                str(mlp.__dict__.get("_fused_decode_replica_cost_mode", "tiles")),
                                resolve_kn_weight(mlp, "_w7_wrouter_km").dtype == torch.bfloat16,
                            )
                        )
                        rope_vars.add(lyr.self_attn.rotary_emb is not None)
                if super_cfgs:
                    step_c_flag = getattr(
                        tpu_envs, "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL", None
                    )
                    rpa_m_raw = str(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST.get()).strip()
                    bd4_flag = getattr(tpu_envs, "SGLANG_TPU_KV_PACK_BD4", None)
                    step_c_bd4 = bool(warm_tp == 16 and bd4_flag is not None and bd4_flag.get())
                    q_top_k_pw = _quest_step_c_top_k()
                    quest_pw_ok = q_top_k_pw >= 8
                    rpa_mode_variants: list[str] = []
                    if rpa_m_raw:
                        for layer_idx in range(self.start_layer, self.end_layer):
                            attn_m = self.model.layers[layer_idx].self_attn
                            sw_raw = getattr(attn_m.attn, "sliding_window_size", None)
                            is_swa_pw = sw_raw is not None and sw_raw > 0
                            rm_lyr = _resolve_step_c_layer_rpa_mode(
                                rpa_m_raw,
                                is_swa=is_swa_pw,
                                full_layer_ord=getattr(attn_m, "_w9_full_layer_ord", None),
                                num_full_layers=getattr(attn_m, "_w9_num_full_layers", 0),
                            )
                            if rm_lyr and rm_lyr not in rpa_mode_variants:
                                rpa_mode_variants.append(rm_lyr)
                            if quest_pw_ok and not is_swa_pw:
                                rm_q = _with_quest_rpa_mode(
                                    rm_lyr, is_swa=False, quest_top_k=q_top_k_pw
                                )
                                if rm_q and rm_q not in rpa_mode_variants:
                                    rpa_mode_variants.append(rm_q)
                        if not rpa_mode_variants:
                            rpa_mode_variants.append(rpa_m_raw)
                    step_c_cfgs = (
                        tuple(
                            cfg_row
                            for rpa_m in rpa_mode_variants
                            for has_q in (
                                (False, True)
                                if (
                                    quest_pw_ok
                                    and "quest" in rpa_m.lower()
                                    and "noquest" not in rpa_m.lower()
                                )
                                else (False,)
                            )
                            for cfg_row in (
                                (
                                    (False, False, rpa_m, False, True),
                                    (False, True, rpa_m, False, True),
                                    (True, False, rpa_m, False, True),
                                    (True, True, rpa_m, False, True),
                                    *(
                                        (
                                            (False, False, rpa_m, True, True),
                                            (True, False, rpa_m, True, True),
                                        )
                                        if step_c_bd4
                                        else ()
                                    ),
                                )
                                if has_q
                                else (
                                    (False, False, rpa_m),
                                    (False, True, rpa_m),
                                    (True, False, rpa_m),
                                    (True, True, rpa_m),
                                    *(
                                        (
                                            (False, False, rpa_m, True),
                                            (True, False, rpa_m, True),
                                        )
                                        if step_c_bd4
                                        else ()
                                    ),
                                )
                            )
                            if cfg_row is not None
                        )
                        if (
                            ((eff_b1_moe_b2_super and all_chip_sh_ready) or all_rep_ready)
                            and eff_bridge_qkv_epi
                            and step_c_flag is not None
                            and bool(step_c_flag.get())
                            and rpa_m_raw
                        )
                        else ()
                    )
                    step_c_k2_flag = getattr(
                        tpu_envs, "SGLANG_TPU_MUSE_DECODE_STEP_C_K2", None
                    )
                    step_c_kn_flag = getattr(
                        tpu_envs, "SGLANG_TPU_MUSE_DECODE_STEP_C_KN", None
                    )
                    fuse_l61_pw = getattr(
                        tpu_envs, "SGLANG_TPU_MUSE_DECODE_FUSE_L61", None
                    )
                    step_c_k2_on = bool(
                        step_c_cfgs
                        and step_c_k2_flag is not None
                        and bool(step_c_k2_flag.get())
                    )
                    step_c_kn_on = bool(
                        step_c_cfgs
                        and step_c_kn_flag is not None
                        and bool(step_c_kn_flag.get())
                    )
                    step_c_k2_cfgs: list[tuple] = []
                    hetero_k2_cfgs: list[tuple] = []
                    fnorm_k2_cfg = None
                    if step_c_k2_on or step_c_kn_on:
                        for layer_idx in range(self.start_layer, max(self.start_layer, self.end_layer - 1)):
                            lyr_k = self.model.layers[layer_idx]
                            nxt_k = self.model.layers[layer_idx + 1]
                            if eff_b1_moe_b2_super and all_chip_sh_ready:
                                vc_chip = self.model._pack_step_c_vecs_f32_torch(
                                    lyr_k, nxt_k.input_layernorm, nxt_k.self_attn, replicated=False
                                )
                                if vc_chip is not None:
                                    lyr_k.register_buffer(
                                        "_w9_step_c_vecs_f32_chip", vc_chip, persistent=False
                                    )
                            if step_c_k2_on and all_rep_ready:
                                vc_rep = self.model._pack_step_c_vecs_f32_torch(
                                    lyr_k, nxt_k.input_layernorm, nxt_k.self_attn, replicated=True
                                )
                                if vc_rep is not None:
                                    lyr_k.register_buffer(
                                        "_w9_step_c_vecs_f32_rep", vc_rep, persistent=False
                                    )
                        if (
                            (step_c_k2_on or step_c_kn_on)
                            and self.pp_group.is_last_rank
                            and self.end_layer > self.start_layer
                        ):
                            lyr_last = self.model.layers[self.end_layer - 1]
                            if eff_b1_moe_b2_super and all_chip_sh_ready:
                                vc_last = self.model._pack_step_c_vecs_f32_torch(
                                    lyr_last,
                                    self.model.norm,
                                    lyr_last.self_attn,
                                    replicated=False,
                                )
                                if vc_last is not None:
                                    lyr_last.register_buffer(
                                        "_w9_step_c_vecs_f32_chip", vc_last, persistent=False
                                    )
                            if step_c_k2_on and all_rep_ready:
                                vc_last_rep = self.model._pack_step_c_vecs_f32_torch(
                                    lyr_last,
                                    self.model.norm,
                                    lyr_last.self_attn,
                                    replicated=True,
                                )
                                if vc_last_rep is not None:
                                    lyr_last.register_buffer(
                                        "_w9_step_c_vecs_f32_rep", vc_last_rep, persistent=False
                                    )
                    if step_c_k2_on:
                        seen_k2_pairs: set[tuple] = set()
                        seen_hetero_k2: set[tuple] = set()
                        for layer_idx in range(self.start_layer, max(self.start_layer, self.end_layer - 2)):
                            lyr_a = self.model.layers[layer_idx]
                            lyr_b = self.model.layers[layer_idx + 1]
                            na_a = lyr_b.self_attn
                            na_b = self.model.layers[layer_idx + 2].self_attn
                            sc_cfg = self.model._step_c_k2_scalar_cfg(
                                lyr_a,
                                lyr_b.input_layernorm,
                                na_a,
                                lyr_b,
                                self.model.layers[layer_idx + 2].input_layernorm,
                                na_b,
                            )
                            if sc_cfg is None:
                                continue
                            sw_a_raw = getattr(na_a.attn, "sliding_window_size", None)
                            sw_a = (int(sw_a_raw) + 1) if (sw_a_raw is not None and sw_a_raw > 0) else None
                            sw_b_raw = getattr(na_b.attn, "sliding_window_size", None)
                            sw_b = (int(sw_b_raw) + 1) if (sw_b_raw is not None and sw_b_raw > 0) else None
                            rm_a = _resolve_step_c_layer_rpa_mode(
                                rpa_m_raw,
                                is_swa=(sw_a is not None),
                                full_layer_ord=getattr(na_a, "_w9_full_layer_ord", None),
                                num_full_layers=getattr(na_a, "_w9_num_full_layers", 0),
                            )
                            rm_b = _resolve_step_c_layer_rpa_mode(
                                rpa_m_raw,
                                is_swa=(sw_b is not None),
                                full_layer_ord=getattr(na_b, "_w9_full_layer_ord", None),
                                num_full_layers=getattr(na_b, "_w9_num_full_layers", 0),
                            )
                            ra_flag = na_a.rotary_emb is not None
                            rb_flag = na_b.rotary_emb is not None
                            meta_combos = (
                                ((False, False), (True, False))
                                if sw_a == sw_b
                                else ((False, False), (True, False), (True, True))
                            )
                            for has_pg_b, has_dist_b in meta_combos:
                                item = (ra_flag, rb_flag, has_pg_b, has_dist_b, sw_a, sw_b, sc_cfg)
                                if rm_a == rm_b:
                                    if item not in seen_k2_pairs:
                                        seen_k2_pairs.add(item)
                                        step_c_k2_cfgs.append(item)
                                else:
                                    h_item = (rm_a, rm_b, *item, False, False)
                                    if h_item not in seen_hetero_k2:
                                        seen_hetero_k2.add(h_item)
                                        hetero_k2_cfgs.append(h_item)
                                if quest_pw_ok and (sw_a is None or sw_b is None):
                                    rm_qa = _with_quest_rpa_mode(
                                        rm_a, is_swa=(sw_a is not None), quest_top_k=q_top_k_pw
                                    )
                                    rm_qb = _with_quest_rpa_mode(
                                        rm_b, is_swa=(sw_b is not None), quest_top_k=q_top_k_pw
                                    )
                                    for q_a, q_b in (
                                        (False, False),
                                        (sw_a is None, sw_b is None),
                                    ):
                                        hq_item = (rm_qa, rm_qb, *item, q_a, q_b)
                                        if hq_item not in seen_hetero_k2:
                                            seen_hetero_k2.add(hq_item)
                                            hetero_k2_cfgs.append(hq_item)
                        if (
                            self.pp_group.is_last_rank
                            and self.end_layer - self.start_layer >= 2
                            and fuse_l61_pw is not None
                            and bool(fuse_l61_pw.get())
                            and ((eff_b1_moe_b2_super and all_chip_sh_ready) or all_rep_ready)
                        ):
                            lyr_a = self.model.layers[self.end_layer - 2]
                            lyr_b = self.model.layers[self.end_layer - 1]
                            na_a = lyr_b.self_attn
                            sc_fn = self.model._step_c_k2_scalar_cfg(
                                lyr_a,
                                lyr_b.input_layernorm,
                                na_a,
                                lyr_b,
                                self.model.norm,
                                na_a,
                                final_norm_only_b=True,
                            )
                            if sc_fn is not None:
                                sw_a_raw = getattr(na_a.attn, "sliding_window_size", None)
                                sw_a = (int(sw_a_raw) + 1) if (sw_a_raw is not None and sw_a_raw > 0) else None
                                rm_a = _resolve_step_c_layer_rpa_mode(
                                    rpa_m_raw,
                                    is_swa=(sw_a is not None),
                                    full_layer_ord=getattr(na_a, "_w9_full_layer_ord", None),
                                    num_full_layers=getattr(na_a, "_w9_num_full_layers", 0),
                                )
                                fnorm_k2_cfg = (
                                    rm_a,
                                    na_a.rotary_emb is not None,
                                    sw_a,
                                    sc_fn,
                                    float(self.model.norm.eps),
                                    bool(self.model.norm.scale_input),
                                )
                    kn_state_obj, step_c_kn_cfgs = self._prepare_step_c_kn_state(
                        warm_tp=warm_tp,
                        rpa_m_raw=rpa_m_raw,
                        step_c_cfgs=step_c_cfgs,
                        eff_b1_moe_b2_super=eff_b1_moe_b2_super,
                        all_chip_sh_ready=all_chip_sh_ready,
                        fuse_l61_pw=fuse_l61_pw,
                        quest_pw_ok=quest_pw_ok,
                        q_top_k_pw=q_top_k_pw,
                    )
                    l0_sa = (
                        self.model.layers[self.start_layer].self_attn
                        if self.start_layer < self.end_layer
                        else None
                    )
                    can_fuse_l0_base = bool(
                        can_pallas_emb
                        and l0_sa is not None
                        and emb_w is not None
                        and emb_w.shape[1] % 1024 == 0
                        and "_w7_wqkv_w8k" in l0_sa._buffers
                        and "_w7_wgate_w8k" in l0_sa._buffers
                        and step_c_cfgs
                        and eff_bridge_qkv_epi
                    )
                    step_c_uni_cfgs: list[tuple[int, int, int]] = []
                    if kn_state_obj is not None and l0_sa is not None:
                        u_swa = sum(1 for r in kn_state_obj["expected_meta_rows"] if r[0] == 0)
                        u_ful = sum(1 for r in kn_state_obj["expected_meta_rows"] if r[0] == 1)
                        kn_has_l0 = bool(kn_state_obj.get("l0_attn_first", False))
                        kn_s_uni = int(kn_state_obj.get("start_layer", self.start_layer))
                        kn_e_uni = int(kn_state_obj.get("kn_end", self.end_layer))
                        n_lead_ext = max(0, kn_s_uni - self.start_layer) + (0 if kn_has_l0 else 1)
                        for ext_idx in range(self.start_layer, min(self.end_layer, self.start_layer + n_lead_ext)):
                            ext_sa = self.model.layers[ext_idx].self_attn
                            ext_sw = getattr(ext_sa.attn, "sliding_window_size", None)
                            if ext_sw is not None and ext_sw > 0:
                                u_swa += 1
                            else:
                                u_ful += 1
                        kn_has_fnorm = bool(kn_state_obj.get("final_norm_only_last", False))
                        tail_ext = bool(
                            (not kn_has_fnorm)
                            and fnorm_k2_cfg is not None
                            and kn_e_uni < self.end_layer - 1
                        )
                        if tail_ext:
                            if fnorm_k2_cfg[2] is not None:
                                u_swa += 1
                            else:
                                u_ful += 1
                        if u_swa >= 1 and u_ful >= 1:
                            n_ext = n_lead_ext + (1 if tail_ext else 0)
                            step_c_uni_cfgs.append((u_swa, u_ful, n_ext))
                            if n_ext != 1 and not kn_has_l0:
                                step_c_uni_cfgs.append((u_swa, u_ful, 1))
                            elif kn_has_l0:
                                step_c_uni_cfgs.append((u_swa, u_ful, n_ext + 1))
                    if step_c_kn_on and _step_c_kn_r0_min_tokens(warm_tp) > 0:
                        super_cfgs.update(
                            (0, has_spec, cost_mode, bf16_rtr)
                            for num_rep, has_spec, cost_mode, bf16_rtr in list(super_cfgs)
                            if num_rep > 0
                        )
                    fp4_scale_pw = _decode_pre_exp_fp4_scale()
                    prewarm_b1_moe_superkernel_ops(
                        warm_tp,
                        super_cfgs,
                        bridge_qkv_epi=eff_bridge_qkv_epi,
                        has_rope_variants=tuple(sorted(rope_vars)) or (True,),
                        has_free_params=has_free_params,
                        include_rep_b16=(all_rep_ready and eff_bridge_qkv_epi),
                        include_final_norm=bool(
                            fuse_final_norm
                            or (eff_b1_moe_b2_super and all_chip_sh_ready)
                        ),
                        include_fuse_l0=can_fuse_l0_base,
                        include_l0_first_kn=bool(
                            kn_state_obj is not None and kn_state_obj.get("l0_attn_first", False)
                        ),
                        step_c_configs=step_c_cfgs,
                        step_c_k2_configs=step_c_k2_cfgs,
                        step_c_kn_configs=step_c_kn_cfgs,
                        **(
                            {"step_c_unified_configs": tuple(step_c_uni_cfgs)}
                            if step_c_uni_cfgs
                            else {}
                        ),
                        **({"pre_exp_fp4_act_scale": fp4_scale_pw} if fp4_scale_pw > 0.0 else {}),
                    )
                    if kn_state_obj is not None and bool(
                        kn_state_obj.get("final_norm_only_last", False)
                    ):
                        self.__dict__["_w131_kn_lmh_pw_meta"] = (
                            warm_tp,
                            tuple(sorted(super_cfgs)),
                            bool(has_free_params),
                            tuple(step_c_kn_cfgs),
                            float(fp4_scale_pw),
                        )
                    if hetero_k2_cfgs or fnorm_k2_cfg is not None:
                        from sglang_tpu.muse_megakernel.decode.b1_moe_ops import (
                            get_b1_moe_b2_rpad_k2_chip_sharded_op,
                            get_b1_moe_b2_rpad_k2_replicated_b16_op,
                        )

                        seen_sc_lidx_pack: set[tuple] = set()
                        for sc_item in step_c_cfgs:
                            has_lidx = bool(sc_item[0])
                            eff_bd4 = len(sc_item) >= 4 and bool(sc_item[3])
                            eff_d2 = bool(sc_item[1]) and not eff_bd4
                            key_p = (has_lidx, eff_d2, eff_bd4)
                            if key_p in seen_sc_lidx_pack:
                                continue
                            seen_sc_lidx_pack.add(key_p)
                            for num_rep, has_spec, cost_mode, bf16_rtr in super_cfgs:
                                if fnorm_k2_cfg is not None:
                                    rm_fn, ra_fn, sw_fn, sc_fn, feps_fn, fsc_fn = fnorm_k2_cfg
                                    fn_variants = [(rm_fn, False)]
                                    if quest_pw_ok and sw_fn is None:
                                        rm_fn_q = _with_quest_rpa_mode(
                                            rm_fn, is_swa=False, quest_top_k=q_top_k_pw
                                        )
                                        fn_variants.extend([(rm_fn_q, False), (rm_fn_q, True)])
                                    for rm_fn_v, qa_fn_v in fn_variants:
                                        fnorm_kw = dict(
                                            bf16_router=bf16_rtr,
                                            num_replicas=num_rep,
                                            has_spec_slot=has_spec,
                                            replica_cost_mode=cost_mode,
                                            has_rope_a=ra_fn,
                                            has_rope_b=False,
                                            has_page_indices_b=False,
                                            has_distribution_b=False,
                                            has_free_params=has_free_params,
                                            has_layer_idx=has_lidx,
                                            has_k_summary_a=qa_fn_v,
                                            kv_pack_dense2=eff_d2,
                                            kv_pack_bd4=eff_bd4,
                                            rpa_mode_str_a=rm_fn_v,
                                            rpa_mode_str_b=rm_fn_v,
                                            rpa_sliding_window_a=sw_fn,
                                            rpa_sliding_window_b=None,
                                            scalar_cfg=sc_fn,
                                            final_norm_only_b=True,
                                            final_eps_b=feps_fn,
                                            final_scale_input_b=fsc_fn,
                                        )
                                        if eff_b1_moe_b2_super and all_chip_sh_ready:
                                            for lb_k2 in (False, True):
                                                get_b1_moe_b2_rpad_k2_chip_sharded_op(
                                                    warm_tp,
                                                    allow_large_b=lb_k2,
                                                    **(
                                                        {"pre_exp_fp4_act_scale": fp4_scale_pw}
                                                        if fp4_scale_pw > 0.0
                                                        else {}
                                                    ),
                                                    **fnorm_kw,
                                                )
                                        if all_rep_ready:
                                            get_b1_moe_b2_rpad_k2_replicated_b16_op(
                                                warm_tp, **fnorm_kw
                                            )
                                for h_cfg in hetero_k2_cfgs:
                                    (
                                        rm_a,
                                        rm_b,
                                        ra_flag,
                                        rb_flag,
                                        has_pg_b,
                                        has_dist_b,
                                        sw_a,
                                        sw_b,
                                        sc_cfg,
                                        qa_flag,
                                        qb_flag,
                                    ) = h_cfg
                                    k2_kw = dict(
                                        bf16_router=bf16_rtr,
                                        num_replicas=num_rep,
                                        has_spec_slot=has_spec,
                                        replica_cost_mode=cost_mode,
                                        has_rope_a=ra_flag,
                                        has_rope_b=rb_flag,
                                        has_page_indices_b=has_pg_b,
                                        has_distribution_b=has_dist_b,
                                        has_free_params=has_free_params,
                                        has_layer_idx=has_lidx,
                                        has_k_summary_a=qa_flag,
                                        has_k_summary_b=qb_flag,
                                        kv_pack_dense2=eff_d2,
                                        kv_pack_bd4=eff_bd4,
                                        rpa_mode_str_a=rm_a,
                                        rpa_mode_str_b=rm_b,
                                        rpa_sliding_window_a=sw_a,
                                        rpa_sliding_window_b=sw_b,
                                        scalar_cfg=sc_cfg,
                                    )
                                    for lb_k2 in (False, True):
                                        get_b1_moe_b2_rpad_k2_chip_sharded_op(
                                            warm_tp,
                                            allow_large_b=lb_k2,
                                            **(
                                                {"pre_exp_fp4_act_scale": fp4_scale_pw}
                                                if fp4_scale_pw > 0.0
                                                else {}
                                            ),
                                            **k2_kw,
                                        )
                                    if all_rep_ready:
                                        get_b1_moe_b2_rpad_k2_replicated_b16_op(
                                            warm_tp, **k2_kw
                                        )
                    if step_c_k2_cfgs and eff_b1_moe_b2_super and all_chip_sh_ready:
                        from sglang_tpu.muse_megakernel.decode.b1_moe_ops import (
                            get_b1_moe_b2_rpad_k2_chip_sharded_op,
                        )

                        seen_k2_sc: set[tuple] = set()
                        for sc_item in step_c_cfgs:
                            has_lidx = bool(sc_item[0])
                            eff_bd4 = len(sc_item) >= 4 and bool(sc_item[3])
                            eff_d2 = bool(sc_item[1]) and not eff_bd4
                            rpa_m_sc = str(sc_item[2])
                            has_q_sc = len(sc_item) >= 5 and bool(sc_item[4])
                            for num_rep, has_spec, cost_mode, bf16_rtr in super_cfgs:
                                for (
                                    ra_flag,
                                    rb_flag,
                                    has_pg_b,
                                    has_dist_b,
                                    sw_a,
                                    sw_b,
                                    sc_cfg,
                                ) in step_c_k2_cfgs:
                                    qa_sc = bool(has_q_sc and (sw_a is None or sw_a <= 0))
                                    qb_sc = bool(has_q_sc and (sw_b is None or sw_b <= 0))
                                    k2_sc_key = (
                                        num_rep, has_spec, cost_mode, bf16_rtr,
                                        has_lidx, eff_d2, eff_bd4, rpa_m_sc, qa_sc, qb_sc,
                                        ra_flag, rb_flag, has_pg_b, has_dist_b, sw_a, sw_b, sc_cfg,
                                    )
                                    if k2_sc_key in seen_k2_sc:
                                        continue
                                    seen_k2_sc.add(k2_sc_key)
                                    for lb_k2 in (False, True):
                                        get_b1_moe_b2_rpad_k2_chip_sharded_op(
                                            warm_tp,
                                            bf16_router=bf16_rtr,
                                            num_replicas=num_rep,
                                            has_spec_slot=has_spec,
                                            replica_cost_mode=cost_mode,
                                            has_rope_a=ra_flag,
                                            has_rope_b=rb_flag,
                                            has_page_indices_b=has_pg_b,
                                            has_distribution_b=has_dist_b,
                                            has_free_params=has_free_params,
                                            has_layer_idx=has_lidx,
                                            has_k_summary_a=qa_sc,
                                            has_k_summary_b=qb_sc,
                                            kv_pack_dense2=eff_d2,
                                            kv_pack_bd4=eff_bd4,
                                            allow_large_b=lb_k2,
                                            rpa_mode_str_a=rpa_m_sc,
                                            rpa_mode_str_b=rpa_m_sc,
                                            rpa_sliding_window_a=sw_a,
                                            rpa_sliding_window_b=sw_b,
                                            scalar_cfg=sc_cfg,
                                            **(
                                                {"pre_exp_fp4_act_scale": fp4_scale_pw}
                                                if fp4_scale_pw > 0.0
                                                else {}
                                            ),
                                        )
                else:
                    can_fuse_l0_base = False
                    step_c_k2_cfgs = []
                    kn_state_obj = None
            else:
                can_fuse_l0_base = False
                step_c_k2_cfgs = []
                kn_state_obj = None
            fuse_b2_dqkv = bool(
                _env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE2_DIRECT_QKV_EPI", False)
            )
            ovl_b2 = bool(_env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE2_OVERLAP_EPI", False))
            if fuse_b1_tk or fuse_b2_dqkv or ovl_b2:
                from sglang_tpu.kernels.decode_collective_bridges_carb import (
                    prewarm_carb_bridge_ops,
                )

                prewarm_carb_bridge_ops(
                    warm_tp,
                    bf16_router=router_bf16,
                    fuse_b1_topk=(do_b1 and fuse_b1_tk),
                    fuse_b2_direct_qkv=(do_qkvg and fuse_b2_dqkv),
                    overlap_b2_epi=(do_qkvg and ovl_b2),
                )

        # Gate all Wave-8 / Wave-9 runtime dispatch flags on prewarm_ok so forward() can NEVER
        # trigger lazy cpu_export_jax_op inside torch.compile (#1454).
        qkv_epi_ready = prewarm_ok and eff_bridge_qkv_epi
        for idx_off, layer_idx in enumerate(range(self.start_layer, self.end_layer)):
            lyr = self.model.layers[layer_idx]
            lyr._w8_bridge_qkv_epi = qkv_epi_ready
            lyr.self_attn._w8_bridge_qkv_epi = qkv_epi_ready
            lyr._w9_b1_moe_b2_superkernel = bool(b1_moe_b2_layer_flags[idx_off])
        self.model._w9_m2m_supports_chip_sh = m2m_supports_chip_sh
        self.model._w8_fuse_final_norm = (
            prewarm_ok and fuse_final_norm and (mode in (2, 3, 4, 5, 6))
        )
        self.model._w8_tok_sharded_bridges = prewarm_ok and tok_sharded
        self.model._w8_all_layers_tok_sharded_ready = prewarm_ok and all_tok_sh_ready
        self.model._w8_tok_sharded_batches = (
            tuple(sorted(tok_sh_common)) if (prewarm_ok and all_tok_sh_ready) else ()
        )
        self.model._w9_chip_sharded_bridges = prewarm_ok and chip_sharded
        self.model._w9_all_layers_chip_sharded_ready = prewarm_ok and all_chip_sh_ready
        self.model._w9_chip_sharded_batches = (
            chip_sh_batches if (prewarm_ok and all_chip_sh_ready) else ()
        )
        self.model._w9_chip_sharded_tp = (
            warm_tp if (prewarm_ok and all_chip_sh_ready) else 0
        )
        self.model._w8_pallas_embed_tp = (
            emb_tp if (prewarm_ok and can_pallas_emb) else 0
        )
        self.model._w8_pallas_embed_enabled = bool(prewarm_ok and can_pallas_emb)
        self.model._w18_fuse_l0_rpad_ready = bool(
            prewarm_ok
            and can_fuse_l0_base
            and eff_b1_moe_b2_super
            and all_chip_sh_ready
        )
        self.model._w18_fuse_l0_rep_b16_ready = bool(
            prewarm_ok and can_fuse_l0_base and all_rep_ready
        )
        self.model._w20_step_c_k2_chip_ready = bool(
            prewarm_ok
            and step_c_k2_cfgs
            and eff_b1_moe_b2_super
            and all_chip_sh_ready
        )
        self.model._w20_step_c_k2_rep_b16_ready = bool(
            prewarm_ok and step_c_k2_cfgs and all_rep_ready
        )
        self.model._w75_step_c_kn_state = kn_state_obj
        self.model._w75_step_c_kn_ready = bool(prewarm_ok and kn_state_obj is not None)

    def _log_decode_batch_cap_status(self) -> None:
        """Log active fused/bridge decode batch caps and warn if configured buckets exceed them."""
        fused_batches_set: set[int] = set()
        for layer_idx in range(self.start_layer, self.end_layer):
            mlp = self.model.layers[layer_idx].mlp
            if mlp.__dict__.get("_fused_decode_op") is not None:
                fused_batches_set.update(mlp.__dict__.get("_fused_decode_batches", ()))
        fused_decode_batches = tuple(sorted(fused_batches_set))

        dec_max_tok = _decode_max_tokens()
        br_max_tok = _decode_bridge_max_tokens()
        explicit_br_cap = int(
            _env_get("SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS", 0) or 0
        )
        chip_br_max_tok = (
            br_max_tok if explicit_br_cap > 0 else max(br_max_tok, dec_max_tok)
        )
        col_bridges = int(self.model.__dict__.get("_decode_col_bridges", 0) or 0)
        chip_sh_batches = tuple(
            self.model.__dict__.get("_w9_chip_sharded_batches", ())
        )
        step_c_kn_ready = bool(self.model.__dict__.get("_w75_step_c_kn_ready", False))
        if not fused_decode_batches and col_bridges <= 0 and not step_c_kn_ready:
            return

        logger.info(
            "Muse decode batch caps: fused_decode_batches=%s, chip_sharded_batches=%s, "
            "decode_max_tokens=%d, bridge_max_tokens=%d, chip_br_max_tok=%d, step_c_kn_ready=%s",
            fused_decode_batches,
            chip_sh_batches,
            dec_max_tok,
            br_max_tok,
            chip_br_max_tok,
            step_c_kn_ready,
        )

        from sglang.srt.runtime_context import get_exec, get_schedule

        try:
            sched = get_schedule()
            ex = get_exec()
            par = get_parallel()
        except Exception:
            return
        ex_graph = getattr(ex, "graph", None) or ex
        attn_dp = max(int(getattr(par, "attn_dp_size", 1) or 1), 1)
        tcbs = getattr(ex_graph, "tpu_compile_bs", None) or getattr(
            ex, "tpu_compile_bs", None
        )
        tcmb = getattr(ex_graph, "torch_compile_max_bs", None) or getattr(
            ex, "torch_compile_max_bs", None
        )
        mrr = getattr(sched, "max_running_requests", None)

        candidates: list[int] = []
        if tcbs:
            candidates.extend(int(b) for b in tcbs if int(b) > 0)
        else:
            if tcmb is not None and int(tcmb) > 0:
                candidates.append(int(tcmb))
            elif mrr is not None and int(mrr) > 0:
                candidates.append(max(int(mrr) // attn_dp, 1))
        if not candidates:
            return

        use_chip_br = bool(
            self.model.__dict__.get("_w9_chip_sharded_bridges", False)
            and self.model.__dict__.get("_w9_all_layers_chip_sharded_ready", False)
        )
        if step_c_kn_ready or use_chip_br:
            eff_cap = min(dec_max_tok, chip_br_max_tok)
        elif col_bridges > 0:
            eff_cap = min(dec_max_tok, br_max_tok)
        else:
            eff_cap = (
                max(fused_decode_batches) if fused_decode_batches else dec_max_tok
            )

        uncapped = sorted({b for b in candidates if b > eff_cap})
        if not uncapped:
            return

        max_uncapped = uncapped[-1]
        hints: list[str] = []
        if max_uncapped >= 512 and dec_max_tok < 512:
            hints.append("SGLANG_TPU_MUSE_DECODE_B512=1")
        elif max_uncapped > 256 and dec_max_tok < 384:
            hints.append("SGLANG_TPU_MUSE_DECODE_B384=1")
        if col_bridges > 0 and (
            (use_chip_br and chip_br_max_tok < max_uncapped)
            or ((not use_chip_br) and br_max_tok < max_uncapped)
        ):
            target_br = 512 if max_uncapped >= 512 else 384
            hints.append(f"SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS={target_br}")
        hint_str = (
            " / ".join(hints)
            if hints
            else "SGLANG_TPU_MUSE_DECODE_B384=1 / SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS=384"
        )
        logger.warning(
            "Muse decode batch bucket(s) %s exceed active fused/bridge cap %d "
            "(fused_decode_batches=%s, chip_br_max_tok=%d) and will silently fall back "
            "to unfused per-layer ops! Enable with: %s",
            uncapped,
            eff_cap,
            fused_decode_batches,
            chip_br_max_tok,
            hint_str,
        )

    def _prepare_step_c_kn_state(
        self,
        *,
        warm_tp: int,
        rpa_m_raw: str,
        step_c_cfgs: tuple,
        eff_b1_moe_b2_super: bool,
        all_chip_sh_ready: bool,
        fuse_l61_pw,
        quest_pw_ok: bool,
        q_top_k_pw: int,
        _force_host_bounce: Optional[bool] = None,
    ) -> tuple[Optional[dict], list[tuple]]:
        """Stack contiguous K=N weight families zero-copy (freeing old buffers) and build prewarm configs."""
        kn_flag = getattr(tpu_envs, "SGLANG_TPU_MUSE_DECODE_STEP_C_KN", None)
        if kn_flag is None or not bool(kn_flag.get()):
            return None, []
        if not step_c_cfgs:
            return _kn_unarmed("no Step (c) prewarm configs")
        if not (eff_b1_moe_b2_super and all_chip_sh_ready):
            return _kn_unarmed(
                f"b1_moe_b2 superkernel={eff_b1_moe_b2_super}, "
                f"chip-sharded ready={all_chip_sh_ready}"
            )
        if self.model._capture_slots_by_layer:
            return _kn_unarmed("hidden-state capture layers are set")
        pk = getattr(self.model, "prefill_kernels", None)
        if pk is not None and (
            bool(getattr(pk, "eplb_calib_active", False))
            or getattr(pk, "eplb_controller", None) is not None
        ):
            return _kn_unarmed("online EPLB calibration/controller is active")
        def _is_kn_eligible_layer(lyr_obj) -> bool:
            if "_w9_step_c_vecs_f32_chip" not in lyr_obj._buffers:
                return False
            m_obj = getattr(lyr_obj, "mlp", None)
            if m_obj is None:
                return False
            fmode = str(m_obj.__dict__.get("_fused_decode_mode", ""))
            if fmode in ("fp8_sparse", "sparse_fp8") or ("_fused_decode_fp8_s1" in m_obj._buffers):
                return False
            ex_obj = getattr(m_obj, "experts", None)
            w13_obj = getattr(ex_obj, "w13_weight", None) if ex_obj is not None else None
            if w13_obj is not None and w13_obj.dtype in (
                torch.float8_e4m3fn,
                torch.float8_e5m2,
                torch.bfloat16,
                torch.float16,
            ):
                return False
            return True

        use_l61 = (
            self.pp_group.is_last_rank
            and fuse_l61_pw is not None
            and bool(fuse_l61_pw.get())
        )
        use_fnorm_last = bool(use_l61 and getattr(self.model, "norm", None) is not None)
        kn_start = self.start_layer
        kn_end = self.end_layer if use_fnorm_last else (self.end_layer - (2 if use_l61 else 1))
        while kn_start < kn_end and not _is_kn_eligible_layer(self.model.layers[kn_start]):
            kn_start += 1
        if (
            use_fnorm_last
            and kn_end == self.end_layer
            and kn_end - 1 > kn_start
            and not _is_kn_eligible_layer(self.model.layers[kn_end - 1])
        ):
            use_fnorm_last = False
            kn_end = self.end_layer - 1
        while kn_end - 1 > kn_start and not _is_kn_eligible_layer(self.model.layers[kn_end - 1]):
            kn_end -= 1
        kn_k = kn_end - kn_start
        n_kv = (kn_k - 1) if use_fnorm_last else kn_k
        if kn_k < 4:
            return _kn_unarmed(f"only {kn_k} layers in [start, end)")
        kn_layers = [self.model.layers[kn_start + i] for i in range(kn_k)]
        next_attns = [self.model.layers[kn_start + i + 1].self_attn for i in range(n_kv)]
        next_lns = [self.model.layers[kn_start + i + 1].input_layernorm for i in range(n_kv)]

        scalar_cfg = self.model._step_c_kn_scalar_cfg(
            kn_layers, next_lns, next_attns, final_norm_only_last=use_fnorm_last
        )
        if scalar_cfg is None:
            return _kn_unarmed("per-layer norm/attention scalars differ")

        swa_rope = ful_rope = sw_swa = rm_swa = rm_ful = None
        # Seed SWA/Full KV pool ordinals across all leading layers [start_layer..kn_start]
        # so next_attns (layers[kn_start+1..]) align with SWAKVPool.layers_mapping even when
        # leading FP8 boundary layers (e.g. L0 under QUANT_BOUNDARY_MOE_FP4=0) are trimmed.
        swa_ord = 0
        ful_ord = 0
        sw0_raw = getattr(self.model.layers[kn_start].self_attn.attn, "sliding_window_size", None)
        for ord_idx in range(self.start_layer, kn_start + 1):
            sw_ord_raw = getattr(self.model.layers[ord_idx].self_attn.attn, "sliding_window_size", None)
            if sw_ord_raw is not None and sw_ord_raw > 0:
                swa_ord += 1
            else:
                ful_ord += 1
        meta_rows: list[tuple[int, int, int, int]] = []
        for na in next_attns:
            sw_raw = getattr(na.attn, "sliding_window_size", None)
            is_swa = sw_raw is not None and sw_raw > 0
            hr = na.rotary_emb is not None
            rm = _resolve_step_c_layer_rpa_mode(
                rpa_m_raw,
                is_swa=is_swa,
                full_layer_ord=getattr(na, "_w9_full_layer_ord", None),
                num_full_layers=getattr(na, "_w9_num_full_layers", 0),
            )
            if is_swa:
                sw_val = int(sw_raw) + 1
                if sw_swa is None:
                    sw_swa, swa_rope, rm_swa = sw_val, hr, rm
                elif (sw_val, hr, rm) != (sw_swa, swa_rope, rm_swa):
                    return _kn_unarmed("SWA layers differ in window/rope/rpa mode")
                meta_rows.append((0, swa_ord, 0, int(hr)))
                swa_ord += 1
            else:
                if rm_ful is None:
                    ful_rope, rm_ful = hr, rm
                elif (hr, rm) != (ful_rope, rm_ful):
                    return _kn_unarmed("Full layers differ in rope/rpa mode")
                meta_rows.append((1, ful_ord, ful_ord, int(hr)))
                ful_ord += 1
        if swa_rope is None:
            swa_rope, rm_swa = False, rm_ful
        if ful_rope is None:
            ful_rope, rm_ful = False, rm_swa

        mlp0 = kn_layers[0].mlp
        bf16_router = resolve_kn_weight(mlp0, "_w7_wrouter_km").dtype == torch.bfloat16
        layer_reps = [
            int(lyr.mlp.__dict__.get("_fused_decode_num_replicas", 0))
            for lyr in kn_layers
        ]
        num_rep = max(layer_reps, default=0)
        has_spec = bool(mlp0.__dict__.get("_fused_decode_has_spec_slot", False))
        cost_mode = str(mlp0.__dict__.get("_fused_decode_replica_cost_mode", "tiles"))
        has_fp = any(mlp0._free_params_for_batch(b) is not None for b in (32, 64, 128, 256, 384, 512))
        for lyr, r_l in zip(kn_layers, layer_reps):
            m = lyr.mlp
            if (
                (resolve_kn_weight(m, "_w7_wrouter_km").dtype == torch.bfloat16) != bf16_router
                or r_l not in (0, num_rep)
                or bool(m.__dict__.get("_fused_decode_has_spec_slot", False)) != has_spec
                or str(m.__dict__.get("_fused_decode_replica_cost_mode", "tiles")) != cost_mode
                or ("_w9_step_c_vecs_f32_chip" not in lyr._buffers)
            ):
                return _kn_unarmed("MoE router/replica/spec config or Step (c) vecs differ")

        v0 = kn_layers[0]._buffers["_w9_step_c_vecs_f32_chip"]
        vc_cols = int(v0.reshape(-1).shape[0])
        emb_obj = getattr(self.model, "embed_tokens", None)
        emb_w = getattr(emb_obj, "weight", None) if emb_obj is not None else None
        l0_lyr = kn_layers[0]
        l0_ln = l0_lyr.input_layernorm
        l0_attn = l0_lyr.self_attn
        l0_vecs_row = None
        l0_first_armed = False
        # Arm L0 fold into kn on both TP=8 and TP=16 (with 1-gear L0 SWA & scoped L0 body bypass on TP=16 8K+).
        if (
            warm_tp in (8, 16)
            and self.pp_group.is_first_rank
            and kn_start == 0
            and emb_w is not None
            and int(emb_w.shape[1]) % 1024 == 0
            and sw0_raw is not None
            and sw0_raw > 0
            and (int(sw0_raw) + 1) == sw_swa
            and (l0_attn.rotary_emb is not None) == swa_rope
            and _resolve_step_c_layer_rpa_mode(
                rpa_m_raw,
                is_swa=True,
                full_layer_ord=getattr(l0_attn, "_w9_full_layer_ord", None),
                num_full_layers=getattr(l0_attn, "_w9_num_full_layers", 0),
            )
            == rm_swa
            and has_kn_weight(l0_attn, "_w7_wqkv_w8k")
            and has_kn_weight(l0_attn, "_w7_wgate_w8k")
            and "_w7_sqkv" in l0_attn._buffers
            and "_w7_sgate" in l0_attn._buffers
            and l0_ln.gain() is not None
            and (
                float(l0_ln.eps),
                bool(l0_ln.scale_input),
                float(l0_attn.norm_eps),
                float(l0_attn.query_scale),
            )
            == scalar_cfg[8:12]
            and float(l0_attn.attn.scaling) == scalar_cfg[12]
            and (
                float(getattr(l0_attn.attn, "k_scale_float", None) or 1.0),
                float(getattr(l0_attn.attn, "v_scale_float", None) or 1.0),
            )
            == (
                float(getattr(next_attns[0].attn, "k_scale_float", None) or 1.0),
                float(getattr(next_attns[0].attn, "v_scale_float", None) or 1.0),
            )
        ):
            l0_vecs_row = self.model._pack_step_c_vecs_f32_torch(
                l0_lyr, l0_ln, l0_attn, replicated=False
            )
            if (
                l0_vecs_row is not None
                and int(l0_vecs_row.reshape(-1).shape[0]) == vc_cols
            ):
                l0_first_armed = True
                meta_rows = [
                    (0, 0, 0, 1 if l0_attn.rotary_emb is not None else 0),
                    *meta_rows,
                ]

        def _stack_buf(
            stack_name: str,
            items: list[tuple],
            *,
            sync_after: bool = False,
            host_bounce: Optional[bool] = None,
            keep_first: bool = False,
        ) -> Optional[torch.Tensor]:
            if not items or any(t is None for _, _, t, _ in items):
                return None
            t0 = items[0][2]
            if any(t.shape != t0.shape or t.dtype != t0.dtype for _, _, t, _ in items):
                return None
            t0_shape = tuple(t0.shape)
            t0_dtype = t0.dtype
            dev = t0.device
            total_bytes = len(items) * int(t0.numel()) * int(t0.element_size())
            del t0
            eff_bounce = _force_host_bounce if host_bounce is None else host_bounce
            fp4_x2_dt = getattr(torch, "float4_e2m1fn_x2", None)
            is_fp4_x2 = fp4_x2_dt is not None and t0_dtype == fp4_x2_dt
            use_bounce = (
                bool(eff_bounce)
                if eff_bounce is not None
                else (dev.type == "tpu" and (total_bytes >= 1024**3 or is_fp4_x2))
            )
            stack_attr = f"_w76_kn_{stack_name}"

            def _clear_item(
                idx: int,
                owner_mod,
                key: str,
                old_t: torch.Tensor,
                is_param: bool,
                keep_ref: Optional[torch.Tensor],
            ) -> None:
                if keep_first and idx == 0:
                    return
                owner_mod.__dict__.setdefault("_w76_kn_slices", {})[key] = (
                    self.model,
                    stack_attr,
                    idx,
                )
                if is_param:
                    param = getattr(owner_mod, key)
                    old_data = param.data
                    stub = torch.empty(0, dtype=old_data.dtype, device=old_data.device)
                    param.data = stub
                    _free_replaced_storage(old_data, stub)
                else:
                    pk_attr = (
                        "wpool"
                        if key == "_w8_wpre_pair_w8k"
                        else ("wunpool" if key == "_w9_wpost_pair_w8k" else None)
                    )
                    if (
                        pk_attr is not None
                        and pk is not None
                        and hasattr(pk, "weights")
                        and int(pk.start) <= (kn_start + idx) < int(pk.end)
                    ):
                        pk_w = pk.weights[(kn_start + idx) - int(pk.start)]
                        pk_buf = getattr(pk_w, "_buffers", {}).get(pk_attr)
                        if isinstance(pk_buf, torch.Tensor):
                            old_ptr = int(old_t.untyped_storage().data_ptr())
                            if pk_buf is old_t or (
                                old_ptr != 0
                                and old_ptr == int(pk_buf.untyped_storage().data_ptr())
                            ):
                                pk_w.__dict__.setdefault("_w76_kn_slices", {})[pk_attr] = (
                                    self.model,
                                    stack_attr,
                                    idx,
                                )
                                pk_w._buffers[pk_attr] = None
                    owner_mod._buffers[key] = None
                    _free_replaced_storage(
                        old_t,
                        keep_ref
                        if keep_ref is not None
                        else torch.empty(0, dtype=old_t.dtype, device=old_t.device),
                    )

            if use_bounce:
                # Zero-peak-HBM host bounce (#13409/#13410/#13576): copy each layer's weight to CPU
                # and free its device storage before uploading the contiguous offset-0 stack.
                # Stagger 1 rank/host (n_waves=8 on 8-rank hosts -> <=30 GiB TP=8 / <=15 GiB TP=16)
                # using the pure-CPU gloo group so TPU SparseCore collectives are never invoked.
                # Freed host pages go back to the OS before the barrier: the allocator otherwise
                # keeps each finished rank's staging buffer and 8 ranks/host hit the cgroup limit.
                import gc

                from sglang_tpu.host_heap_trim import trim_host_heap

                dist_on = (
                    torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                )
                my_rank = torch.distributed.get_rank() if dist_on else 0
                world_sz = torch.distributed.get_world_size() if dist_on else 1
                cpu_pg = None
                if dist_on:
                    try:
                        from sglang.srt.distributed.parallel_state import (
                            get_world_group,
                        )

                        cpu_pg = getattr(get_world_group(), "cpu_group", None)
                    except Exception:
                        cpu_pg = None
                    if cpu_pg is None and torch.distributed.get_backend() == "gloo":
                        cpu_pg = torch.distributed.group.WORLD
                n_waves = (
                    (8 if world_sz >= 8 else (4 if world_sz >= 4 else 1))
                    if cpu_pg is not None
                    else 1
                )
                stacked: Optional[torch.Tensor] = None
                trim_host_heap(f"{stack_attr} host bounce start")
                for wave in range(n_waves):
                    if not dist_on or (my_rank % n_waves) == wave:
                        host_buf = torch.empty(
                            (len(items), *t0_shape), dtype=t0_dtype, device="cpu"
                        )
                        for idx in range(len(items)):
                            owner_mod, key, old_t, is_param = items[idx]
                            host_buf[idx].copy_(old_t.detach().cpu())
                            items[idx] = None
                            _clear_item(idx, owner_mod, key, old_t, is_param, None)
                            del old_t
                        items.clear()
                        if dev.type == "tpu":
                            torch.accelerator.synchronize()
                        stacked = host_buf.to(dev)
                        if dev.type == "tpu":
                            torch.accelerator.synchronize()
                        del host_buf
                        gc.collect()
                        trim_host_heap(f"{stack_attr} host bounce")
                    if cpu_pg is not None and n_waves > 1:
                        torch.distributed.barrier(group=cpu_pg)
                assert stacked is not None
                self.model.register_buffer(stack_attr, stacked, persistent=False)
                return stacked

            if is_fp4_x2:
                from sglang_tpu.fp4_moe import _materialize_packed_fp4

                u8_stacked = torch.stack(
                    [t.view(torch.uint8) for _, _, t, _ in items], dim=0
                ).contiguous()
                stacked = _materialize_packed_fp4(u8_stacked)
                _free_replaced_storage(u8_stacked, stacked)
                del u8_stacked
            else:
                stacked = torch.stack([t for _, _, t, _ in items], dim=0).contiguous()
            self.model.register_buffer(stack_attr, stacked, persistent=False)
            for idx, (owner_mod, key, old_t, is_param) in enumerate(items):
                _clear_item(idx, owner_mod, key, old_t, is_param, stacked)
            items.clear()
            if sync_after and stacked.device.type == "tpu":
                torch.accelerator.synchronize()
            return stacked

        wo_items = [(l.self_attn, "_o_proj_w8k", resolve_kn_weight(l.self_attn, "_o_proj_w8k"), False) for l in kn_layers]
        wpre_items = [(l.mlp, "_w8_wpre_pair_w8k", resolve_kn_weight(l.mlp, "_w8_wpre_pair_w8k"), False) for l in kn_layers]
        wrtr_items = [(l.mlp, "_w7_wrouter_km", resolve_kn_weight(l.mlp, "_w7_wrouter_km"), False) for l in kn_layers]
        # Per layer, like the B=1 decode path: FP8-checkpoint layers carry an NVFP4 shadow,
        # native-FP4 layers decode from the expert weights themselves.
        has_shadow = [has_kn_weight(l.mlp, "_decode_fp4_w1") for l in kn_layers]

        def _expert_items(shadow_key: str, expert_key: str) -> list:
            return [
                (l.mlp, shadow_key, resolve_kn_weight(l.mlp, shadow_key), False)
                if sh
                else (l.mlp.experts, expert_key, resolve_kn_weight(l.mlp.experts, expert_key), True)
                for l, sh in zip(kn_layers, has_shadow)
            ]

        w1_items = _expert_items("_decode_fp4_w1", "w13_weight")
        s1_items = _expert_items("_decode_fp4_s1", "w13_weight_scale")
        w2_items = _expert_items("_decode_fp4_w2", "w2_weight")
        s2_items = _expert_items("_decode_fp4_s2", "w2_weight_scale")
        wpost_items = [(l.mlp, "_w9_wpost_pair_w8k", resolve_kn_weight(l.mlp, "_w9_wpost_pair_w8k"), False) for l in kn_layers]
        attn_items_src = [l0_attn, *next_attns] if l0_first_armed else next_attns
        wqkv_items = [(na, "_w7_wqkv_w8k", resolve_kn_weight(na, "_w7_wqkv_w8k"), False) for na in attn_items_src]
        wgate_items = [(na, "_w7_wgate_w8k", resolve_kn_weight(na, "_w7_wgate_w8k"), False) for na in attn_items_src]
        rep_layers = [l for l, r_l in zip(kn_layers, layer_reps) if r_l > 0]
        full_rep_layers = num_rep > 0 and len(rep_layers) == len(kn_layers)
        rep_groups = (
            [
                ("rep_w1", [(l.mlp, "_fused_decode_rep_w1", resolve_kn_weight(l.mlp, "_fused_decode_rep_w1"), False) for l in rep_layers], True),
                ("rep_s1", [(l.mlp, "_fused_decode_rep_s1", resolve_kn_weight(l.mlp, "_fused_decode_rep_s1"), False) for l in rep_layers], False),
                ("rep_w2", [(l.mlp, "_fused_decode_rep_w2", resolve_kn_weight(l.mlp, "_fused_decode_rep_w2"), False) for l in rep_layers], True),
                ("rep_s2", [(l.mlp, "_fused_decode_rep_s2", resolve_kn_weight(l.mlp, "_fused_decode_rep_s2"), False) for l in rep_layers], False),
                *(
                    [("rep_meta", [(l.mlp, "_fused_decode_replica_meta", resolve_kn_weight(l.mlp, "_fused_decode_replica_meta"), False) for l in rep_layers], False)]
                    if full_rep_layers
                    else []
                ),
            ]
            if num_rep > 0
            else []
        )
        rep_meta_items = (
            [(l.mlp, "_fused_decode_replica_meta", resolve_kn_weight(l.mlp, "_fused_decode_replica_meta"), False) for l in rep_layers]
            if (num_rep > 0 and not full_rep_layers)
            else []
        )
        spec_items = (
            [(l.mlp, "_fused_decode_spec_slot", resolve_kn_weight(l.mlp, "_fused_decode_spec_slot"), False) for l in kn_layers]
            if has_spec
            else []
        )

        # Validate shapes/dtypes upfront across all required groups before mutating any storage.
        required_groups = [
            wo_items, wpre_items, wrtr_items, w1_items, s1_items, w2_items, s2_items,
            wpost_items, wqkv_items, wgate_items,
            *(grp for _, grp, _ in rep_groups),
            *([rep_meta_items] if rep_meta_items else []),
            *([spec_items] if has_spec else []),
        ]
        for grp in required_groups:
            missing = [i for i, (_, _, t, _) in enumerate(grp) if t is None]
            if missing:
                return _kn_unarmed(
                    f"weight {grp[missing[0]][1]} is missing on layer {kn_start + missing[0]}"
                )
            t0 = grp[0][2]
            for i, (_, key, t, _) in enumerate(grp):
                if t.shape != t0.shape or t.dtype != t0.dtype:
                    return _kn_unarmed(
                        f"weight {key} on layer {kn_start + i} is {tuple(t.shape)} {t.dtype}, "
                        f"layer {kn_start} {grp[0][1]} is {tuple(t0.shape)} {t0.dtype}"
                    )

        w1_stack = _stack_buf("w1_stack", w1_items, sync_after=True)
        w2_stack = _stack_buf("w2_stack", w2_items, sync_after=True)
        s1_stack = _stack_buf("s1_stack", s1_items)
        s2_stack = _stack_buf("s2_stack", s2_items)
        wo_stack = _stack_buf("wo_stack", wo_items)
        w_pre_stack = _stack_buf("w_pre_stack", wpre_items)
        w_rtr_stack = _stack_buf("w_rtr_stack", wrtr_items)
        w_post_stack = _stack_buf("w_post_stack", wpost_items)
        w_qkv_stack = _stack_buf("w_qkv_stack", wqkv_items, keep_first=l0_first_armed)
        w_gate_stack = _stack_buf("w_gate_stack", wgate_items, keep_first=l0_first_armed)

        wo_tp2_items = [(l.self_attn, "_w9_wo_tp2_w8k", resolve_kn_weight(l.self_attn, "_w9_wo_tp2_w8k"), False) for l in kn_layers]
        wo_tp2_stack = (
            _stack_buf("wo_tp2_stack", wo_tp2_items)
            if all(t is not None for _, _, t, _ in wo_tp2_items)
            else None
        )

        rep_tail: tuple[torch.Tensor, ...] = ()
        if num_rep > 0:
            rep_tail = tuple(
                _stack_buf(nm, grp, sync_after=do_sync)
                for nm, grp, do_sync in rep_groups
            )
            if not full_rep_layers:
                meta_cols = int(rep_meta_items[0][2].shape[1])
                rep_meta_cpu = torch.full(
                    (kn_k, 5, meta_cols), -1, dtype=torch.int32
                )
                next_rep_lid = 0
                for idx_l, (lyr, r_l) in enumerate(zip(kn_layers, layer_reps)):
                    if r_l <= 0:
                        continue
                    old_meta = resolve_kn_weight(lyr.mlp, "_fused_decode_replica_meta")
                    rep_meta_cpu[idx_l, :4, :].copy_(old_meta.detach().cpu().to(torch.int32))
                    rep_meta_cpu[idx_l, 4, :].fill_(next_rep_lid)
                    next_rep_lid += 1
                rep_meta_stack = rep_meta_cpu.to(device=v0.device, copy=True)
                self.model.register_buffer(
                    "_w76_kn_rep_meta", rep_meta_stack, persistent=False
                )
                rep_tail = (*rep_tail, rep_meta_stack)

        spec_slot_stack = (
            _stack_buf("spec_slot_stack", spec_items) if has_spec else None
        )

        vecs_off = 1 if l0_first_armed else 0
        vecs_cpu = torch.zeros((kn_k + vecs_off, 2, vc_cols), dtype=torch.float32)
        if l0_first_armed and l0_vecs_row is not None:
            vecs_cpu[0, 0, :].copy_(
                l0_vecs_row.detach().cpu().reshape(-1).float()
            )
        for i, lyr in enumerate(kn_layers):
            vecs_cpu[vecs_off + i, 0, :].copy_(
                lyr._buffers["_w9_step_c_vecs_f32_chip"]
                .detach()
                .cpu()
                .reshape(-1)
                .float()
            )
            vecs_cpu[vecs_off + i, 1, :256].copy_(
                lyr.mlp._bias_2d().detach().cpu().reshape(-1).float()
            )
        vecs_stack = vecs_cpu.to(device=v0.device, copy=True)
        self.model.register_buffer("_w76_kn_vecs_stack", vecs_stack, persistent=False)

        layer_meta_i32 = torch.tensor(meta_rows, dtype=torch.int32).to(
            device=v0.device, copy=True
        )
        self.model.register_buffer(
            "_w76_kn_layer_meta_i32", layer_meta_i32, persistent=False
        )
        rm_ful_opts = [rm_ful]
        if quest_pw_ok and ful_ord > 0:
            rm_fq = _with_quest_rpa_mode(rm_ful, is_swa=False, quest_top_k=q_top_k_pw)
            if rm_fq not in rm_ful_opts:
                rm_ful_opts.append(rm_fq)

        kn_pw_cfgs: list[tuple] = []
        seen_pack_pw: set[tuple[bool, bool, bool]] = set()
        for sc_item in step_c_cfgs:
            eff_bd4 = len(sc_item) >= 4 and bool(sc_item[3])
            eff_d2 = bool(sc_item[1]) and not eff_bd4
            has_q = len(sc_item) >= 5 and bool(sc_item[4])
            seen_pack_pw.add((eff_d2, eff_bd4, has_q))
        final_eps_kn = float(self.model.norm.eps) if use_fnorm_last else 1e-5
        final_scale_in_kn = bool(self.model.norm.scale_input) if use_fnorm_last else False
        for eff_d2, eff_bd4, has_q in sorted(seen_pack_pw):
            for rm_f_v in rm_ful_opts:
                if has_q and ("quest" not in rm_f_v.lower() or "noquest" in rm_f_v.lower()):
                    continue
                for lb_kn in (False, True):
                    cfg_row_kn = (
                        rm_swa,
                        rm_f_v,
                        swa_rope,
                        ful_rope,
                        sw_swa,
                        has_q,
                        eff_d2,
                        eff_bd4,
                        lb_kn,
                        scalar_cfg,
                    )
                    if use_fnorm_last:
                        cfg_row_kn = (*cfg_row_kn, True, final_eps_kn, final_scale_in_kn)
                    kn_pw_cfgs.append(cfg_row_kn)

        fp_stacks_by_b: dict[int, torch.Tensor] = {}
        if has_fp:
            cand_batches = {8, 16, 32, 64, 128, 256, 384, 512}
            for b_name in getattr(mlp0, "_buffers", ()):
                if b_name.startswith("_fused_decode_free_params_b"):
                    suffix = b_name[len("_fused_decode_free_params_b") :]
                    if suffix.isdigit():
                        cand_batches.add(int(suffix))
            for b_tok in sorted(cand_batches):
                fp_list = [lyr.mlp._free_params_for_batch(b_tok) for lyr in kn_layers]
                if all(fp is not None for fp in fp_list):
                    fp_b = (
                        torch.stack(
                            [fp.detach().cpu().reshape(4).float() for fp in fp_list],
                            dim=0,
                        )
                        .contiguous()
                        .to(device=v0.device, copy=True)
                    )
                    self.model.register_buffer(
                        f"_w76_kn_fp_stack_b{int(b_tok)}", fp_b, persistent=False
                    )
                    fp_stacks_by_b[int(b_tok)] = fp_b

        na0 = next_attns[0].attn
        kn_state = dict(
            tp=warm_tp,
            start_layer=kn_start,
            kn_end=kn_end,
            k_layers=kn_k,
            rank=mlp0._fused_decode_rank,
            layer_meta_i32=layer_meta_i32,
            expected_meta_rows=tuple(meta_rows),
            wo_stack=wo_stack,
            wo_tp2_stack=wo_tp2_stack,
            w_pre_stack=w_pre_stack,
            w_rtr_stack=w_rtr_stack,
            w1_stack=w1_stack,
            s1_stack=s1_stack,
            w2_stack=w2_stack,
            s2_stack=s2_stack,
            w_post_stack=w_post_stack,
            w_qkv_stack=w_qkv_stack,
            w_gate_stack=w_gate_stack,
            vecs_stack=vecs_stack,
            rep_tail=rep_tail,
            spec_slot_stack=spec_slot_stack,
            fp_stacks_by_b=fp_stacks_by_b,
            bf16_router=bf16_router,
            num_replicas=num_rep,
            has_spec_slot=has_spec,
            replica_cost_mode=cost_mode,
            has_free_params=has_fp,
            has_rope_any=bool(swa_rope or ful_rope),
            swa_has_rope=swa_rope,
            ful_has_rope=ful_rope,
            sw_swa=sw_swa,
            rm_swa=rm_swa,
            rm_ful_opts=tuple(rm_ful_opts),
            scalar_cfg=scalar_cfg,
            k_scale=float(getattr(na0, "k_scale_float", None) or 1.0),
            v_scale=float(getattr(na0, "v_scale_float", None) or 1.0),
            final_norm_only_last=use_fnorm_last,
            final_eps=final_eps_kn,
            final_scale_input=final_scale_in_kn,
            l0_attn_first=l0_first_armed,
        )
        logger.info(
            "[STEP_C_KN] armed: K=%d layers=[%d..%d] fnorm=%s l0_first=%s shadow_fp4_layers=%d prewarm_cfgs=%d",
            kn_k,
            kn_start,
            kn_end - 1,
            use_fnorm_last,
            l0_first_armed,
            sum(has_shadow),
            len(kn_pw_cfgs),
        )
        return kn_state, kn_pw_cfgs

    def _finalize_decode_replica_banks(self, *, compact_k256: bool) -> None:
        """Convert pending checkpoint replica slices into device FP4 or FP8 replica banks."""
        spec_slots_map = self.__dict__.pop("_decode_spec_home_slots", None) or {}
        if spec_slots_map:
            parallel = get_parallel()
            spec_owner = int(parallel.moe_ep_rank)
            manual_slot = int(
                _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_HOME_SLOT", -1)
            )
            e_owner = self.text_config.num_local_experts // max(1, parallel.moe_ep_size)
            for layer_idx, hot_slots in spec_slots_map.items():
                mlp = self.model.layers[layer_idx].mlp
                if getattr(mlp, "quantized_experts", False) and (
                    "_decode_fp4_w1" in mlp._buffers
                    or mlp.experts.w13_weight.dtype == torch.float4_e2m1fn_x2
                ):
                    slot_val = (
                        manual_slot
                        if 0 <= manual_slot < e_owner
                        else (
                            int(hot_slots[spec_owner])
                            if 0 <= spec_owner < len(hot_slots)
                            else -1
                        )
                    )
                    if 0 <= slot_val < e_owner:
                        dev = mlp.experts.w13_weight.device
                        mlp.register_buffer(
                            "_fused_decode_spec_slot",
                            torch.tensor([slot_val], dtype=torch.int32).to(
                                device=dev, copy=True
                            ),
                            persistent=False,
                        )
        plans = self.__dict__.pop("_decode_replica_plans", None) or {}
        for layer_idx in range(self.start_layer, self.end_layer):
            mlp = self.model.layers[layer_idx].mlp
            raw = mlp.__dict__.pop("_pending_replica_raw", None)
            plan = plans.get(layer_idx)
            if not raw or plan is None:
                continue
            device = mlp.experts.w13_weight.device
            replica_meta = torch.as_tensor(plan.replica_meta, dtype=torch.int32).to(
                device=device, copy=True
            )
            required_fp4 = (
                "w13_weight",
                "w13_weight_scale",
                "w2_weight",
                "w2_weight_scale",
            )
            two_level_pow2 = (
                int(_env_get("SGLANG_TPU_MUSE_KERNEL_FP4_TWO_LEVEL_POW2", 0) or 0) == 1
            )
            if all(key in raw for key in required_fp4):
                w1_k = int(mlp.experts.w13_weight.shape[1])
                s1_blocks = int(mlp.experts.w13_weight_scale.shape[1])
                inferred_block = (
                    (w1_k // s1_blocks)
                    if (s1_blocks > 0 and w1_k % s1_blocks == 0)
                    else 16
                )
                compact_block = (
                    inferred_block
                    if inferred_block > 16
                    else (256 if compact_k256 else 0)
                )
                rep_w1, rep_s1, rep_w2, rep_s2 = _format_nvfp4_replica_bank_from_raw(
                    raw,
                    device=device,
                    compact_k256=(compact_block > 0),
                    compact_block=compact_block,
                    two_level_pow2=two_level_pow2,
                )
                mlp.attach_preloaded_replicas(
                    rep_w1=rep_w1,
                    rep_s1=rep_s1,
                    rep_w2=rep_w2,
                    rep_s2=rep_s2,
                    replica_meta=replica_meta,
                )
                continue
            if "w13_weight" not in raw or "w2_weight" not in raw:
                continue
            has_shadow_fp4 = "_decode_fp4_w1" in mlp._buffers
            if has_shadow_fp4 or mlp.experts.w13_weight.dtype == torch.float4_e2m1fn_x2:
                s1_ref = (
                    mlp._buffers["_decode_fp4_s1"]
                    if has_shadow_fp4
                    else mlp.experts.w13_weight_scale
                )
                block = 4096 // int(s1_ref.shape[1])
                rep_w1, rep_s1, rep_w2, rep_s2 = _format_fp8_raw_to_nvfp4_replica_bank(
                    raw,
                    device=device,
                    block=block,
                    two_level_pow2=(two_level_pow2 and not has_shadow_fp4),
                )
                if has_shadow_fp4:
                    mlp.register_buffer(
                        "_fused_decode_rep_w1", rep_w1, persistent=False
                    )
                    mlp.register_buffer(
                        "_fused_decode_rep_s1", rep_s1, persistent=False
                    )
                    mlp.register_buffer(
                        "_fused_decode_rep_w2", rep_w2, persistent=False
                    )
                    mlp.register_buffer(
                        "_fused_decode_rep_s2", rep_s2, persistent=False
                    )
                    mlp.register_buffer(
                        "_fused_decode_replica_meta", replica_meta, persistent=False
                    )
                else:
                    mlp.attach_preloaded_replicas(
                        rep_w1=rep_w1,
                        rep_s1=rep_s1,
                        rep_w2=rep_w2,
                        rep_s2=rep_s2,
                        replica_meta=replica_meta,
                    )
            elif mlp.experts.w13_weight.dtype == fp8_dtype:
                rep_w1, rep_s1, rep_w2, rep_s2 = _format_fp8_replica_bank_from_raw(
                    raw,
                    device=device,
                    scale_dtype=mlp.experts.w13_weight_scale.dtype,
                )
                mlp.attach_preloaded_replicas(
                    rep_w1=rep_w1,
                    rep_s1=rep_s1,
                    rep_w2=rep_w2,
                    rep_s2=rep_s2,
                    replica_meta=replica_meta,
                )

    def _prepare_w8_sparse_v2_weights(self) -> bool:
        """Prepare optional Cold-Expert W3 (3-bit) and/or 8-MiB contiguous part-major layouts."""
        from sglang.srt.layers.utils import copy_or_rebind_param
        from sglang_tpu.fp8_moe import _free_replaced_storage
        from sglang_tpu.moe.pallas.fused_rs_muse.decode_hbm_breakers import (
            quantize_cold_slots_inplace_torch,
            repack_w1_s1_part_major_torch,
            select_cold_local_slots_np,
        )

        cold_w3 = int(_env_get("SGLANG_TPU_MUSE_DECODE_COLD_W3_EXPERTS", 0))
        cold_mode = (
            str(_env_get("SGLANG_TPU_MUSE_DECODE_COLD_W3_MODE", "inplace"))
            .strip()
            .lower()
        )
        cold_alpha = float(_env_get("SGLANG_TPU_MUSE_DECODE_COLD_W3_ALPHA", 0.75))
        v2_cp = int(_env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_V2_CONTIG_PARTS", 0))
        raw_cp = os.environ.get("SGLANG_TPU_MUSE_KERNEL_DECODE_CONTIG_PARTS", "")
        cp_mode = v2_cp
        if cp_mode == 0 and raw_cp.strip() in ("2", "3"):
            cp_mode = int(raw_cp.strip())
        if cold_w3 <= 0 and cp_mode not in (2, 3):
            return False

        parallel = get_parallel()
        world = parallel.tp_size
        owner = parallel.tp_rank
        e_owner = 256 // world

        counts_by_layer = {}
        stats_path = str(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_STATS_PATH", "")
        ).strip()
        if stats_path and os.path.exists(stats_path):
            try:
                from sglang_tpu.moe.pallas.fused_rs_muse.moe_imbalance_planner import (
                    load_calibration_counts,
                )

                counts_by_layer = load_calibration_counts(
                    stats_path,
                    num_layers=self.config.text_config.num_hidden_layers,
                    num_experts=self.text_config.num_local_experts,
                )
            except Exception as exc:
                logger.warning("Cold-W3 stats load fallback (%s): %s", stats_path, exc)

        mutated_base = False
        w3_errs = []
        for layer_idx in range(self.start_layer, self.end_layer):
            mlp = self.model.layers[layer_idx].mlp
            ex = mlp.experts
            has_shadow = "_decode_fp4_w1" in mlp._buffers
            if not has_shadow and ex.w13_weight.dtype != torch.float4_e2m1fn_x2:
                continue

            if cold_mode == "shadow" and not has_shadow:
                mlp.register_buffer(
                    "_decode_fp4_w1", ex.w13_weight.detach().clone(), persistent=False
                )
                mlp.register_buffer(
                    "_decode_fp4_s1",
                    ex.w13_weight_scale.detach().clone(),
                    persistent=False,
                )
                mlp.register_buffer(
                    "_decode_fp4_w2", ex.w2_weight.detach().clone(), persistent=False
                )
                mlp.register_buffer(
                    "_decode_fp4_s2",
                    ex.w2_weight_scale.detach().clone(),
                    persistent=False,
                )
                has_shadow = True

            w1_t = mlp._buffers["_decode_fp4_w1"] if has_shadow else ex.w13_weight
            s1_t = mlp._buffers["_decode_fp4_s1"] if has_shadow else ex.w13_weight_scale
            w2_t = mlp._buffers["_decode_fp4_w2"] if has_shadow else ex.w2_weight
            s2_t = mlp._buffers["_decode_fp4_s2"] if has_shadow else ex.w2_weight_scale
            if not has_shadow:
                mutated_base = True
                mlp._tpu_v2_extend_fallback = True

            if cold_w3 > 0:
                cold_per_owner = min(e_owner, max(1, cold_w3 // world))
                raw_c = counts_by_layer.get(layer_idx)
                if raw_c is not None:
                    order = _placed_expert_order(
                        f"model.layers.{layer_idx}.mlp.experts.w13_weight",
                        self.text_config.num_local_experts,
                    )
                    placed_c = (
                        raw_c[order.cpu().numpy()] if order is not None else raw_c
                    )
                else:
                    placed_c = (
                        mlp.e_score_correction_bias.detach().float().cpu().numpy()
                    )
                rep_meta = mlp._buffers.get("_fused_decode_replica_meta")
                rep_eids = (
                    tuple(int(x) for x in rep_meta[0].detach().cpu().tolist())
                    if rep_meta is not None
                    else ()
                )
                mask_i32, cold_slots = select_cold_local_slots_np(
                    placed_c,
                    owner=owner,
                    e_local=e_owner,
                    cold_per_owner=cold_per_owner,
                    replicated_eids=rep_eids,
                )
                e1 = quantize_cold_slots_inplace_torch(
                    w1_t, s1_t, cold_slots, alpha=cold_alpha
                )
                e2 = quantize_cold_slots_inplace_torch(
                    w2_t, s2_t, cold_slots, alpha=cold_alpha
                )
                w3_errs.extend((e1, e2))
                mlp.register_buffer(
                    "_fused_decode_w3_mask",
                    torch.tensor([mask_i32], dtype=torch.int32, device=w1_t.device),
                    persistent=False,
                )

            if cp_mode in (2, 3):
                use_dual = cp_mode == 3
                new_w1, new_s1 = repack_w1_s1_part_major_torch(
                    w1_t, s1_t, dual_halves=use_dual
                )
                _wait_for(new_w1, new_s1)
                if has_shadow:
                    mlp.register_buffer("_decode_fp4_w1", new_w1, persistent=False)
                    mlp.register_buffer("_decode_fp4_s1", new_s1, persistent=False)
                else:
                    old_w1 = ex.w13_weight.data
                    old_s1 = ex.w13_weight_scale.data
                    copy_or_rebind_param(ex, "w13_weight", new_w1)
                    copy_or_rebind_param(ex, "w13_weight_scale", new_s1)
                    _free_replaced_storage(old_w1, ex.w13_weight.data)
                    _free_replaced_storage(old_s1, ex.w13_weight_scale.data)
                rep_w1 = mlp._buffers.get("_fused_decode_rep_w1")
                rep_s1 = mlp._buffers.get("_fused_decode_rep_s1")
                if rep_w1 is not None and rep_s1 is not None:
                    n_rw1, n_rs1 = repack_w1_s1_part_major_torch(
                        rep_w1, rep_s1, dual_halves=use_dual
                    )
                    _wait_for(n_rw1, n_rs1)
                    mlp.register_buffer("_fused_decode_rep_w1", n_rw1, persistent=False)
                    mlp.register_buffer("_fused_decode_rep_s1", n_rs1, persistent=False)

            mlp._decode_sparse_v2 = True

        if torch.accelerator.is_available():
            torch.accelerator.synchronize()
        logger.info(
            "Muse Wave-8 sparse_v2 prep: cold_w3=%d (%s, mean rel err %.4g), contig_parts=%d, mutated_base=%s",
            cold_w3,
            cold_mode,
            sum(w3_errs) / max(1, len(w3_errs)),
            cp_mode,
            mutated_base,
        )
        return mutated_base

    def _probe_block256_expert_scales(self) -> None:
        from sglang_tpu.muse_megakernel.common.expert_requant import (
            probe_tpu_nvfp4_block_scales,
        )

        errs = []
        for layer_idx in range(self.start_layer, self.end_layer):
            experts = self.model.layers[layer_idx].mlp.experts
            # Layers 0 and 61 hold fp8 (or bf16) experts.
            if (
                experts.w13_weight.dtype == torch.float4_e2m1fn_x2
                and experts.w13_weight_scale.shape[1] * 16
                == experts.w13_weight.shape[1]
            ):
                errs += probe_tpu_nvfp4_block_scales(experts, 256)
        torch.accelerator.synchronize()
        logger.info(
            "Muse probe: block-256 expert scales, %d tensors, mean rel err %.4g",
            len(errs),
            sum(errs) / max(len(errs), 1),
        )

    def _compact_block256_expert_scales(self) -> None:
        from sglang_tpu.moe.nvfp4_requant import compact_tpu_nvfp4_block_scales

        errs = []
        for layer_idx in range(self.start_layer, self.end_layer):
            experts = self.model.layers[layer_idx].mlp.experts
            if (
                experts.w13_weight.dtype == torch.float4_e2m1fn_x2
                and experts.w13_weight_scale.shape[1] * 16
                == experts.w13_weight.shape[1]
            ):
                errs += compact_tpu_nvfp4_block_scales(experts, 256)
        torch.accelerator.synchronize()
        logger.info(
            "Muse compact: block-256 expert scales, %d tensors, mean rel err %.4g",
            len(errs),
            sum(errs) / max(len(errs), 1),
        )

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_attention_sliding_window_size(self) -> Optional[int]:
        return self.text_config.sliding_window - 1

    def _resolve_kn_lm_head_static_meta(self) -> Optional[dict]:
        """Return static FP8 ``lm_head`` metadata for fused ``kn_k62_fnorm`` argmax, or None."""
        if not self.pp_group.is_last_rank:
            return None
        fused_flag = getattr(tpu_envs, "SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK", None)
        if fused_flag is None or not bool(fused_flag.get()):
            return None
        lm_head = self.lm_head
        if (
            (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
            or getattr(lm_head, "bias", None) is not None
        ):
            return None
        w8k = getattr(lm_head, "fp8_w8k", None)
        scale = getattr(lm_head, "fp8_scale", None)
        if w8k is None or scale is None:
            return None
        lp = self.logits_processor
        softcap = getattr(lp, "final_logit_softcapping", None)
        if softcap is not None and (
            not math.isfinite(float(softcap)) or float(softcap) < 0.0
        ):
            return None
        eff_scale = 1.0 if lp.logit_scale is None else float(lp.logit_scale)
        if eff_scale <= 0.0:
            return None
        try:
            from sglang_tpu.kernels import fp8_lm_head_fused

            if not hasattr(fp8_lm_head_fused, "run_fp8_lm_head_argmax_vmem_core"):
                return None
            from sglang_tpu.sampler import distributed_top_k_candidate_width
            from sglang_tpu.top_k import (
                TpuVocabShard,
                _group_spans_world,
                _is_canonical_pallas_shard,
                _pallas_shards_cover_vocab,
            )
        except ImportError:
            return None
        if distributed_top_k_candidate_width(lp, lm_head) is None:
            return None
        group = (
            get_parallel().attn_tp_group
            if lp.use_attn_tp_group
            else get_parallel().tp_group
        )
        world_size = int(getattr(group, "world_size", 0))
        model_rank = getattr(group, "rank_in_group", None)
        if (
            world_size not in (8, 16)
            or not isinstance(model_rank, int)
            or not _group_spans_world(group)
        ):
            return None
        try:
            shard = TpuVocabShard.from_lm_head(lm_head)
        except (AttributeError, TypeError, ValueError):
            return None
        hidden_size = int(self.text_config.hidden_size)
        if (
            not _is_canonical_pallas_shard(shard, model_rank, world_size)
            or not _pallas_shards_cover_vocab(shard, world_size)
            or shard.width < 1
            or int(w8k.shape[0]) != hidden_size
            or int(w8k.shape[1]) < shard.width
            or (int(w8k.shape[1]) % 512) != 0
        ):
            return None
        return {
            "w8k": w8k,
            "scale": scale,
            "world_size": world_size,
            "local_width": int(shard.width),
            "org_vocab_size": int(shard.org_vocab_size),
            "global_vocab_size": int(shard.global_vocab_size),
            "org_vocab_padded_count": int(shard.org_vocab_padded_count),
            "logit_scale": eff_scale,
        }

    def _prewarm_step_c_kn_lm_head_ops(self) -> None:
        """Register fused ``kn_k62_fnorm -> fp8_lm_head_argmax`` custom ops before tracing."""
        pw_meta = self.__dict__.get("_w131_kn_lmh_pw_meta")
        if pw_meta is None:
            return
        static_meta = self._resolve_kn_lm_head_static_meta()
        if static_meta is None:
            return
        warm_tp, super_cfgs, has_free_params, step_c_kn_cfgs, fp4_scale_pw = pw_meta
        if int(warm_tp) != 8 or int(static_meta["world_size"]) != int(warm_tp):
            return
        from sglang_tpu.muse_megakernel.decode.b1_moe_ops import (
            get_b1_moe_b2_rpad_kn_chip_sharded_op,
        )

        tn_variants = (1024, 512, 256)
        fp_variants = (False, True) if has_free_params else (False,)
        kn_st_lmh = self.model.__dict__.get("_w75_step_c_kn_state") or {}
        l0f_variants = (
            (False, True) if bool(kn_st_lmh.get("l0_attn_first", False)) else (False,)
        )
        for num_rep, has_spec, cost_mode, bf16_rtr in super_cfgs:
            for kn_item in step_c_kn_cfgs:
                if len(kn_item) < 13 or not bool(kn_item[10]):
                    continue
                (
                    rm_swa,
                    rm_ful,
                    ra_kn,
                    rf_kn,
                    sw_swa,
                    has_q_kn,
                    d2_kn,
                    bd4_kn,
                    lb_kn,
                    sc_kn,
                    _,
                    feps_kn,
                    fsc_kn,
                ) = kn_item[:13]
                for tn_v in tn_variants:
                    lmh_cfg = (
                        static_meta["local_width"],
                        static_meta["org_vocab_size"],
                        static_meta["global_vocab_size"],
                        static_meta["org_vocab_padded_count"],
                        static_meta["logit_scale"],
                        tn_v,
                        True,
                    )
                    for fp_kn in fp_variants:
                        for l0f_flag in l0f_variants:
                            get_b1_moe_b2_rpad_kn_chip_sharded_op(
                                warm_tp,
                                bf16_router=bf16_rtr,
                                num_replicas=num_rep,
                                has_spec_slot=has_spec,
                                replica_cost_mode=cost_mode,
                                swa_has_rope=ra_kn,
                                ful_has_rope=rf_kn,
                                has_free_params=fp_kn,
                                has_k_summary=bool(has_q_kn),
                                kv_pack_dense2=bool(d2_kn),
                                kv_pack_bd4=bool(bd4_kn),
                                allow_large_b=lb_kn,
                                rpa_mode_str_swa=str(rm_swa),
                                rpa_mode_str_ful=str(rm_ful),
                                rpa_sliding_window_swa=sw_swa,
                                scalar_cfg=sc_kn,
                                **({"pre_exp_fp4_act_scale": fp4_scale_pw} if fp4_scale_pw > 0.0 else {}),
                                final_norm_only_last=True,
                                final_eps=float(feps_kn),
                                final_scale_input=bool(fsc_kn),
                                lm_head_argmax_cfg=lmh_cfg,
                                **({"l0_attn_first": True} if l0f_flag else {}),
                            )

    def _resolve_fused_kn_lm_head_ctx(
        self,
        forward_batch: Optional[ForwardBatch],
        n_tok: int,
        *,
        autotune_run_lm_head: Optional[bool] = None,
    ) -> Optional[dict]:
        """Return fused ``kn_k62_fnorm -> fp8_lm_head_argmax`` context when all serving guards pass."""
        if (
            autotune_run_lm_head is False
            or n_tok not in (32, 64, 128, 384)
            or not self.pp_group.is_last_rank
            or self.capture_aux_hidden_states
            or self.model.layers_to_capture
            or not bool(self.model.__dict__.get("_w75_step_c_kn_ready", False))
            or forward_batch is None
            or forward_batch.forward_mode != ForwardMode.DECODE
        ):
            return None
        from sglang.srt.layers import layernorm_sp
        from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode

        if (
            getattr(forward_batch, "logits_output_mode", None)
            is not LogitsOutputMode.DISTRIBUTED_GREEDY
            or getattr(forward_batch, "draft_extend_select_index", None) is not None
            or getattr(forward_batch, "token_indices_to_pool", None) is not None
            or getattr(forward_batch, "multi_item_delimiter_indices", None) is not None
            or getattr(forward_batch, "return_logprob", False)
            or getattr(forward_batch, "return_hidden_states", False)
            or getattr(forward_batch, "capture_hidden_mode", CaptureHiddenMode.NULL)
            != CaptureHiddenMode.NULL
            or getattr(self.logits_processor, "compute_input_logprobs", False)
            or getattr(self.logits_processor, "expected_aux_hidden_states", None) is not None
            or layernorm_sp.runs_sp(forward_batch.forward_mode, n_tok)
        ):
            return None
        return self._resolve_kn_lm_head_static_meta()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        **kwargs,
    ):
        megakernel = self._megakernel
        if (
            megakernel is not None
            and input_embeds is None
            and pp_proxy_tensors is None
            and megakernel.handles(forward_batch, input_ids.shape[0])
        ):
            hidden_states, aux_hidden_states = megakernel.forward(
                embeds=self.model.embed_tokens(input_ids),
                positions=positions,
                forward_batch=forward_batch,
                capture=(
                    tuple(sorted(self.model.layers_to_capture))
                    if self.capture_aux_hidden_states
                    else ()
                ),
            )
            return self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
            )
        if megakernel is not None and megakernel.moe_mode == "ep":
            # the experts hold the EP megakernel layout, which no native MoE reads
            raise RuntimeError(
                f"Muse EP serving: a {forward_batch.forward_mode.name} step of "
                f"{input_ids.shape[0]} tokens fell outside the EP programs (decode/verify up "
                "to SGLANG_TPU_MUSE_MK_MAX_ROWS rows, extend through prefill/spep)"
            )
        n_tok_fwd = (
            int(input_ids.shape[0]) if input_embeds is None else int(input_embeds.shape[0])
        )
        fused_lmh_ctx = (
            self._resolve_fused_kn_lm_head_ctx(
                forward_batch,
                n_tok_fwd,
                autotune_run_lm_head=kwargs.get("_autotune_run_lm_head"),
            )
            if pp_proxy_tensors is None
            else None
        )
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
            **({"fused_lm_head_ctx": fused_lmh_ctx} if fused_lmh_ctx is not None else {}),
        )
        if not self.pp_group.is_last_rank:
            return hidden_states
        if isinstance(hidden_states, _FusedGreedyLogits):
            from sglang.srt.layers.logits_processor import LogitsProcessorOutput

            top_logits = hidden_states.top_logits.float()
            softcap = getattr(self.logits_processor, "final_logit_softcapping", None)
            if softcap is not None and softcap > 0:
                top_logits = float(softcap) * torch.tanh(top_logits / float(softcap))
            return LogitsProcessorOutput(
                next_token_logits=None,
                next_token_global_top_k_logits=top_logits,
                next_token_global_top_k_token_ids=hidden_states.top_ids.to(torch.int64),
                mm_input_embeds=getattr(forward_batch, "mm_input_embeds", None),
            )
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
        elif (
            forward_batch.forward_mode == ForwardMode.EXTEND
            and not getattr(forward_batch, "return_logprob", False)
            and getattr(forward_batch, "capture_hidden_mode", CaptureHiddenMode.NULL)
            == CaptureHiddenMode.NULL
            and hidden_states.shape[0] != input_ids.shape[0]
        ):
            return self._forward_pruned_logits(hidden_states, forward_batch)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def _forward_pruned_logits(
        self, pruned_states: torch.Tensor, forward_batch: ForwardBatch
    ):
        from sglang.srt.layers.logits_processor import (
            LogitsMetadata,
            LogitsProcessorOutput,
        )
        from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode

        lp = self.logits_processor
        distributed_top_k = None
        if forward_batch.logits_output_mode in (
            LogitsOutputMode.DISTRIBUTED_TOP_K,
            LogitsOutputMode.DISTRIBUTED_GREEDY,
        ):
            from sglang_tpu.sampler import distributed_top_k_candidate_width

            candidate_width = distributed_top_k_candidate_width(lp, self.lm_head)
            if candidate_width is None:
                raise RuntimeError("DISTRIBUTED_TOP_K is unsupported by this model")
            distributed_top_k = (
                1
                if forward_batch.logits_output_mode
                is LogitsOutputMode.DISTRIBUTED_GREEDY
                else candidate_width
            )
        logits_metadata = LogitsMetadata.from_forward_batch(
            forward_batch, compute_input_logprobs=lp.compute_input_logprobs
        )
        if forward_batch.logits_output_mode is LogitsOutputMode.DISTRIBUTED_GUMBEL_MAX:
            g_temps = getattr(forward_batch, "gumbel_temperatures", None)
            if g_temps is not None:
                g_out = lp._get_distributed_gumbel_max(
                    pruned_states, self.lm_head, g_temps
                )
                if g_out is not None:
                    g_logits, g_ids = g_out
                    return LogitsProcessorOutput(
                        next_token_logits=None,
                        next_token_global_top_k_logits=g_logits,
                        next_token_global_top_k_token_ids=g_ids.to(torch.int64),
                        mm_input_embeds=logits_metadata.mm_input_embeds,
                    )
        if distributed_top_k is not None:
            top_logits, top_ids = lp._get_distributed_top_k(
                pruned_states, self.lm_head, distributed_top_k
            )
            return LogitsProcessorOutput(
                next_token_logits=None,
                next_token_global_top_k_logits=top_logits,
                next_token_global_top_k_token_ids=top_ids.to(torch.int64),
                mm_input_embeds=logits_metadata.mm_input_embeds,
            )
        logits = lp._get_logits(pruned_states, self.lm_head, logits_metadata)
        return LogitsProcessorOutput(
            next_token_logits=logits,
            mm_input_embeds=logits_metadata.mm_input_embeds,
        )

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_dflash_layers_to_capture(self, layer_ids: List[int]) -> None:
        if not layer_ids:
            raise ValueError("DFLASH requires explicit layer_ids for aux capture.")
        num_layers = self.text_config.num_hidden_layers
        bad = [i for i in layer_ids if not 0 <= i < num_layers]
        if bad:
            raise ValueError(f"Capture layer ids {bad} outside [0, {num_layers}).")
        self.capture_aux_hidden_states = self.pp_group.is_last_rank
        self.model._set_layers_to_capture(layer_ids)

    def _load_expert_stack(
        self,
        params: dict,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        name: str,
    ) -> Optional[str]:
        """Copy this rank's slice of a ``[num_experts, ...]`` expert tensor.

        EP slices whole experts. Expert TP slices the intermediate dim: rows of
        each gate/up half of ``w13*`` (``[E, 2I, ...]``) and the last dim of
        ``w2*`` (``[E, H, I/pack]``). Unquantized BF16 expert stacks are
        quantized to per-expert FP8 on the host before upload so single-device
        PP stages never materialize a 12 GiB BF16 stack or lazy slice-scatter
        chain in HBM.
        """
        parallel = get_parallel()
        num_experts = loaded_weight.shape[0]
        order = _placed_expert_order(name, num_experts)
        if _is_decode_ep_tp2_layout(parallel):
            ep_rank, tp_rank = _resolve_ep_tp2_coords(
                parallel.tp_rank, parallel.moe_ep_size
            )
        else:
            ep_rank, tp_rank = parallel.moe_ep_rank, parallel.moe_tp_rank
        tp_size = parallel.moe_tp_size
        if num_experts == param.shape[0]:
            local_ids = order
        else:
            local_count = num_experts // parallel.moe_ep_size
            start = ep_rank * local_count
            local_ids = None if order is None else order[start : start + local_count]
        if local_ids is not None:
            local = loaded_weight.index_select(0, local_ids.to(loaded_weight.device))
        elif num_experts == param.shape[0]:
            local = loaded_weight
        else:
            local = loaded_weight.narrow(0, start, local_count)
        if tp_size > 1 and local.dim() == 3:
            if ".w13_" in name and local.shape[1] == param.shape[1] * tp_size:
                half, shard = local.shape[1] // 2, param.shape[1] // 2
                local = torch.cat(
                    (
                        local.narrow(1, tp_rank * shard, shard),
                        local.narrow(1, half + tp_rank * shard, shard),
                    ),
                    dim=1,
                )
            elif ".w2_" in name and local.shape[2] == param.shape[2] * tp_size:
                shard = param.shape[2]
                local = local.narrow(2, tp_rank * shard, shard)
        if self.__dict__.get("_decode_replica_plans"):
            self._capture_pending_replica_slice(
                name=name,
                loaded_weight=loaded_weight,
                order=order,
                owner_id=ep_rank,
                tp_size=tp_size,
                tp_rank=tp_rank,
                param_shape=tuple(param.shape),
            )
        if tuple(local.shape) != tuple(param.shape):
            raise RuntimeError(
                f"Expert tensor {name}: parameter {tuple(param.shape)} vs "
                f"checkpoint slice {tuple(local.shape)}"
            )
        device, dtype = param.device, param.dtype
        old = param.data
        param.data = torch.empty(0, dtype=dtype, device=device)
        _free_replaced_storage(old, param.data)

        per_expert_bytes = max(
            1, local[0].numel() * max(param.element_size(), local.element_size())
        )
        step = max(1, (256 << 20) // per_expert_bytes)
        if dtype == fp8_dtype and local.dtype != fp8_dtype:
            fp8_max = torch.finfo(fp8_dtype).max
            chunks: list[torch.Tensor] = []
            scale_chunks: list[torch.Tensor] = []
            prev_threads = torch.get_num_threads()
            host_cpus = os.cpu_count() or 8
            active_ranks = min(host_cpus, max(1, parallel.tp_size, parallel.pp_size))
            torch.set_num_threads(max(1, host_cpus // active_ranks))
            try:
                for start in range(0, local.shape[0], step):
                    src = local[start : start + step].detach().cpu()
                    scales = (
                        src.abs().amax(dim=(1, 2)).to(torch.float32).clamp(min=1e-12)
                        / fp8_max
                    )
                    qchunk = (
                        (src / scales[:, None, None])
                        .clamp(min=-fp8_max, max=fp8_max)
                        .to(fp8_dtype)
                    )
                    chunks.append(qchunk.to(device=device, copy=True))
                    scale_chunks.append(scales)
            finally:
                torch.set_num_threads(prev_threads)
            param.data = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
            del chunks
            scale_name = f"{name}_scale"
            scale_param = params[scale_name]
            old_scale = scale_param.data
            scale_param.data = torch.empty(0, dtype=scale_param.dtype, device=device)
            _free_replaced_storage(old_scale, scale_param.data)
            scale_param.data = torch.cat(scale_chunks, dim=0).to(
                device=device, dtype=scale_param.dtype, copy=True
            )
            del scale_chunks
            _wait_for(param.data, scale_param.data)
            return scale_name

        chunks = [
            local[start : start + step].to(device=device, dtype=dtype, copy=True)
            for start in range(0, local.shape[0], step)
        ]
        param.data = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
        del chunks
        _wait_for(param.data)
        return None

    def _is_online_quant_scale(self, name: str) -> bool:
        """Scales that online FP8 quantization creates for the BF16 experts."""
        index = _layer_index(name)
        if (
            not (self.start_layer <= index < self.end_layer)
            or ".experts." not in name
            or not name.endswith("_scale")
        ):
            return False
        return not self.model.layers[index].mlp.quantized_experts

    def _is_off_stage_param(self, name: str) -> bool:
        """Return True when ``name`` belongs to another pipeline stage."""
        layer_idx = _layer_index(name)
        if layer_idx >= 0:
            return not (self.start_layer <= layer_idx < self.end_layer)
        if name.startswith("model.embed_tokens."):
            return not self.pp_group.is_first_rank
        if name == "lm_head.weight" or name.startswith("model.norm."):
            return not self.pp_group.is_last_rank
        return False

    def _load_qkv_shard(
        self, params: dict, name: str, loaded_weight: torch.Tensor
    ) -> Optional[str]:
        """Load a q/k/v projection into ``qkv_proj``; returns its parameter name."""
        for weight_part, shard_id in _QKV_SHARDS:
            if weight_part not in name:
                continue
            if shard_id != "v":
                text = self.text_config
                heads = (
                    text.num_attention_heads
                    if shard_id == "q"
                    else text.num_key_value_heads
                )
                loaded_weight = _to_interleaved_rope(loaded_weight, heads)
            param_name = name.replace(weight_part, ".qkv_proj.")
            param = params[param_name]
            param.weight_loader(param, loaded_weight, shard_id)
            return param_name
        return None

    def _init_decode_replica_plans(self) -> None:
        """Build per-layer §4.5b preloaded replica plans from calibration stats if enabled."""
        num_replicas = int(_env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS", 0))
        stats_path = str(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_STATS_PATH", "")
        )
        enabled = bool(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_FUSE_ALL", False)
            or _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_EP_TP2", False)
            or _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_FULL_MOE", False)
        )
        spec_fast_enabled = bool(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME_FAST", False)
        ) and int(_env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME", 0)) > 0
        if (
            (num_replicas <= 0 and not spec_fast_enabled)
            or not stats_path
            or not enabled
            or get_disagg().disaggregation_mode == "prefill"
        ):
            self._decode_replica_plans = {}
            self._decode_spec_home_slots = {}
            return
        from sglang_tpu.moe.pallas.fused_rs_muse.moe_imbalance_planner import (
            build_preloaded_replica_plan,
            load_calibration_counts,
            select_hot_non_replicated_home_slots,
            validate_replica_plan,
        )

        parallel = get_parallel()
        num_owners = parallel.moe_ep_size
        counts_by_layer = load_calibration_counts(
            stats_path,
            num_layers=self.text_config.num_hidden_layers,
            num_experts=self.text_config.num_local_experts,
        )
        owner_to_chip = (
            [r >> 1 for r in range(num_owners)]
            if parallel.moe_tp_size == 1 and num_owners % 2 == 0
            else None
        )
        sel_mode = str(
            _env_get(
                "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SELECTION_MODE", "global_top"
            )
        )
        rep_obj = str(
            _env_get(
                "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_OBJECTIVE", "decode_active"
            )
        )
        allow_boundary_rep = bool(
            _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_FP8_FUSE_ALL", False)
            or _env_get("SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_FP8", False)
            or int(_env_get("SGLANG_TPU_MUSE_QUANT_BOUNDARY_MOE_FP4", 0)) != 0
        )
        top_k_layers = int(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS.get() or 0
        )
        if top_k_layers < 0:
            raise ValueError(
                "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS must be >= 0, "
                f"got {top_k_layers}"
            )
        candidates: list[tuple[int, object, object]] = []
        for layer_idx in range(self.start_layer, self.end_layer):
            mlp = self.model.layers[layer_idx].mlp
            if not getattr(mlp, "quantized_experts", False) and not allow_boundary_rep:
                continue
            counts = counts_by_layer.get(layer_idx)
            if counts is None:
                continue
            order = _placed_expert_order(
                f"model.layers.{layer_idx}.mlp.experts.w13_weight",
                self.text_config.num_local_experts,
            )
            placement = None if order is None else order.cpu().numpy()
            candidates.append((layer_idx, counts, placement))
        keep_rep_layers: Optional[set[int]] = None
        if num_replicas > 0 and 0 < top_k_layers < len(candidates):
            scored: list[tuple[float, int]] = []
            for layer_idx, counts, placement in candidates:
                placed = counts[placement] if placement is not None else counts
                owner_totals = placed.reshape(num_owners, -1).sum(axis=1)
                mean_o = float(owner_totals.mean())
                imb = float(owner_totals.max() / mean_o) if mean_o > 0.0 else 0.0
                scored.append((-imb, layer_idx))
            scored.sort()
            keep_rep_layers = {lid for _, lid in scored[:top_k_layers]}
        plans = {}
        spec_hot_slots = {}
        for layer_idx, counts, placement in candidates:
            plan = None
            if num_replicas > 0 and (
                keep_rep_layers is None or layer_idx in keep_rep_layers
            ):
                plan = build_preloaded_replica_plan(
                    counts,
                    num_owners=num_owners,
                    num_replicas_per_owner=num_replicas,
                    placement=placement,
                    owner_to_chip=owner_to_chip,
                    objective=rep_obj,
                    selection_mode=sel_mode,
                )
                validate_replica_plan(plan)
                plans[layer_idx] = plan
            if spec_fast_enabled:
                spec_hot_slots[layer_idx] = select_hot_non_replicated_home_slots(
                    counts,
                    num_owners=num_owners,
                    replica_meta=(plan.replica_meta if plan is not None else None),
                    placement=placement,
                )
        self._decode_replica_plans = plans
        self._decode_spec_home_slots = spec_hot_slots

    def _capture_pending_replica_slice(
        self,
        *,
        name: str,
        loaded_weight: torch.Tensor,
        order: Optional[torch.Tensor],
        owner_id: int,
        tp_size: int,
        tp_rank: int,
        param_shape: Tuple[int, ...],
    ) -> None:
        """Capture this owner's preloaded replica slice during streaming checkpoint load."""
        plans = self.__dict__.get("_decode_replica_plans")
        if not plans:
            return
        layer_idx = _layer_index(name)
        plan = plans.get(layer_idx)
        if plan is None:
            return
        suffix = name.rsplit(".experts.", 1)[-1]
        if suffix not in (
            "w13_weight",
            "w13_weight_scale",
            "w13_weight_scale_2",
            "w2_weight",
            "w2_weight_scale",
            "w2_weight_scale_2",
        ):
            return
        ckpt_ids_arr = getattr(plan, "holder_checkpoint_ids", None)
        if ckpt_ids_arr is not None:
            raw_ids = [int(x) for x in ckpt_ids_arr[owner_id]]
            safe_ids = torch.tensor(
                [x if x >= 0 else 0 for x in raw_ids],
                dtype=torch.long,
                device=loaded_weight.device,
            )
        else:
            raw_ids = [int(x) for x in plan.holder_expert_ids[owner_id]]
            placed_ids = torch.tensor(
                [x if x >= 0 else 0 for x in raw_ids],
                dtype=torch.long,
                device=loaded_weight.device,
            )
            safe_ids = (
                placed_ids
                if order is None
                else order.to(loaded_weight.device).index_select(0, placed_ids)
            )
        rep = loaded_weight.index_select(0, safe_ids)
        if tp_size > 1 and rep.dim() == 3:
            if suffix.startswith("w13_") and rep.shape[1] == param_shape[1] * tp_size:
                half, shard = rep.shape[1] // 2, param_shape[1] // 2
                rep = torch.cat(
                    (
                        rep.narrow(1, tp_rank * shard, shard),
                        rep.narrow(1, half + tp_rank * shard, shard),
                    ),
                    dim=1,
                )
            elif suffix.startswith("w2_") and rep.shape[2] == param_shape[2] * tp_size:
                shard = param_shape[2]
                rep = rep.narrow(2, tp_rank * shard, shard)
        mlp = self.model.layers[layer_idx].mlp
        pending = mlp.__dict__.setdefault("_pending_replica_raw", {})
        pending[suffix] = rep.detach().cpu().contiguous()

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        self._init_decode_replica_plans()
        params = dict(self.named_parameters())
        num_layers = self.text_config.num_hidden_layers
        loaded = set()
        skipped = 0
        for checkpoint_name, loaded_weight in weights:
            name = _param_name(checkpoint_name)
            if (
                name is None
                or _layer_index(name) >= num_layers
                or self._is_off_stage_param(name)
            ):
                # Tower tensors, unused scales, off-stage PP parameters, or cut layers.
                skipped += 1
                continue
            if self.text_config.tie_word_embeddings and name == "lm_head.weight":
                continue
            qkv_name = self._load_qkv_shard(params, name, loaded_weight)
            if qkv_name is not None:
                loaded.add(qkv_name)
                continue
            param = params.get(name)
            if param is None:
                raise ValueError(
                    f"Checkpoint tensor {checkpoint_name} has no model parameter"
                )
            loaded_weight = _place_router_rows(name, loaded_weight)
            if ".experts.w" in name:
                scale_name = self._load_expert_stack(params, param, loaded_weight, name)
                if scale_name is not None:
                    loaded.add(scale_name)
            else:
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, loaded_weight)
            loaded.add(name)
        missing = sorted(
            name
            for name in params
            if name not in loaded
            and not name.startswith(self.tower_param_prefixes)
            and not name.endswith(("w13_input_scale", "w2_input_scale"))
            and not self._is_online_quant_scale(name)
        )
        if missing:
            raise RuntimeError(
                f"Muse Spark checkpoint is missing {len(missing)} tensors, "
                f"e.g. {missing[:5]}"
            )
        if skipped:
            logger.info("Skipped %d non-text or unused checkpoint tensors", skipped)
        for layer_idx in range(self.start_layer, self.end_layer):
            layer = self.model.layers[layer_idx]
            layer.post_attention_residual_gate.precompute_coefficients()
            layer.post_feedforward_residual_gate.precompute_coefficients()
        if (
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_ENABLED.get()
            or tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_NORM_LAYOUT.get() > 0
            or int(_env_get("SGLANG_TPU_MUSE_DECODE_FUSED_O_PROJ_AR", 0)) > 0
            or bool(_env_get("SGLANG_TPU_MUSE_DECODE_ATTN_QKV_TPAR", False))
            or int(_env_get("SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES", 0)) > 0
        ):
            for module in self.modules():
                if isinstance(module, MuseSparkRMSNorm):
                    module.precompute_gain()
