# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 TP8 layout: wo_a as an FP8 GEMV (SGLANG_TPU_DSV41_TP8_WO_A_FP8).

Under the TP8 layout each rank holds one o-group (8 heads x 512 -> o_lora_rank
1024), and the default TPU path runs wo_a as a BF16 einsum against the
dequantized checkpoint weight: 8.4 MB per layer per rank. The fused o-proj kernel that serves
DP8 is built around 8 groups per call and does not admit one.

With the env on, the layer's wo_a is requantized at load to per-output-channel
FP8 (``output_projection.quantize_wo_a`` with one group: [4096, 1024], 4.2 MB)
and the BF16 copy released. The forward applies the backend's inverse RoPE as
the default path does and runs wo_a through the TPU dense FP8 linear
(``fp8_linear.apply_tpu_fp8_linear``: per-row FP8 activations with an FP32
``amax / 448`` scale, as wo_b already does). wo_b, its row-parallel all-reduce
and everything after are unchanged.

Numerics: FP8 activations and weight, like the fused o-proj kernel's wo_a, not
the BF16 einsum, so not bitwise to the default path; the served change takes the
sgl-eval gate. Default off; only TP8-layout target layers are prepared.
"""

from __future__ import annotations

import torch

from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

_ATTR = "_dsv41_tp8_wo_a_fp8"
_LOGGED: set = set()


def enabled() -> bool:
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled
    from sglang_tpu.envs import envs as tpu_envs

    return bool(
        tpu_envs.SGLANG_TPU_DSV41_TP8_WO_A_FP8.get() and dsv41_tp8_layout_enabled()
    )


def unmet(attn: torch.nn.Module) -> list[str]:
    """Why ``attn`` keeps the BF16 einsum; empty when it can take the FP8 wo_a."""
    out = []
    if type(attn).__name__ != "MQALayer" or not getattr(attn, "is_dsv41", False):
        out.append("not a V4.1 MQALayer")
    if getattr(attn, "use_mega_attention", False):
        out.append("mega attention path")
    if getattr(attn, "n_local_groups", None) != 1:
        out.append(f"n_local_groups {getattr(attn, 'n_local_groups', None)} != 1")
    w = getattr(getattr(attn, "wo_a", None), "weight", None)
    rank = getattr(attn, "o_lora_rank", None)
    if w is None or w.dtype != torch.bfloat16 or w.dim() != 2 or w.shape[0] != rank:
        out.append(
            "wo_a must be BF16 [o_lora_rank, D], got "
            f"{None if w is None else (w.dtype, tuple(w.shape))}"
        )
    return out


def prepare_model(model: torch.nn.Module) -> int:
    """Requantize every eligible target layer's wo_a; returns the count."""
    from sglang_tpu.models.deepseek_v41.output_projection import (
        DEFER_ROW_MASK_ATTR,
        _release,
        quantize_wo_a,
    )

    if not enabled() or type(model).__name__ != "DeepseekV4ForCausalLM":
        return 0
    layers = [m for m in model.modules() if type(m).__name__ == "MQALayer"]
    prepared, skipped = 0, {}
    for attn in layers:
        reasons = unmet(attn)
        if reasons:
            skipped[getattr(attn, "layer_id", "?")] = reasons
            continue
        wa, sa = quantize_wo_a(attn.wo_a.weight.data, groups=1)
        attn.dsv41_tp8_wa = torch.nn.Parameter(wa, requires_grad=False)
        attn.dsv41_tp8_sa = torch.nn.Parameter(sa.contiguous(), requires_grad=False)
        _release(attn.wo_a.weight)
        attn._derived_weight_cache_error = (
            "Online weight updates are not supported with "
            "SGLANG_TPU_DSV41_TP8_WO_A_FP8=1: wo_a is a load-time FP8 copy."
        )
        setattr(attn, _ATTR, True)
        # The backend leaves padded rows unmasked
        # and project_wo_a zeroes them on wo_a's [T, R] output instead of the
        # [T, 8, 512] attention output (rows project independently; a zero row
        # projects to zero through wo_a, wo_b and the all-reduce).
        if hasattr(attn, "attn_mqa"):
            setattr(attn.attn_mqa, DEFER_ROW_MASK_ATTR, True)
        prepared += 1
    logger.info(
        "SGLANG_TPU_DSV41_TP8_WO_A_FP8: %d of %d attention layers run wo_a as an "
        "FP8 GEMV%s.",
        prepared,
        len(layers),
        ""
        if not skipped
        else f"; e.g. layer {next(iter(skipped))} keeps BF16: "
        + "; ".join(next(iter(skipped.values()))),
    )
    return prepared


def _log_rows(rows: int) -> None:
    """Once per traced row count; skipped under Dynamo (a logger call breaks a
    fullgraph capture)."""
    is_dynamo_compiling = getattr(torch.compiler, "is_dynamo_compiling", None)
    if (is_dynamo_compiling is not None and is_dynamo_compiling()) or rows in _LOGGED:
        return
    _LOGGED.add(rows)
    logger.info("[dsv41] site=tp8_wo_a_fp8 rows=%d used=True", rows)


def project_wo_a(
    original, attn, o, *, positions, forward_batch, inv_rope, wo_a_quant_freqs
):
    """AROUND MQALayer._project_wo_a for a prepared layer: inverse RoPE as the
    default TPU path, then the FP8 wo_a; returns [T, o_lora_rank] for _project_wo_b."""
    if not getattr(attn, _ATTR, False):
        return original(
            attn,
            o,
            positions=positions,
            forward_batch=forward_batch,
            inv_rope=inv_rope,
            wo_a_quant_freqs=wo_a_quant_freqs,
        )
    if inv_rope is not None or wo_a_quant_freqs is not None:
        raise RuntimeError(
            "SGLANG_TPU_DSV41_TP8_WO_A_FP8: unexpected inv_rope / wo_a_quant_freqs "
            "(HIP-only arguments)"
        )
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang_tpu.models.deepseek_v41.output_projection import _deferred_valid

    valid = _deferred_valid(attn, o, forward_batch)
    o = get_attn_backend().apply_mqa_inv_rope(attn, o, positions)
    from sglang_tpu.fp8_linear import apply_tpu_fp8_linear

    rows = int(o.shape[0])
    _log_rows(rows)
    if rows == 0:
        return o.new_zeros((0, attn.dsv41_tp8_wa.shape[1]), dtype=torch.bfloat16)
    x = o.reshape(rows, -1).to(torch.bfloat16)
    out = apply_tpu_fp8_linear(x, attn.dsv41_tp8_wa, attn.dsv41_tp8_sa)
    if valid is not None:
        out = out.masked_fill(~valid[:, None], 0)
    return out
