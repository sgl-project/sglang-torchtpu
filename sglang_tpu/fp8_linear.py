# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/layers/common/quantization.py
# Copyright 2025 Google LLC
"""TPU FP8 dense linear helpers."""

import logging
import weakref
from typing import Callable, NamedTuple, Optional

import torch
from torch.nn import Module

from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.layers.utils import copy_or_rebind_param
from sglang.srt.runtime_context import get_parallel
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.fp8_moe import _clear_replaced_param, _get_tpu_fp8_runtime
from sglang_tpu.kernels import static_fp8_gemv as _static_fp8_gemv

logger = logging.getLogger(__name__)

_SMALL_M_OP: Callable | None = None
_STATIC_FP8_GEMV_OP: Callable | None = None
# The same GEMV for a weight that is already in VMEM (static_fp8_gemv_with_weight).
_STATIC_FP8_GEMV_VW_OP: Callable | None = None
# Plain bool, not a None check on the op: Dynamo traces the eligibility check.
_STATIC_FP8_GEMV_READY = False
# Absorbed-MLA value quantize and grouped-scale o_proj GEMM (kernels/mla_vc_o_proj.py).
_MLA_VC_QUANT_OP: Callable | None = None
# The same quantize reading a head-major latent (SGLANG_TPU_DSA_HEAD_MAJOR_ATTN).
_MLA_VC_QUANT_HEADS_OP: Callable | None = None
_FP8_GROUP_GEMM_OP: Callable | None = None
_MLA_VC_O_PROJ_READY = False
# Set by the sparse-MLA backend when the next apply_tpu_mla_vc_o_proj's [T, H, L]
# latent holds [H, T, L] bytes; that call must take it (trace time only).
_HEAD_MAJOR_LATENT = [False]
# One-pass per-row activation quantize (kernels/fp8_quantize_rows.py).
_FP8_QUANTIZE_ROWS_OP: Callable | None = None
_FP8_QUANTIZE_ROWS_READY = False
# id(bf16 activation) -> (weakref to it, fp8 rows, row scale) from a fused norm.
_QUANTIZED_INPUTS: dict = {}


def _layer_tp_rank(layer: Module) -> int:
    """The layer's rank in the group it shards over: parallel linear layers
    keep that group, not a rank; a bare module may carry ``tp_rank``."""
    tp_rank = getattr(layer, "tp_rank", None)
    if tp_rank is not None:
        return tp_rank
    if hasattr(layer, "tp_group"):
        return get_group_rank_size(layer.tp_group)[0]
    return get_parallel().tp_rank


def compute_tpu_fp8_linear_scale_shape(
    layer: Module,
    *,
    input_size: int,
    input_size_per_partition: int,
    output_size: int,
    output_partition_sizes: list[int],
    block_n: int,
    block_k: int,
    output_size_per_partition: int | None = None,
) -> tuple[int, int]:
    """Record TPU TP partition offsets on ``layer`` and compute block-FP8 scale shape."""
    if output_size_per_partition is None:
        output_size_per_partition = sum(output_partition_sizes)
    if (
        output_size != output_size_per_partition
        or input_size != input_size_per_partition
    ):
        tp_rank = _layer_tp_rank(layer)
    else:
        tp_rank = 0

    output_tp_rank = tp_rank if output_size != output_size_per_partition else 0
    input_offset = (
        tp_rank * input_size_per_partition
        if input_size != input_size_per_partition
        else 0
    )
    layer.tpu_fp8_output_tp_rank = output_tp_rank
    layer.tpu_fp8_input_offset = input_offset

    scale_rows = sum(
        (output_tp_rank * partition_size + partition_size + block_n - 1) // block_n
        - (output_tp_rank * partition_size) // block_n
        for partition_size in output_partition_sizes
    )
    if input_size != input_size_per_partition:
        scale_cols = (
            input_offset + input_size_per_partition + block_k - 1
        ) // block_k - input_offset // block_k
    else:
        scale_cols = (input_size_per_partition + block_k - 1) // block_k
    return scale_rows, scale_cols


def _requantize_tpu_block_fp8_to_channelwise(
    layer: Module,
    weight_block_size: list[int] | tuple[int, int],
) -> None:
    """Convert block-FP8 dense linear weights (including sub-block TP shards) to channelwise FP8."""
    weight = layer.weight.data
    weight_scale_inv = layer.weight_scale_inv.data
    block_n, block_k = weight_block_size
    out_size, in_size = weight.shape
    logical_widths = getattr(layer, "logical_widths", None) or [out_size]
    if sum(logical_widths) != out_size:
        raise ValueError(
            "TPU FP8 block linear logical widths must cover the local output "
            f"dimension, got {logical_widths=} and {out_size=}."
        )
    tp_rank = getattr(layer, "tpu_fp8_output_tp_rank", None)
    if tp_rank is None:
        if getattr(layer, "output_size", out_size) != out_size:
            tp_rank = _layer_tp_rank(layer)
        else:
            tp_rank = 0
    input_offset = getattr(layer, "tpu_fp8_input_offset", None)
    if input_offset is None:
        if getattr(layer, "input_size", in_size) != in_size:
            input_offset = _layer_tp_rank(layer) * in_size
        else:
            input_offset = 0

    first_k_block = input_offset // block_k
    last_k_block = (input_offset + in_size + block_k - 1) // block_k
    k_blocks = last_k_block - first_k_block
    k_offset = input_offset - first_k_block * block_k
    k_block_ids = (torch.arange(in_size, device=weight.device) + k_offset) // block_k

    dequantized_shards = []
    weight_offset = 0
    scale_offset = 0
    for logical_width in logical_widths:
        global_start = tp_rank * logical_width
        first_block = global_start // block_n
        last_block = (global_start + logical_width + block_n - 1) // block_n
        num_blocks = last_block - first_block
        row_offset = global_start - first_block * block_n

        shard_weight = weight[weight_offset : weight_offset + logical_width]
        shard_scale = weight_scale_inv[scale_offset : scale_offset + num_blocks]
        if shard_scale.shape != (num_blocks, k_blocks):
            raise ValueError(
                "TPU FP8 block linear scale shard shape mismatch: "
                f"got {tuple(shard_scale.shape)}, expected {(num_blocks, k_blocks)}."
            )

        n_block_ids = (
            torch.arange(logical_width, device=weight.device) + row_offset
        ) // block_n
        expanded_scale = shard_scale[n_block_ids][:, k_block_ids].to(torch.float32)
        dequantized_shards.append(shard_weight.to(torch.float32) * expanded_scale)
        weight_offset += logical_width
        scale_offset += num_blocks

    if scale_offset != weight_scale_inv.shape[0]:
        raise ValueError(
            "TPU FP8 block linear scale rows were not fully consumed: "
            f"used {scale_offset}, got {weight_scale_inv.shape[0]}."
        )
    weight_dequant = torch.cat(dequantized_shards, dim=0)

    _set_channelwise_fp8_weight(layer, weight_dequant, weight.dtype)
    _clear_replaced_param(layer, "weight_scale_inv")
    layer.weight_block_size = None


def _set_channelwise_fp8_weight(
    layer: Module, weight: torch.Tensor, dtype: torch.dtype
) -> None:
    """Quantize an ``[N, K]`` weight with one scale per output row onto ``layer``.

    Stores ``layer.weight`` as a contiguous ``[K, N]`` fp8 tensor and
    ``layer.weight_scale`` as ``[N, 1]`` float32, the layout
    ``apply_tpu_fp8_linear`` reads. A row's scale depends only on that row,
    so rows replicated across TP ranks quantize to the same bytes on every
    rank (#1767).
    """
    dtype_max = torch.finfo(dtype).max
    weight_f32 = weight.to(torch.float32)
    weight_scale = torch.clamp(
        weight_f32.abs().amax(dim=1, keepdim=True) / dtype_max,
        min=1e-12,
    )
    qweight = torch.clamp(
        weight_f32 / weight_scale,
        min=-dtype_max,
        max=dtype_max,
    ).to(dtype)

    import os

    if (
        os.environ.get("SGLANG_TPU_FP8_LINEAR_SMALL_M_PAD_N", "0") == "1"
        and qweight.shape[1] % 128 == 0
        and qweight.shape[0] % 128 != 0
    ):
        n_orig = qweight.shape[0]
        n_pad = ((n_orig + 127) // 128) * 128
        pad_n = n_pad - n_orig
        qweight = torch.nn.functional.pad(qweight, (0, 0, 0, pad_n))
        weight_scale = torch.nn.functional.pad(
            weight_scale, (0, 0, 0, pad_n), value=1.0
        )
        layer._tpu_fp8_unpadded_n = n_orig
    copy_or_rebind_param(layer, "weight", qweight.t().contiguous())
    copy_or_rebind_param(layer, "weight_scale", weight_scale)
    layer.input_scale = None


def prepare_tpu_fp8_linear_weights(
    layer: Module,
    *,
    weight_block_size: list[int] | tuple[int, int],
) -> None:
    """Post-load preparation for TPU block-FP8 dense linear layers."""
    block_n, block_k = weight_block_size
    out_size, in_size = layer.weight.shape
    logical_widths = getattr(layer, "logical_widths", None) or [out_size]
    has_subblock_partition = (
        in_size % block_k != 0
        or out_size % block_n != 0
        or any(w % block_n != 0 for w in logical_widths)
    )
    if has_subblock_partition:
        logger.warning_once(
            "TPU dense FP8 linear is converting sub-block-partitioned "
            "checkpoint weights to channelwise runtime scales because "
            "local partition shapes are not divisible by weight_block_size."
        )
        _requantize_tpu_block_fp8_to_channelwise(layer, weight_block_size)
    elif _get_tpu_fp8_runtime() == "channelwise":
        logger.warning_once(
            "TPU dense FP8 linear is converting block-FP8 checkpoint "
            "weights to channelwise runtime scales by default for "
            "performance. Use --tpu-fp8-runtime=channelwise to make "
            "this explicit, or --tpu-fp8-runtime=blockwise to preserve "
            "blockwise runtime scales."
        )
        _requantize_tpu_block_fp8_to_channelwise(layer, weight_block_size)
    else:
        layer.weight_block_size = list(weight_block_size)


def prepare_tpu_online_fp8_linear_weights(
    layer: Module, *, dtype: torch.dtype = torch.float8_e4m3fn
) -> None:
    """Post-load fp8 quantization of an unquantized TPU dense linear layer.

    Used for online fp8 (``--quantization fp8`` on a bf16 checkpoint). Uses
    per-row scales instead of one per-tensor scale over the rank's shard, so
    TP-replicated kv heads stay byte-identical across ranks (#1767).
    """
    _set_channelwise_fp8_weight(layer, layer.weight.data, dtype)


def _as_base_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.contiguous()
    return tensor.clone() if tensor._base is not None else tensor


def _resolve_tpu_per_tensor_weight_scale(
    weight_scale: torch.Tensor,
    *,
    logical_widths: list[int],
    out_size: int,
) -> torch.Tensor:
    if (
        not logical_widths
        or any(w <= 0 for w in logical_widths)
        or sum(logical_widths) != out_size
    ):
        raise ValueError(
            "TPU FP8 linear logical widths must cover the local output "
            f"dimension, got {logical_widths=} and {out_size=}."
        )
    scale_f32 = weight_scale.detach().to(torch.float32).reshape(-1)
    numel = scale_f32.numel()
    if numel not in (1, len(logical_widths), out_size):
        raise ValueError(
            "Unsupported TPU FP8 linear weight_scale shape "
            f"{tuple(weight_scale.shape)} for logical_widths={logical_widths} "
            f"and out_size={out_size}."
        )

    sentinel = torch.finfo(torch.float32).min * 0.5
    scale_cpu = scale_f32.cpu()
    if not torch.isfinite(scale_cpu).all().item():
        raise ValueError("TPU FP8 linear weight_scale must be finite and non-negative.")
    if (scale_cpu <= sentinel).all().item():
        raise ValueError("TPU FP8 linear weight_scale was not loaded.")
    if (scale_cpu <= sentinel).any().item():
        raise ValueError("TPU FP8 linear weight_scale has unloaded entries.")
    if (scale_cpu < 0).any().item():
        raise ValueError("TPU FP8 linear weight_scale must be finite and non-negative.")

    if numel == 1:
        return scale_f32.clone()
    if numel == len(logical_widths):
        if (scale_cpu == scale_cpu[0]).all().item():
            return scale_f32[:1].clone()
        expanded = torch.cat(
            [
                scale_f32[idx].reshape(1, 1).expand(width, 1)
                for idx, width in enumerate(logical_widths)
            ],
            dim=0,
        )
        return _as_base_contiguous(expanded)
    return _as_base_contiguous(scale_f32.reshape(out_size, 1))


def prepare_tpu_per_tensor_fp8_linear_weights(layer: Module) -> None:
    """Prepare serialized per-tensor/per-shard FP8 dense linear weights on TPU.

    Aligned shards expand distinct per-shard scales to ``[N, 1]`` without
    requantizing; unaligned projections (``K % 16 != 0`` or ``N % 16 != 0``)
    are dequantized to dense precision at load time.
    """
    weight = layer.weight.data
    out_size, in_size = weight.shape
    logical_widths = list(layer.logical_widths)
    weight_scale = _resolve_tpu_per_tensor_weight_scale(
        layer.weight_scale.data,
        logical_widths=logical_widths,
        out_size=out_size,
    )

    if in_size % 16 != 0 or out_size % 16 != 0:
        dequant = (weight.to(torch.float32) * weight_scale.reshape(-1, 1)).to(
            layer.orig_dtype
        )
        copy_or_rebind_param(layer, "weight", _as_base_contiguous(dequant.t()))
        _clear_replaced_param(layer, "weight_scale")
        _clear_replaced_param(layer, "input_scale")
        return

    copy_or_rebind_param(layer, "weight", _as_base_contiguous(weight.t()))
    copy_or_rebind_param(layer, "weight_scale", weight_scale)
    _clear_replaced_param(layer, "input_scale")


def register_tpu_block_fp8_linear() -> None:
    """Register the Pallas block-FP8 matmul custom op before torch.compile tracing."""
    from sglang_tpu.quantized_matmul import register_tpu_block_fp8_matmul_op

    register_tpu_block_fp8_matmul_op()


def _pad_rows_to_scaled_mm_alignment(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    pad = (16 - (x.shape[0] % 16)) % 16
    if pad == 0:
        return x, 0
    return torch.nn.functional.pad(x, (0, 0, 0, pad)), pad


def _quantize_activation_per_row(
    x: torch.Tensor,
    target_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype_max = torch.finfo(target_dtype).max
    x_scale = torch.clamp(
        x.abs().amax(dim=1, keepdim=True).float() / dtype_max, min=1e-12
    )
    # No clamp on the quotient: x_scale is this row's amax / dtype_max, so
    # |x / x_scale| <= dtype_max by construction, and the 1e-12 floor binds only
    # where the numerator is small enough to stay in range. Keep the scale
    # per-row -- the fp8 cast does not saturate, so an over-range quotient
    # becomes NaN (pinned by test_fp8_activation_quantize.py). Saves one [M,K]
    # elementwise kernel per dense linear, ~120 per decode step.
    x_q = (x.float() / x_scale).to(target_dtype)
    return x_q, x_scale


def _pallas_quantize_applies(x_2d: torch.Tensor, weight_dtype: torch.dtype) -> bool:
    from sglang_tpu.kernels.fp8_quantize_rows import quantize_rows_supported

    min_tokens = tpu_envs.SGLANG_TPU_FP8_LINEAR_PALLAS_QUANT_MIN_TOKENS.get()
    return (
        _FP8_QUANTIZE_ROWS_READY
        and 0 < min_tokens <= x_2d.shape[0]
        and x_2d.dtype == torch.bfloat16
        and weight_dtype == torch.float8_e4m3fn
        and quantize_rows_supported(x_2d.shape[0], x_2d.shape[1])
    )


def _pallas_gemm_applies(
    x_q: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> bool:
    from sglang_tpu.kernels.mla_vc_o_proj import fp8_gemm_supported

    min_tokens = tpu_envs.SGLANG_TPU_FP8_LINEAR_PALLAS_GEMM_MIN_TOKENS.get()
    m, k = x_q.shape
    n = weight.shape[1]
    return (
        _MLA_VC_O_PROJ_READY
        and 0 < min_tokens <= m
        and x_q.dtype == torch.float8_e4m3fn
        and weight.dtype == torch.float8_e4m3fn
        and weight_scale.numel() == n
        and fp8_gemm_supported(m, k, n)
    )


def fp8_rows_gemm_applies(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> bool:
    """Whether apply_tpu_fp8_linear(x, weight, weight_scale) without a bias runs
    fp8_quantize_rows on x then fp8_group_gemm."""
    from sglang_tpu.kernels.mla_vc_o_proj import fp8_gemm_supported

    x_2d = x.reshape(-1, x.shape[-1])
    m, k = x_2d.shape
    n = weight.shape[1]
    small_m = tpu_envs.SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL.get() and (
        _small_m_supports(m, k, n)
    )
    # _pallas_gemm_applies' conditions on the quantized rows' shape.
    min_tokens = tpu_envs.SGLANG_TPU_FP8_LINEAR_PALLAS_GEMM_MIN_TOKENS.get()
    return (
        not small_m
        and m % 16 == 0
        and weight_scale.numel() == n
        and _stashed_quantized_input(x, weight.dtype) is None
        and _pallas_quantize_applies(x_2d, weight.dtype)
        and _MLA_VC_O_PROJ_READY
        and 0 < min_tokens <= m
        and fp8_gemm_supported(m, k, n)
    )


def register_fp8_quantize_rows_op() -> None:
    """Register the one-pass activation quantize before torch.compile traces a model."""
    global _FP8_QUANTIZE_ROWS_OP, _FP8_QUANTIZE_ROWS_READY
    if _FP8_QUANTIZE_ROWS_READY:
        return
    import jax

    from sglang_tpu.kernels.fp8_quantize_rows import fp8_quantize_rows
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _quantize(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return fp8_quantize_rows(x)

    op = cpu_export_jax_op("sglang_tpu_pallas::fp8_quantize_rows", _quantize)
    op.register_fake(
        lambda x: (
            x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
            x.new_empty((x.shape[0], 1), dtype=torch.float32),
        )
    )
    _FP8_QUANTIZE_ROWS_OP = op
    _FP8_QUANTIZE_ROWS_READY = True


def stash_quantized_input(
    x: torch.Tensor, x_q: torch.Tensor, x_scale: torch.Tensor
) -> None:
    """Record ``x``'s per-row e4m3 rows and [M, 1] f32 scale, as
    fp8_quantize_rows computes them, for apply_tpu_fp8_linear(x) to use."""
    if len(_QUANTIZED_INPUTS) > 512:
        for key in [k for k, v in _QUANTIZED_INPUTS.items() if v[0]() is None]:
            del _QUANTIZED_INPUTS[key]
    _QUANTIZED_INPUTS[id(x)] = (weakref.ref(x), x_q, x_scale)


def _stashed_quantized_input(x: torch.Tensor, weight_dtype: torch.dtype):
    entry = _QUANTIZED_INPUTS.get(id(x))
    if entry is None or entry[0]() is not x or weight_dtype != torch.float8_e4m3fn:
        return None
    return entry[1], entry[2]


def apply_tpu_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    unpadded_n: int | None = None,
) -> torch.Tensor:
    """Apply dense FP8 linear on TPU.

    ``weight`` follows SGLang's post-load dense-linear layout ``[K, N]``.
    ``weight_scale`` may be scalar, per-output-channel ``[N]`` / ``[N, 1]``,
    or ``None`` when unaligned weights were dequantized at load time.
    """
    if x.shape[-1] != weight.shape[0]:
        raise ValueError(
            f"Input hidden dim {x.shape[-1]} must match weight hidden dim "
            f"{weight.shape[0]}."
        )
    if weight_scale is None:
        if weight.is_floating_point() and weight.element_size() == 1:
            raise ValueError(
                "TPU dense FP8 linear requires weight_scale for FP8 weights."
            )
        w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
        out = torch.matmul(x, w)
        if bias is not None:
            out = out + bias
        return out

    if weight_scale.ndim == 2 and weight_scale.shape[1] == 1:
        weight_scale = weight_scale.reshape(-1)
    if weight_scale.ndim > 1:
        raise NotImplementedError(
            "TPU dense FP8 linear only supports per-tensor or per-output-channel "
            f"weight scales; got {tuple(weight_scale.shape)}."
        )
    if weight.shape[0] % 16 != 0 or weight.shape[1] % 16 != 0:
        raise ValueError(
            "torch_tpu torch._scaled_mm requires K and N to be multiples of 16; "
            f"got weight shape {tuple(weight.shape)}."
        )

    out_shape = (*x.shape[:-1], weight.shape[1])
    x_2d = x.reshape(-1, x.shape[-1])
    num_tokens = x_2d.shape[0]
    if (
        tpu_envs.SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL.get()
        and bias is None
        and _small_m_supports(num_tokens, weight.shape[0], weight.shape[1])
    ):
        out = _get_fp8_linear_small_m_op()(x_2d, weight, weight_scale)
        if unpadded_n is not None and unpadded_n < out.shape[1]:
            out = out[:, :unpadded_n]
            out_shape = (*x.shape[:-1], unpadded_n)
        return out.reshape(out_shape)
    stashed = _stashed_quantized_input(x, weight.dtype)
    x_2d, pad = _pad_rows_to_scaled_mm_alignment(x_2d)
    if stashed is not None and not pad:
        x_q, x_scale = stashed
    elif _pallas_quantize_applies(x_2d, weight.dtype):
        x_q, x_scale = _FP8_QUANTIZE_ROWS_OP(x_2d)
        if not pad and tpu_envs.SGLANG_TPU_FP8_LINEAR_STASH_OWN_QUANT.get():
            stash_quantized_input(x, x_q, x_scale)
    else:
        x_q, x_scale = _quantize_activation_per_row(x_2d, weight.dtype)

    if not pad and bias is None and _pallas_gemm_applies(x_q, weight, weight_scale):
        out = _FP8_GROUP_GEMM_OP(
            x_q, weight, x_scale.reshape(1, -1, 1), weight_scale.float()
        )
        if unpadded_n is not None and unpadded_n < out.shape[1]:
            out = out[:, :unpadded_n]
            out_shape = (*x.shape[:-1], unpadded_n)
        return out.to(x.dtype).reshape(out_shape)

    # TODO(torch_tpu#1820): pass rowwise x_scale and channelwise weight_scale
    # directly to torch._scaled_mm once torch_tpu supports those scale shapes.
    # TODO(torch_tpu#1823): remove the M-dimension pad/narrow once torch_tpu
    # supports ragged-M scaled_mm for decode. For now, use upstream SGLang's
    # unfused-DQ fallback: compute the raw FP8 dot in f32, then apply
    # row/column scales outside the matmul.
    one = torch.ones(1, dtype=torch.float32, device=x.device)
    out = torch._scaled_mm(
        x_q,
        weight,
        scale_a=one,
        scale_b=one,
        out_dtype=torch.float32,
    )
    out = out * x_scale * weight_scale.reshape(1, -1).float()
    if pad:
        out = torch.narrow(out, 0, 0, num_tokens)
    if unpadded_n is not None and unpadded_n < out.shape[1]:
        out = out[:, :unpadded_n]
        out_shape = (*x.shape[:-1], unpadded_n)
    out = out.to(x.dtype).reshape(out_shape)
    if bias is not None:
        out = out + bias
    return out


def mla_vc_o_proj_applies(
    *, tokens: int, lat: int, dtype: torch.dtype, w_vc: Optional[torch.Tensor],
    o_proj: Module,
) -> bool:  # fmt: skip
    """Whether apply_tpu_mla_vc_o_proj takes a ``[tokens, H, lat]`` latent of
    ``dtype`` for this ``w_vc`` / ``o_proj``."""
    from sglang_tpu.kernels.mla_vc_o_proj import mla_vc_o_proj_supported

    min_tokens = tpu_envs.SGLANG_TPU_MLA_FUSED_VC_O_PROJ_MIN_TOKENS.get()
    if not (_MLA_VC_O_PROJ_READY and 0 < min_tokens <= tokens and w_vc is not None):
        return False
    heads, _, v = w_vc.shape
    weight = o_proj.weight
    return (
        dtype == torch.bfloat16
        and w_vc.dtype == torch.bfloat16
        and weight.dtype == torch.float8_e4m3fn
        and weight.dim() == 2
        and weight.shape[0] == heads * v
        and o_proj.weight_scale.numel() == weight.shape[1]
        and o_proj.bias is None
        and o_proj.tp_size == 1
        and not o_proj.use_decode_attn_tp
        and mla_vc_o_proj_supported(tokens, heads, lat, v, weight.shape[1])
    )


def mark_head_major_latent() -> None:
    """The next apply_tpu_mla_vc_o_proj's latent is head-major (see _HEAD_MAJOR_LATENT)."""
    assert not _HEAD_MAJOR_LATENT[0], "an unconsumed head-major latent"
    _HEAD_MAJOR_LATENT[0] = True


def apply_tpu_mla_vc_o_proj(
    attn_output: torch.Tensor, w_vc: Optional[torch.Tensor], o_proj: Module
) -> Optional[torch.Tensor]:
    """``o_proj(bmm(attn_output, w_vc))`` for an unsharded channelwise-FP8
    ``o_proj``: the bmm and the FP8 quantize in one kernel, then the GEMM.
    ``attn_output`` is ``[T, H, L]``, ``w_vc`` ``[H, L, V]``; None when it does
    not apply (the caller keeps its own path)."""
    tokens, heads, lat = attn_output.shape
    head_major, _HEAD_MAJOR_LATENT[0] = _HEAD_MAJOR_LATENT[0], False
    if not mla_vc_o_proj_applies(
        tokens=tokens, lat=lat, dtype=attn_output.dtype, w_vc=w_vc, o_proj=o_proj
    ):
        assert not head_major, "a head-major latent this o_proj path cannot take"
        return None
    vc_quant = _MLA_VC_QUANT_HEADS_OP if head_major else _MLA_VC_QUANT_OP
    x_q, x_scale = vc_quant(attn_output, w_vc)
    weight = o_proj.weight
    return _FP8_GROUP_GEMM_OP(
        x_q, weight, x_scale, o_proj.weight_scale.reshape(-1).float()
    )


def register_mla_vc_o_proj_ops() -> None:
    """Register the absorbed-MLA output-path ops before torch.compile traces a model."""
    global _MLA_VC_QUANT_OP, _MLA_VC_QUANT_HEADS_OP, _FP8_GROUP_GEMM_OP
    global _MLA_VC_O_PROJ_READY
    if _MLA_VC_O_PROJ_READY:
        return
    import jax

    from sglang_tpu.kernels import mla_vc_o_proj
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _vc_quant(latent: jax.Array, w_vc: jax.Array) -> tuple[jax.Array, jax.Array]:
        return mla_vc_o_proj.mla_vc_quant(latent, w_vc)

    def _vc_quant_heads(
        latent: jax.Array, w_vc: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        # [T, H, L] holding [H, T, L] bytes: the reshape is a bitcast.
        tokens, heads, lat = latent.shape
        return mla_vc_o_proj.mla_vc_quant(
            latent.reshape(heads, tokens, lat), w_vc, head_major=True
        )

    def _vc_quant_fake(latent, w_vc):
        return (
            latent.new_empty(
                (latent.shape[0], w_vc.shape[0] * w_vc.shape[2]),
                dtype=torch.float8_e4m3fn,
            ),
            latent.new_empty(
                (w_vc.shape[0] // mla_vc_o_proj.VC_GROUP_HEADS, latent.shape[0], 1),
                dtype=torch.float32,
            ),
        )

    def _gemm(
        x_q: jax.Array, weight: jax.Array, x_scale: jax.Array, weight_scale: jax.Array
    ) -> jax.Array:
        return mla_vc_o_proj.fp8_group_gemm(x_q, weight, x_scale, weight_scale)

    vc_quant = cpu_export_jax_op("sglang_tpu_pallas::mla_vc_quant", _vc_quant)
    vc_quant.register_fake(_vc_quant_fake)
    vc_quant_heads = cpu_export_jax_op(
        "sglang_tpu_pallas::mla_vc_quant_heads", _vc_quant_heads
    )
    vc_quant_heads.register_fake(_vc_quant_fake)
    gemm = cpu_export_jax_op("sglang_tpu_pallas::fp8_group_gemm", _gemm)
    gemm.register_fake(
        lambda x_q, weight, x_scale, weight_scale: x_q.new_empty(
            (x_q.shape[0], weight.shape[1]), dtype=torch.bfloat16
        )
    )
    _MLA_VC_QUANT_OP, _MLA_VC_QUANT_HEADS_OP = vc_quant, vc_quant_heads
    _FP8_GROUP_GEMM_OP = gemm
    _MLA_VC_O_PROJ_READY = True


class StaticFp8Weight(NamedTuple):
    """An fp8 [K, N] weight whose input activation has a fixed scale.

    Calling it applies the GEMV, so a model holds one attribute and needs no
    import of this module at the call site.
    """

    weight: torch.Tensor  # float8_e4m3fn [K, N]
    out_scale: torch.Tensor  # f32 [N]: per-channel weight scale * input scale
    inv_x_scale: float
    one: torch.Tensor  # f32 [1], the unit scale torch._scaled_mm requires
    inv_x: torch.Tensor  # f32 [1], inv_x_scale as a tensor for the Pallas GEMV
    # Real N when weight / out_scale are zero-padded to a 128 multiple; 0 if not.
    n_out: int = 0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return apply_tpu_static_fp8_linear(x, self)


def quantize_rmsnorm_fed_weight(
    weight_kn: torch.Tensor, norm_weight: torch.Tensor
) -> StaticFp8Weight:
    """Quantize a [K, N] weight whose input is an RMSNorm output.

    y = x / rms(x) * g gives |y_i| <= sqrt(K) * |g_i| for every input, so a
    per-tensor input scale of sqrt(K) * max|g| / fp8_max cannot overflow and
    needs no per-step amax. The weight takes a per-output-channel scale.

    Every returned tensor is a fresh contiguous base tensor: torch_tpu
    re-materializes a view passed into a compiled graph with an eager
    as_strided launch on every call.
    """
    if weight_kn.shape[0] != norm_weight.shape[0]:
        raise ValueError(
            f"weight K={weight_kn.shape[0]} does not match the RMSNorm width "
            f"{norm_weight.shape[0]}"
        )
    if weight_kn.shape[1] % 16 != 0:
        raise ValueError(
            f"torch_tpu torch._scaled_mm needs N % 16 == 0, got N={weight_kn.shape[1]}"
        )
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    w_scale = weight_kn.abs().amax(dim=0).float().clamp(min=1e-12) / fp8_max
    w_fp8 = (weight_kn.float() / w_scale).to(torch.float8_e4m3fn).contiguous()
    g_max = max(norm_weight.detach().abs().max().float().item(), 1e-12)
    # 1% margin for the bf16 rounding of the RMSNorm output.
    x_scale = 1.01 * weight_kn.shape[0] ** 0.5 * g_max / fp8_max
    return StaticFp8Weight(
        weight=w_fp8,
        out_scale=(w_scale * x_scale).clone(),
        inv_x_scale=1.0 / x_scale,
        one=torch.ones(1, dtype=torch.float32, device=weight_kn.device),
        inv_x=torch.full(
            (1,), 1.0 / x_scale, dtype=torch.float32, device=weight_kn.device
        ),
    )


def apply_tpu_static_fp8_linear(x: torch.Tensor, w: StaticFp8Weight) -> torch.Tensor:
    """x [M, K] @ w with the static input scale; returns x.dtype [M, N]."""
    if _static_fp8_gemv_eligible(x, w):
        out = _STATIC_FP8_GEMV_OP(x, w.weight, w.out_scale, w.inv_x)
        return out[:, : w.n_out] if w.n_out else out
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    x_2d, pad = _pad_rows_to_scaled_mm_alignment(x.float())
    # The clamp is free in the quantize fusion and guards the cast, which
    # does not saturate (an over-range value would become NaN).
    x_q = (x_2d * w.inv_x_scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    out = torch._scaled_mm(
        x_q, w.weight, scale_a=w.one, scale_b=w.one, out_dtype=torch.float32
    )
    # Scale while still f32 and narrow before the cast: XLA folds scale,
    # narrow and cast into one fusion. Narrowing a bf16 [16, N] instead adds a
    # relayout of the tiled rows.
    out = out * w.out_scale
    if pad:
        out = torch.narrow(out, 0, 0, x.shape[0])
    if w.n_out:
        out = out[:, : w.n_out]
    return out.to(x.dtype)


def tpu_w8a8_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """TPU backend for SGLang's block-FP8 dense linear dispatch."""
    if input_scale is not None:
        raise NotImplementedError("TPU FP8 block linear only supports dynamic inputs.")
    if len(block_size) != 2:
        raise ValueError(f"Expected 2D block size, got {block_size}.")

    block_n, block_k = block_size
    n, k = weight.shape
    if input.shape[-1] != k:
        raise ValueError(
            f"Input hidden dim {input.shape[-1]} must match weight hidden dim {k}."
        )
    if k % block_k != 0 or n % block_n != 0:
        raise ValueError(
            "TPU block FP8 linear currently requires local weight dimensions to "
            f"be divisible by block_size={block_size}; got weight shape {tuple(weight.shape)}."
        )
    expected_scale_shape = (n // block_n, k // block_k)
    if tuple(weight_scale.shape) != expected_scale_shape:
        raise ValueError(
            "TPU block FP8 weight_scale shape mismatch: "
            f"got {tuple(weight_scale.shape)}, expected {expected_scale_shape}."
        )
    if block_k % 16 != 0 or n % 16 != 0:
        raise ValueError(
            "TPU block FP8 matmul requires K-block and N to be multiples "
            f"of 16; got block_k={block_k}, N={n}."
        )

    out_shape = (*input.shape[:-1], n)
    # TODO(torch_tpu#1831): try torch._scaled_mm_v2 once torch_tpu registers a
    # native block-scaled matmul op. Until then, keep true blockwise FP8 behind
    # one Pallas custom op, matching vllm-torchtpu's serving path.
    from sglang_tpu.quantized_matmul import (
        blockwise_quantized_matmul,
    )

    kernel_scale = (
        weight_scale.t()
        .contiguous()
        .repeat_interleave(block_n, dim=1)
        .unsqueeze(1)
        .to(torch.float32)
    )
    out = blockwise_quantized_matmul(input, weight, kernel_scale).reshape(out_shape)
    if bias is not None:
        out = out + bias
    return out


def _small_m_supports(tokens: int, k: int, n: int) -> bool:
    from sglang_tpu.kernels.fp8_linear_small_m import supports

    max_tokens = tpu_envs.SGLANG_TPU_FP8_LINEAR_SMALL_M_MAX_TOKENS.get()
    return supports(tokens, k, n, max_tokens=max_tokens)


def _get_fp8_linear_small_m_op() -> Callable:
    global _SMALL_M_OP
    if _SMALL_M_OP is not None:
        return _SMALL_M_OP

    import jax

    from sglang_tpu.kernels.fp8_linear_small_m import fp8_linear_small_m
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _op(x: jax.Array, weight: jax.Array, weight_scale: jax.Array) -> jax.Array:
        return fp8_linear_small_m(x, weight, weight_scale)

    op = cpu_export_jax_op("sglang_tpu_pallas::fp8_linear_small_m", _op)

    def _fake(x, weight, weight_scale):
        del weight_scale
        return x.new_empty((x.shape[0], weight.shape[1]))

    op.register_fake(_fake)
    _SMALL_M_OP = op
    return op


def register_fp8_linear_small_m_op() -> None:
    """Register the op before torch.compile traces a model."""

    _get_fp8_linear_small_m_op()


def register_static_fp8_gemv_op() -> None:
    """Register the static fp8 Pallas GEMV when enabled; must run before
    torch.compile traces the model (the Kimi-K3 static fp8 binder calls it
    post-load). Left unregistered, every call keeps the XLA fp8 dot."""
    global _STATIC_FP8_GEMV_OP, _STATIC_FP8_GEMV_VW_OP, _STATIC_FP8_GEMV_READY
    if not tpu_envs.SGLANG_TPU_ENABLE_K3_STATIC_FP8_PALLAS_GEMV.get():
        return
    if _STATIC_FP8_GEMV_OP is None:
        import jax  # noqa: F401  (force loud failure if JAX is missing)

        from sglang_tpu.pallas_jax_op import cpu_export_jax_op

        def _op(
            x: jax.Array, w: jax.Array, out_scale: jax.Array, inv_x: jax.Array
        ) -> jax.Array:
            return _static_fp8_gemv.static_fp8_gemv_jax(
                x, w, out_scale, inv_x, _static_fp8_gemv.block_k(x.shape[1], w.shape[1])
            )

        def _fake(x, w, out_scale, inv_x):
            return x.new_empty((x.shape[0], w.shape[1]))

        op = cpu_export_jax_op("sglang_tpu_pallas::static_fp8_gemv", _op)
        op.register_fake(_fake)
        _STATIC_FP8_GEMV_OP = op

        def _op_vw(
            x: jax.Array, w: jax.Array, out_scale: jax.Array, inv_x: jax.Array
        ) -> jax.Array:
            return _static_fp8_gemv.static_fp8_gemv_jax(
                x,
                w,
                out_scale,
                inv_x,
                _static_fp8_gemv.block_k(x.shape[1], w.shape[1]),
                vmem_weight=True,
            )

        op_vw = cpu_export_jax_op("sglang_tpu_pallas::static_fp8_gemv_vw", _op_vw)
        op_vw.register_fake(_fake)
        _STATIC_FP8_GEMV_VW_OP = op_vw
    _STATIC_FP8_GEMV_READY = True


def static_fp8_gemv_with_weight(
    x: torch.Tensor, w: StaticFp8Weight, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """``w``'s Pallas GEMV reading ``weight`` (a copy of ``w.weight``, e.g.
    already prefetched into VMEM) instead of ``w.weight``; None when the Pallas
    GEMV does not apply to ``x``."""
    if not _static_fp8_gemv_eligible(x, w) or weight.shape != w.weight.shape:
        return None
    out = _STATIC_FP8_GEMV_VW_OP(x, weight, w.out_scale, w.inv_x)
    return out[:, : w.n_out] if w.n_out else out


def static_fp8_gemv_enabled() -> bool:
    """Whether the static fp8 Pallas GEMV is registered."""
    return _STATIC_FP8_GEMV_READY


def _static_fp8_gemv_eligible(x: torch.Tensor, w: StaticFp8Weight) -> bool:
    return (
        _STATIC_FP8_GEMV_READY
        and x.dim() == 2
        and 0 < x.shape[0] <= _static_fp8_gemv.MAX_TOKENS
        and x.dtype == torch.bfloat16
        # The binder pads N to a 128 multiple only when the op is registered.
        and w.weight.shape[1] % 128 == 0
        and _static_fp8_gemv.block_k(x.shape[1], w.weight.shape[1]) > 0
    )


def pad_static_fp8_n(w: StaticFp8Weight, force: bool = False) -> StaticFp8Weight:
    """Zero-pad N to a 128 multiple (``n_out`` keeps the real width).

    An unaligned fp8 [K, N] operand makes XLA relayout the whole weight before
    every call (Kimi-K3 MLA q_a, N=2112: 166 us per call). Padding is only
    applied when the kernel is registered (or ``force``). The pad is cloned
    into a base tensor: a view graph input costs an eager as_strided per step.
    """
    n = w.weight.shape[1]
    if not (_STATIC_FP8_GEMV_READY or force) or n % 128 == 0:
        return w
    extra = 128 - n % 128
    weight = (
        torch.nn.functional.pad(w.weight.view(torch.uint8), (0, extra))
        .view(w.weight.dtype)
        .clone()
    )
    out_scale = torch.nn.functional.pad(w.out_scale, (0, extra)).clone()
    return w._replace(weight=weight, out_scale=out_scale, n_out=n)
