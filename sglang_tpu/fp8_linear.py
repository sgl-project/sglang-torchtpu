# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/layers/common/quantization.py
# Copyright 2025 Google LLC
"""TPU FP8 dense linear helpers."""

import logging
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


def pad_block_scale_tail(
    loaded_weight: torch.Tensor, dim: int, blocks: int
) -> torch.Tensor:
    """Zero-pad a blockwise scale tensor along ``dim`` when TP-padded weights exceed the tail."""
    shortfall = blocks - loaded_weight.size(dim)
    if shortfall <= 0:
        return loaded_weight
    pad_shape = list(loaded_weight.shape)
    pad_shape[dim] = shortfall
    pad = torch.zeros(pad_shape, dtype=loaded_weight.dtype, device=loaded_weight.device)
    return torch.cat([loaded_weight, pad], dim=dim)


def make_tpu_block_scale_loader(
    layer: Module,
    fallback_loader: Callable | None,
    *,
    weight_block_size: list[int] | tuple[int, int],
) -> Callable | None:
    """Return a block-FP8 scale loader matching ``compute_tpu_fp8_linear_scale_shape``.

    For ``MergedColumnParallelLinear``, ``QKVParallelLinear``, and
    ``RowParallelLinear``, each TP shard owns every global scale block it
    overlaps (including sub-block shards and tail-padded checkpoints). Other
    layers keep ``fallback_loader`` unchanged.
    """
    from sglang.srt.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )
    from sglang.srt.layers.parameter import BlockQuantScaleParameter

    block_n, block_k = weight_block_size[0], weight_block_size[1]

    if isinstance(layer, MergedColumnParallelLinear):

        def _load_merged(
            param,
            loaded_weight: torch.Tensor,
            loaded_shard_id: tuple[int, ...] | int | None = None,
        ):
            if not isinstance(param, BlockQuantScaleParameter) or getattr(
                param, "format_ue8m0", False
            ):
                return fallback_loader(param, loaded_weight, loaded_shard_id)
            tp_rank, tp_size = get_group_rank_size(layer.tp_group)
            if loaded_shard_id is None or isinstance(loaded_shard_id, tuple):
                param_offset = 0
                loaded_block_offsets = [0]
                for output_size in layer.output_sizes[:-1]:
                    loaded_block_offsets.append(
                        loaded_block_offsets[-1]
                        + (output_size + block_n - 1) // block_n
                    )
                for shard_id, output_size in enumerate(layer.output_sizes):
                    local_size = output_size // tp_size
                    global_start = tp_rank * local_size
                    block_start = global_start // block_n
                    block_end = (global_start + local_size + block_n - 1) // block_n
                    block_count = block_end - block_start
                    param_data = param.data.narrow(
                        param.output_dim, param_offset, block_count
                    )
                    loaded_weight_shard = loaded_weight.narrow(
                        param.output_dim,
                        loaded_block_offsets[shard_id] + block_start,
                        block_count,
                    )
                    assert param_data.shape == loaded_weight_shard.shape
                    param_data.copy_(loaded_weight_shard)
                    param_offset += block_count
                return

            assert loaded_shard_id < len(layer.output_sizes)
            local_size = layer.output_sizes[loaded_shard_id] // tp_size
            global_start = tp_rank * local_size
            shard_offset = sum(
                (
                    tp_rank * layer.output_sizes[i] // tp_size
                    + layer.output_sizes[i] // tp_size
                    + block_n
                    - 1
                )
                // block_n
                - (tp_rank * layer.output_sizes[i] // tp_size) // block_n
                for i in range(loaded_shard_id)
            )
            shard_size = (
                global_start + local_size + block_n - 1
            ) // block_n - global_start // block_n
            loaded_weight = pad_block_scale_tail(
                loaded_weight,
                param.output_dim,
                global_start // block_n + shard_size,
            )
            loaded_weight = loaded_weight.narrow(
                param.output_dim, global_start // block_n, shard_size
            )
            param_data = param.data.narrow(param.output_dim, shard_offset, shard_size)
            assert param_data.shape == loaded_weight.shape
            param_data.copy_(loaded_weight)

        return _load_merged

    if isinstance(layer, QKVParallelLinear):

        def _load_qkv(
            param,
            loaded_weight: torch.Tensor,
            loaded_shard_id: Optional[str] = None,
        ):
            if not isinstance(param, BlockQuantScaleParameter) or getattr(
                param, "format_ue8m0", False
            ):
                return fallback_loader(param, loaded_weight, loaded_shard_id)
            tp_rank, tp_size = get_group_rank_size(layer.tp_group)
            kv_tp_rank, _ = get_group_rank_size(layer.kv_tp_group)
            if loaded_shard_id is None:
                param_offset = 0
                loaded_block_offsets = [0]
                loaded_output_sizes = [
                    layer.total_num_heads * layer.head_size,
                    layer.total_num_kv_heads * layer.head_size,
                    layer.total_num_kv_heads * layer.v_head_size,
                ]
                for output_size in loaded_output_sizes[:-1]:
                    loaded_block_offsets.append(
                        loaded_block_offsets[-1]
                        + (output_size + block_n - 1) // block_n
                    )
                for shard_idx, (shard_id, output_size) in enumerate(
                    zip(("q", "k", "v"), layer.output_sizes)
                ):
                    local_size = output_size // tp_size
                    source_rank = (
                        tp_rank
                        if shard_id == "q"
                        else kv_tp_rank // layer.num_kv_head_replicas
                    )
                    global_start = source_rank * local_size
                    block_start = global_start // block_n
                    block_end = (global_start + local_size + block_n - 1) // block_n
                    block_count = block_end - block_start
                    param_data = param.data.narrow(
                        param.output_dim, param_offset, block_count
                    )
                    loaded_weight_shard = loaded_weight.narrow(
                        param.output_dim,
                        loaded_block_offsets[shard_idx] + block_start,
                        block_count,
                    )
                    assert param_data.shape == loaded_weight_shard.shape
                    param_data.copy_(loaded_weight_shard)
                    param_offset += block_count
                return

            assert loaded_shard_id in ("q", "k", "v")
            shard_idx = {"q": 0, "k": 1, "v": 2}[loaded_shard_id]
            local_size = layer.output_sizes[shard_idx] // tp_size
            source_rank = (
                tp_rank
                if loaded_shard_id == "q"
                else kv_tp_rank // layer.num_kv_head_replicas
            )
            global_start = source_rank * local_size
            param_offset = sum(
                (
                    tp_rank * layer.output_sizes[i] // tp_size
                    + layer.output_sizes[i] // tp_size
                    + block_n
                    - 1
                )
                // block_n
                - (tp_rank * layer.output_sizes[i] // tp_size) // block_n
                for i in range(shard_idx)
            )
            shard_size = (
                global_start + local_size + block_n - 1
            ) // block_n - global_start // block_n
            loaded_weight = pad_block_scale_tail(
                loaded_weight,
                param.output_dim,
                global_start // block_n + shard_size,
            )
            loaded_weight = loaded_weight.narrow(
                param.output_dim, global_start // block_n, shard_size
            )
            param_data = param.data.narrow(param.output_dim, param_offset, shard_size)
            assert param_data.shape == loaded_weight.shape
            param_data.copy_(loaded_weight)

        return _load_qkv

    if isinstance(layer, RowParallelLinear):

        def _load_row(param, loaded_weight: torch.Tensor):
            if not isinstance(param, BlockQuantScaleParameter) or getattr(
                param, "format_ue8m0", False
            ):
                return fallback_loader(param, loaded_weight)
            if len(loaded_weight.shape) == 0:
                assert loaded_weight.numel() == 1
                loaded_weight = loaded_weight.reshape(1)
            tp_rank, _ = get_group_rank_size(layer.tp_group)
            global_start = tp_rank * layer.input_size_per_partition
            block_start = global_start // block_k
            block_end = (
                global_start + layer.input_size_per_partition + block_k - 1
            ) // block_k
            block_count = block_end - block_start
            loaded_weight = pad_block_scale_tail(
                loaded_weight, param.input_dim, block_end
            )
            loaded_weight = loaded_weight.narrow(
                param.input_dim, block_start, block_count
            )
            assert param.data.shape == loaded_weight.shape
            param.data.copy_(loaded_weight)

        return _load_row

    return fallback_loader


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


def apply_tpu_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None,
    bias: torch.Tensor | None = None,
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
        return out.reshape(out_shape)
    x_2d, pad = _pad_rows_to_scaled_mm_alignment(x_2d)
    x_q, x_scale = _quantize_activation_per_row(x_2d, weight.dtype)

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
    out = out.to(x.dtype).reshape(out_shape)
    if bias is not None:
        out = out + bias
    return out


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

    return supports(tokens, k, n)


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
