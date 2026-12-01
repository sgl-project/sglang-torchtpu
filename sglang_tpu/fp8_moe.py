# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/layers/vllm/quantization/fp8.py
# Copyright 2025 Google LLC
"""TPU FP8 MoE helpers.

TPU MoE follows the same backend-dispatch shape as upstream SGLang MoE:
weights are formatted once after loading, then runtime calls a fused grouped
GEMM backend. Today that backend is the Pallas gmm_v2 bridge. Once torch_tpu
registers scaled grouped matmul ops, channelwise/blockwise paths can move to
native torch here without touching the generic FP8 quantization method.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.parameter import Parameter

from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
from sglang.srt.layers.quantization.fp8_utils import block_quant_dequant
from sglang.srt.layers.utils import copy_or_rebind_param
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import print_warning_once
from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)


def _free_replaced_storage(old: torch.Tensor, new: torch.Tensor) -> None:
    if old.untyped_storage().data_ptr() != new.untyped_storage().data_ptr():
        old.untyped_storage().resize_(0)


def _clear_replaced_param(module: torch.nn.Module, name: str) -> None:
    param = getattr(module, name, None)
    if not isinstance(param, Parameter):
        setattr(module, name, None)
        return

    old = param.data
    param.data = torch.empty(0, dtype=old.dtype, device=old.device)
    _free_replaced_storage(old, param.data)
    setattr(module, name, None)


def _replace_tpu_param_from_cpu(param: Parameter, new_cpu: torch.Tensor) -> None:
    device = param.data.device
    dtype = param.data.dtype
    old = param.data
    param.data = torch.empty(0, dtype=dtype, device=device)
    _free_replaced_storage(old, param.data)
    param.data = new_cpu.to(device=device, dtype=dtype)


def _get_tpu_fp8_runtime() -> str:
    return get_exec().kernel.tpu_fp8_runtime


def _quantize_moe_weight_channelwise(
    weight: torch.Tensor,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    # ``weight`` is the float32 dequant of a block-FP8 weight (expanded from fp8
    # so a fresh per-output-channel scale can be computed; see the caller), and
    # ``out_dtype`` is the fp8 dtype to requantize it back to. The two differ on
    # purpose: the input is the high-precision intermediate, the output is fp8
    # storage.
    dtype = out_dtype
    dtype_max = torch.finfo(dtype).max
    weight_scale = torch.clamp(
        weight.abs().amax(dim=2, keepdim=True).float() / dtype_max,
        min=1e-12,
    )
    weight_q = torch.clamp(
        weight.float() / weight_scale,
        min=-dtype_max,
        max=dtype_max,
    ).to(dtype)
    return weight_q, weight_scale.squeeze(-1)


def _requantize_tpu_fp8_moe_block_to_channelwise(
    layer: torch.nn.Module,
    block_size: list[int] | tuple[int, int],
) -> None:
    # Convert block-FP8 MoE weights to channelwise-FP8 one expert-chunk at a
    # time, overwriting the weight in place. Chunking (with a drain between
    # chunks) keeps the float32 dequant transient small -- the whole [E, N, K]
    # stack is ~2GB at tp8/ep8 and OOMs the thin post-load HBM headroom. It's
    # exact because the channelwise scale is per-(expert, out-channel), so each
    # expert converts independently of the rest.
    #
    # Size the per-chunk scratch to a fraction of free HBM: headroom-rich setups
    # get bigger chunks (fewer syncs -> faster load), tight ones stay small.
    # Clamp to [256 MiB, 2 GiB] -- below 256 MiB the per-chunk sync overhead
    # dominates; above 2 GiB risks the thin post-load headroom.
    free_bytes = current_platform.get_available_memory()[0]
    target_transient_bytes = int(min(2 * 1024**3, max(256 * 1024**2, free_bytes // 4)))
    for w_name, scale_inv_name in (
        ("w13_weight", "w13_weight_scale_inv"),
        ("w2_weight", "w2_weight_scale_inv"),
    ):
        w_param = getattr(layer, w_name)
        scale_inv = getattr(layer, scale_inv_name).data
        fp8_dtype = w_param.data.dtype  # capture FP8 target before any dequant
        num_experts, n, k = w_param.shape
        chunk = max(1, target_transient_bytes // max(1, n * k * 4))
        scales = []
        for c0 in range(0, num_experts, chunk):
            c1 = min(c0 + chunk, num_experts)
            # Dequant only this expert-chunk's blocks (its K axis is complete,
            # so its channelwise amax is exact); the rest stay FP8 on device.
            w_chunk = block_quant_dequant(
                w_param.data[c0:c1], scale_inv[c0:c1], block_size, torch.float32
            )
            q_chunk, s_chunk = _quantize_moe_weight_channelwise(w_chunk, fp8_dtype)
            del w_chunk
            w_param.data[c0:c1].copy_(q_chunk)
            del q_chunk
            scales.append(s_chunk)
            # Drain so this chunk's float32 transient frees before the next.
            torch.accelerator.synchronize()
        copy_or_rebind_param(layer, f"{w_name}_scale", torch.cat(scales, dim=0))
        _clear_replaced_param(layer, scale_inv_name)
    layer.weight_block_size = None


def _own_storage(t: torch.Tensor) -> torch.Tensor:
    """Return ``t`` backed by its own buffer of exactly ``t``'s shape.

    ``base[:, None, None, :]`` on a contiguous ``[E, N]`` tensor is *already*
    contiguous, so ``.contiguous()`` returns the view unchanged and the
    parameter keeps the base's 2-D device buffer while declaring a 4-D shape.
    torch_tpu then has to reconcile the two on every use. On torch_tpu 0.2 even
    a device-side clone (or ``empty().copy_()``) of that shape is relaid out by
    an ``execute_as_strided`` program at every compiled call; a buffer moved
    from the host is not, so device tensors go through the host (load time
    only). A host tensor that owns its buffer is returned as is.
    """
    if t.device.type == "cpu":
        return t if t._base is None else t.clone()
    return t.cpu().to(t.device)


def _to_tpu_fp8_moe_scale_layout(
    scale: torch.Tensor,
    out_size: int,
) -> torch.Tensor:
    """Convert per-expert FP8 MoE scales to gmm_v2's RHS scale layout."""
    # TODO(torch_tpu): gmm_v2 has historically stored TPU MoE scales in bf16.
    # Check fp32 scale storage/compute for accuracy before changing this layout.
    scale = scale.to(
        torch.float32 if envs.SGLANG_TPU_FP8_MOE_FP32_SCALES.get() else torch.bfloat16
    )
    if scale.dim() == 1:
        scale = scale[:, None].expand(-1, out_size)
    elif scale.dim() == 2:
        if scale.shape[1] == 1:
            scale = scale.expand(-1, out_size)
        elif scale.shape[1] == 2 and out_size % 2 == 0:
            scale = scale.repeat_interleave(out_size // 2, dim=1)
        elif scale.shape[1] != out_size:
            raise ValueError(
                "Unsupported TPU FP8 MoE scale shape: "
                f"{tuple(scale.shape)} for {out_size=}"
            )
    elif scale.dim() == 4:
        if scale.shape[1:] != (1, 1, out_size):
            raise ValueError(
                "Unsupported TPU FP8 MoE scale shape: "
                f"{tuple(scale.shape)} for {out_size=}"
            )
        return _own_storage(scale.contiguous())
    else:
        raise ValueError(
            "Unsupported TPU FP8 MoE scale rank: "
            f"{scale.dim()} for shape {tuple(scale.shape)}"
        )
    return _own_storage(scale[:, None, None, :].contiguous())


def _to_tpu_fp8_moe_block_scale_layout(
    scale: torch.Tensor,
    out_size: int,
) -> torch.Tensor:
    """Convert block FP8 MoE scales to gmm_v2's RHS scale layout."""
    scale_tile_n = 512
    scale_block_n = 128
    scale_tile_stride = 128
    # TODO(torch_tpu): gmm_v2 has historically stored TPU MoE scales in bf16.
    # Check fp32 scale storage/compute for accuracy before changing this layout.
    scale = scale.to(
        torch.float32 if envs.SGLANG_TPU_FP8_MOE_FP32_SCALES.get() else torch.bfloat16
    )
    if scale.dim() == 4:
        if scale.shape[2] != 1:
            raise ValueError(
                "Unsupported TPU FP8 MoE block scale shape: "
                f"{tuple(scale.shape)} for {out_size=}"
            )
        if scale.shape[-1] == out_size:
            return _own_storage(scale.contiguous())
        scale = scale.squeeze(2)
    if scale.dim() != 3:
        raise ValueError(
            "Unsupported TPU FP8 MoE block scale rank: "
            f"{scale.dim()} for shape {tuple(scale.shape)}"
        )

    scale = scale.transpose(1, 2).contiguous()
    if out_size % scale.shape[2] != 0:
        raise ValueError(
            "TPU FP8 MoE block scale output blocks do not cover output channels: "
            f"{tuple(scale.shape)} for {out_size=}"
        )
    block_n = out_size // scale.shape[2]
    compact = envs.SGLANG_TPU_FP8_MOE_COMPACT_SCALES.get()
    compact_w1 = envs.SGLANG_TPU_FP8_MOE_COMPACT_W1_SCALES.get()
    compact_w2 = envs.SGLANG_TPU_FP8_MOE_COMPACT_W2_SCALES.get()
    use_compact_scales = (
        compact
        or (compact_w1 and out_size == 5120)
        or (compact_w2 and out_size == 6144)
    )
    if not use_compact_scales:
        return _own_storage(
            scale.repeat_interleave(block_n, dim=2)[:, :, None, :].contiguous()
        )
    if block_n > scale_block_n:
        if block_n % scale_block_n != 0:
            raise ValueError(
                "Unsupported TPU FP8 MoE block scale output block size: "
                f"{block_n=} for {out_size=} and scale shape {tuple(scale.shape)}"
            )
        scale = scale.repeat_interleave(block_n // scale_block_n, dim=2)
        block_n = scale_block_n
    if block_n == scale_block_n and out_size > scale_tile_n:
        if out_size % scale_tile_n != 0:
            raise ValueError(
                "TPU FP8 MoE compact scale layout requires output size divisible by "
                f"{scale_tile_n}, got {out_size=}"
            )
        scale_blocks_per_tile = scale_tile_n // scale_block_n
        num_tiles = out_size // scale_tile_n
        expected_blocks = num_tiles * scale_blocks_per_tile
        if scale.shape[2] != expected_blocks:
            raise ValueError(
                "TPU FP8 MoE compact scale block count mismatch: "
                f"{tuple(scale.shape)} for {out_size=}, expected {expected_blocks}"
            )
        tiled_scale = torch.zeros(
            scale.shape[0],
            scale.shape[1],
            num_tiles * scale_tile_stride,
            dtype=scale.dtype,
            device=scale.device,
        )
        for tile_id in range(num_tiles):
            src_start = tile_id * scale_blocks_per_tile
            dst_start = tile_id * scale_tile_stride
            tiled_scale[:, :, dst_start : dst_start + scale_blocks_per_tile].copy_(
                scale[:, :, src_start : src_start + scale_blocks_per_tile]
            )
        scale = tiled_scale
    return _own_storage(scale[:, :, None, :].contiguous())


@dataclass(frozen=True)
class _MoeParamReloadSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype
    attrs: dict[str, Any]


@dataclass(frozen=True)
class _TpuFp8MoeReloadSpec:
    w13_weight: _MoeParamReloadSpec
    w2_weight: _MoeParamReloadSpec
    w13_weight_scale: _MoeParamReloadSpec | None
    w2_weight_scale: _MoeParamReloadSpec | None
    w13_weight_scale_inv: _MoeParamReloadSpec | None
    w2_weight_scale_inv: _MoeParamReloadSpec | None


_RELOAD_SENTINEL_FP8_BYTE = 0x7F
_RELOAD_SENTINEL_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_RELOAD_SENTINEL_CHECK_CHUNK_BYTES = 256 * 1024**2
_pending_reload_sentinel_checks: list[tuple[str, torch.Tensor]] = []


def new_reload_weight_buffer(
    layer: torch.nn.Module,
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Allocate a restored weight filled with NaN, so a reload that never writes it is caught."""
    if dtype in _RELOAD_SENTINEL_FP8_DTYPES:
        buf = torch.full(
            shape, _RELOAD_SENTINEL_FP8_BYTE, dtype=torch.uint8, device=device
        ).view(dtype)
    elif dtype.is_floating_point:
        buf = torch.full(shape, float("nan"), dtype=dtype, device=device)
    else:
        return torch.zeros(shape, dtype=dtype, device=device)
    layer._tpu_fp8_reload_sentinel_names = [
        *getattr(layer, "_tpu_fp8_reload_sentinel_names", ()),
        name,
    ]
    return buf


def _chunk_has_reload_sentinel(chunk: torch.Tensor) -> torch.Tensor:
    if chunk.dtype in _RELOAD_SENTINEL_FP8_DTYPES:
        return chunk.view(torch.uint8).eq(_RELOAD_SENTINEL_FP8_BYTE).any()
    return chunk.isnan().any()


def queue_reload_sentinel_checks(layer: torch.nn.Module) -> None:
    """Before post-processing a restored layer, queue an on-device check for unwritten sentinels."""
    names = layer.__dict__.pop("_tpu_fp8_reload_sentinel_names", None)
    if not names:
        return
    label = getattr(layer, "prefix", None) or type(layer).__name__
    for name in names:
        weight = getattr(layer, name).data
        row_bytes = max(1, weight[0].numel() * weight.element_size())
        rows = max(1, _RELOAD_SENTINEL_CHECK_CHUNK_BYTES // row_bytes)
        flags = [
            _chunk_has_reload_sentinel(weight[r : r + rows])
            for r in range(0, weight.shape[0], rows)
        ]
        _pending_reload_sentinel_checks.append(
            (f"{label}.{name}", torch.stack(flags).any())
        )


def discard_reload_sentinel_checks() -> None:
    _pending_reload_sentinel_checks.clear()


def raise_if_reload_left_sentinels() -> None:
    """Fail the reload when a restored weight was post-processed without being loaded."""
    checks = list(_pending_reload_sentinel_checks)
    _pending_reload_sentinel_checks.clear()
    if not checks:
        return
    unwritten = torch.stack([flag for _, flag in checks]).cpu().tolist()
    missing = [name for (name, _), bad in zip(checks, unwritten) if bad]
    if missing:
        raise RuntimeError(
            f"TPU FP8 weight reload restored {len(missing)} weights that the "
            f"reload did not fully write, e.g. {missing[:5]}; post-processing "
            "them would quantize uninitialized memory. Send every weight of "
            "the restored layers in each weight-update session."
        )


def _snapshot_moe_param(
    layer: torch.nn.Module, name: str
) -> _MoeParamReloadSpec | None:
    param = getattr(layer, name, None)
    if not isinstance(param, Parameter):
        return None
    return _MoeParamReloadSpec(
        shape=tuple(param.shape),
        dtype=param.dtype,
        attrs={
            k: v for k, v in param.__dict__.items() if not isinstance(v, torch.Tensor)
        },
    )


def record_tpu_fp8_moe_reload_state(layer: torch.nn.Module) -> None:
    """Record canonical [E, N, K] shapes and scale metadata before TPU layout conversion."""
    if getattr(layer, "_tpu_fp8_moe_reload_spec", None) is not None:
        return
    w13 = _snapshot_moe_param(layer, "w13_weight")
    w2 = _snapshot_moe_param(layer, "w2_weight")
    if w13 is None or w2 is None:
        return
    layer._tpu_fp8_moe_reload_spec = _TpuFp8MoeReloadSpec(
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale=_snapshot_moe_param(layer, "w13_weight_scale"),
        w2_weight_scale=_snapshot_moe_param(layer, "w2_weight_scale"),
        w13_weight_scale_inv=_snapshot_moe_param(layer, "w13_weight_scale_inv"),
        w2_weight_scale_inv=_snapshot_moe_param(layer, "w2_weight_scale_inv"),
    )


def _restore_moe_param(
    layer: torch.nn.Module,
    name: str,
    spec: _MoeParamReloadSpec | None,
    *,
    device: torch.device,
    fill_ones: bool,
) -> None:
    if spec is None:
        return
    if fill_ones:
        init_fn = torch.zeros if spec.dtype == torch.uint8 else torch.ones
    else:

        def init_fn(shape, *, dtype, device):
            return new_reload_weight_buffer(layer, name, shape, dtype, device)

    existing = getattr(layer, name, None)
    if isinstance(existing, Parameter):
        if tuple(existing.shape) != spec.shape or existing.dtype != spec.dtype:
            copy_or_rebind_param(
                layer, name, init_fn(spec.shape, dtype=spec.dtype, device=device)
            )
        elif fill_ones:
            existing.data.fill_(0 if spec.dtype == torch.uint8 else 1)
        param = getattr(layer, name)
    else:
        param = Parameter(
            init_fn(spec.shape, dtype=spec.dtype, device=device),
            requires_grad=False,
        )
        layer.register_parameter(name, param)
    for attr_key, attr_val in spec.attrs.items():
        setattr(param, attr_key, attr_val)


def restore_tpu_fp8_moe_weights_before_loading(layer: torch.nn.Module) -> None:
    """Restore canonical [E, N, K] shapes and scale buffers before an online RL reload."""
    spec: _TpuFp8MoeReloadSpec | None = getattr(layer, "_tpu_fp8_moe_reload_spec", None)
    if spec is None:
        return
    device = layer.w13_weight.device
    _restore_moe_param(
        layer, "w13_weight", spec.w13_weight, device=device, fill_ones=False
    )
    _restore_moe_param(
        layer, "w2_weight", spec.w2_weight, device=device, fill_ones=False
    )
    _restore_moe_param(
        layer, "w13_weight_scale", spec.w13_weight_scale, device=device, fill_ones=True
    )
    _restore_moe_param(
        layer, "w2_weight_scale", spec.w2_weight_scale, device=device, fill_ones=True
    )
    _restore_moe_param(
        layer,
        "w13_weight_scale_inv",
        spec.w13_weight_scale_inv,
        device=device,
        fill_ones=True,
    )
    _restore_moe_param(
        layer,
        "w2_weight_scale_inv",
        spec.w2_weight_scale_inv,
        device=device,
        fill_ones=True,
    )


def _transient_chunk_budget_bytes(device: torch.device) -> int:
    if device.type == "cpu":
        return 256 * 1024**2
    try:
        free_bytes = current_platform.get_available_memory()[0]
    except Exception:
        free_bytes = 1024**3
    return int(min(2 * 1024**3, max(256 * 1024**2, free_bytes // 4)))


def prepare_tpu_online_fp8_moe_weights(
    layer: torch.nn.Module,
    *,
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> None:
    """Quantize unquantized MoE weights (``--quantization fp8``) to channelwise FP8 on TPU."""
    record_tpu_fp8_moe_reload_state(layer)
    device = layer.w13_weight.device
    target_transient_bytes = _transient_chunk_budget_bytes(device)
    for w_name in ("w13_weight", "w2_weight"):
        w_param = getattr(layer, w_name)
        num_experts, n, k = w_param.shape
        chunk = max(1, target_transient_bytes // max(1, n * k * 4))
        q_weight = torch.empty((num_experts, n, k), dtype=dtype, device=device)
        scales = []
        for c0 in range(0, num_experts, chunk):
            c1 = min(c0 + chunk, num_experts)
            q_chunk, s_chunk = _quantize_moe_weight_channelwise(
                w_param.data[c0:c1].to(torch.float32), dtype
            )
            q_weight[c0:c1].copy_(q_chunk)
            del q_chunk
            scales.append(s_chunk)
            if device.type != "cpu":
                torch.accelerator.synchronize()
        copy_or_rebind_param(layer, w_name, q_weight)
        copy_or_rebind_param(layer, f"{w_name}_scale", torch.cat(scales, dim=0))

    prepare_tpu_fp8_moe_weights(
        layer,
        block_quant=False,
        weight_block_size=None,
        use_mxfp8=False,
        is_fp4_expert=False,
    )


def finalize_tpu_fp8_moe_after_loading(method: Any, layer: torch.nn.Module) -> None:
    """Run fused-RS selection and dispatcher quant config setup after online TPU FP8 MoE."""
    from sglang.srt.layers.moe import get_moe_runner_backend

    moe_runner_backend = get_moe_runner_backend()
    if moe_runner_backend.is_auto() or moe_runner_backend.is_pallas_tpu_fused_rs():
        from sglang_tpu.fp8_moe_fused_rs import prepare_fp8_fused_rs

        method.handles_moe_reduction = prepare_fp8_fused_rs(layer)
        if method.handles_moe_reduction and get_parallel().tp_rank == 0:
            logger.info_once("Using TPU Pallas FP8 fused-RS MoE backend")
        if (
            moe_runner_backend.is_pallas_tpu_fused_rs()
            and not method.handles_moe_reduction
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
        from sglang.srt.layers.moe.token_dispatcher.base import (
            build_dispatcher_quant_config,
        )

        kernel_quant_config = getattr(
            getattr(layer, "w13_kernel", None), "DISPATCHER_QUANT_CONFIG", None
        )
        layer.dispatcher.set_quant_config(
            kernel_quant_config
            if kernel_quant_config is not None
            else {
                **build_dispatcher_quant_config(
                    layer,
                    layer.w13_weight.dtype,
                    method._aiter_moe_quant_type(),
                    gate_up_interleaved=getattr(
                        layer, "_aiter_gate_up_interleaved", None
                    ),
                ),
                "use_mxfp8": False,
            }
        )


def prepare_tpu_fp8_moe_weights(
    layer: torch.nn.Module,
    *,
    block_quant: bool,
    weight_block_size: list[int] | tuple[int, int] | None,
    use_mxfp8: bool,
    is_fp4_expert: bool,
) -> None:
    """Format FP8 or MXFP4 MoE weights/scales for the TPU Pallas gmm_v2 backend."""
    if not is_fp4_expert and not use_mxfp8:
        record_tpu_fp8_moe_reload_state(layer)
    if use_mxfp8:
        raise NotImplementedError(
            "TPU FP8 MoE currently does not support MXFP8 experts."
        )
    if is_fp4_expert:
        from sglang_tpu.dsv4_mxfp4_moe import prepare_tpu_dsv4_mxfp4_moe_weights

        prepare_tpu_dsv4_mxfp4_moe_weights(layer)
        return

    layer.weight_block_size = weight_block_size if block_quant else None
    if block_quant and weight_block_size is None:
        raise ValueError("TPU block-FP8 MoE requires weight_block_size.")

    pipeline_stage = get_parallel().pp_size > 1
    if pipeline_stage:
        # A pipeline stage holds every expert of its layers on one device, so
        # the runtime weights are converted and transposed a few experts at a
        # time instead of through whole-layer intermediates.
        from sglang_tpu.expert_loading import (
            prepare_pipeline_stage_fp8_moe_weights,
        )

        block_quant = prepare_pipeline_stage_fp8_moe_weights(
            layer, block_quant=block_quant, weight_block_size=weight_block_size
        )
    elif block_quant and _get_tpu_fp8_runtime() == "channelwise":
        print_warning_once(
            "TPU FP8 MoE is converting block-FP8 checkpoint weights to "
            "channelwise runtime scales by default for performance. Use "
            "--tpu-fp8-runtime=channelwise to make this explicit, or "
            "--tpu-fp8-runtime=blockwise to preserve blockwise runtime scales."
        )
        _requantize_tpu_fp8_moe_block_to_channelwise(layer, weight_block_size)
        block_quant = False

    # gmm_v2 consumes RHS weights as [expert, K, N]. SGLang loads MoE weights
    # as [expert, N, K], so make the TPU runtime layout explicit at load time.
    if not pipeline_stage:
        for name in ("w13_weight", "w2_weight"):
            param = getattr(layer, name)
            param.data = param.data.transpose(1, 2).contiguous()

    if block_quant:
        old_w13_scale = layer.w13_weight_scale_inv.data
        old_w2_scale = layer.w2_weight_scale_inv.data
        w13_scale = _to_tpu_fp8_moe_block_scale_layout(
            old_w13_scale,
            layer.w13_weight.shape[-1],
        )
        w2_scale = _to_tpu_fp8_moe_block_scale_layout(
            old_w2_scale,
            layer.w2_weight.shape[-1],
        )
        copy_or_rebind_param(layer, "w13_weight_scale_inv", w13_scale)
        copy_or_rebind_param(layer, "w2_weight_scale_inv", w2_scale)
        _free_replaced_storage(old_w13_scale, layer.w13_weight_scale_inv.data)
        _free_replaced_storage(old_w2_scale, layer.w2_weight_scale_inv.data)
    else:
        old_w13_scale = layer.w13_weight_scale.data
        old_w2_scale = layer.w2_weight_scale.data
        w13_scale = _to_tpu_fp8_moe_scale_layout(
            old_w13_scale, layer.w13_weight.shape[-1]
        )
        w2_scale = _to_tpu_fp8_moe_scale_layout(old_w2_scale, layer.w2_weight.shape[-1])
        copy_or_rebind_param(layer, "w13_weight_scale", w13_scale)
        copy_or_rebind_param(layer, "w2_weight_scale", w2_scale)
        _free_replaced_storage(old_w13_scale, layer.w13_weight_scale.data)
        _free_replaced_storage(old_w2_scale, layer.w2_weight_scale.data)

    # No per-layer drain here: the requantize loop above already syncs per
    # expert-chunk (bounding the float32 dequant transient), and the loader
    # drains once more via _drain_device_transients_after_module_load() right
    # after this layer's process_weights_after_loading returns.


def apply_tpu_fp8_moe(
    *,
    layer: torch.nn.Module,
    dispatch_output,
    activation: str,
    block_quant: bool,
    apply_router_weight_on_input: bool,
    no_combine: bool = False,
    swiglu_limit: float | None = None,
):
    """Run TPU FP8 MoE through the Pallas fused grouped-GEMM backend."""
    if apply_router_weight_on_input:
        raise NotImplementedError(
            "apply_router_weight_on_input=True is unsupported in the TPU MoE "
            "path: the Pallas fused-MoE kernel takes the raw hidden states and "
            "applies the router weights itself, in the un-permute combine."
        )
    block_quant = block_quant and getattr(layer, "weight_block_size", None) is not None

    x = dispatch_output.hidden_states
    topk_weights, topk_ids, _ = dispatch_output.topk_output
    topk_weights = topk_weights.to(x.dtype)
    # Padded tokens carry expert id -1, which the kernel drops.
    topk_ids = topk_ids.to(torch.int32)
    if layer.num_fused_shared_experts:
        raise NotImplementedError(
            "Fused shared experts are not supported on the TPU MoE path."
        )

    w1_scale = layer.w13_weight_scale_inv if block_quant else layer.w13_weight_scale
    w2_scale = layer.w2_weight_scale_inv if block_quant else layer.w2_weight_scale

    global_num_experts = 0
    expert_group_offset = 0
    ep_size = get_parallel().moe_ep_size
    ep_rank = get_parallel().moe_ep_rank
    if ep_size > 1:
        global_num_experts = layer.num_local_experts * ep_size
        expert_group_offset = ep_rank * layer.num_local_experts

    # Imported here, not at module scope: the Pallas chain pulls in JAX, which
    # the hosted CPU CI agents do not have. Keeping it local lets the weight
    # layout helpers above -- pure host-side torch -- be unit-tested on the CPU
    # lane. See test/registered/unit/hardware_backend/tpu/
    # test_fp8_moe_scale_layout.py.
    from sglang_tpu.moe.pallas.fused_moe_op import fused_moe_call

    # TODO(torch_tpu): try native torch._scaled_grouped_mm for channelwise
    # scales and torch._scaled_grouped_mm_v2 for block scales once torch_tpu
    # registers those ops. Until then, keep MoE on the same backend-dispatched
    # fused grouped-GEMM model used by upstream CUDA paths and vllm-torchtpu.
    if swiglu_limit is not None:
        if activation != "silu":
            raise ValueError("TPU clamped MoE requires silu activation")
        activation = f"silu_and_mul_clamp:{float(swiglu_limit)}"
    output = fused_moe_call(
        hidden_states=x,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        topk=int(topk_ids.shape[-1]),
        activation=activation,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        no_combine=no_combine,
        global_num_experts=global_num_experts,
        expert_group_offset=expert_group_offset,
    )
    return StandardCombineInput(hidden_states=output)
