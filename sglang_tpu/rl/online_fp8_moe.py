# SPDX-License-Identifier: Apache-2.0
"""Online channelwise FP8 quantization of unquantized TPU MoE weights (``--quantization fp8``).

The rl.fp8_reload hook routes Fp8MoEMethod.process_weights_after_loading here, at
startup and after every RL weight reload.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from sglang.srt.layers.quantization.fp8 import _require_fp4_dtype
from sglang.srt.layers.utils import copy_or_rebind_param
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_parallel
from sglang_tpu.fp8_moe import (
    _quantize_moe_weight_channelwise,
    prepare_tpu_fp8_moe_weights,
)

logger = logging.getLogger(__name__)


def prepare_tpu_online_fp8_moe_weights(
    layer: torch.nn.Module,
    *,
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> None:
    """Quantize unquantized MoE weights (``--quantization fp8``) to channelwise FP8 on TPU."""
    device = layer.w13_weight.device
    # The float32 chunk budget of _requantize_tpu_fp8_moe_block_to_channelwise.
    free_bytes = current_platform.get_available_memory()[0]
    target_transient_bytes = int(min(2 * 1024**3, max(256 * 1024**2, free_bytes // 4)))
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
            # Drain so this chunk's float32 transient frees before the next.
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


def finalize_tpu_fp8_moe_after_loading(
    method: Any, layer: torch.nn.Module, *, fp4_experts: bool
) -> None:
    """Run fused-RS selection and dispatcher quant config setup after online TPU FP8 or FP4 MoE.

    Mirrors the fused-RS selection of TpuFp8MoEMethod._prepare_weights_for_backend
    and the dispatcher setup of Fp8MoEMethod.process_weights_after_loading, which
    this path replaces; keep them in sync.
    """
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
                    # Semantic, as core reports its own uint8-packed FP4 experts.
                    _require_fp4_dtype() if fp4_experts else layer.w13_weight.dtype,
                    method._aiter_moe_quant_type(),
                    gate_up_interleaved=getattr(
                        layer, "_aiter_gate_up_interleaved", None
                    ),
                ),
                "use_mxfp8": False,
            }
        )
