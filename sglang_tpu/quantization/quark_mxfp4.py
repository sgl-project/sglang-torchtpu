# SPDX-License-Identifier: Apache-2.0
"""TPU schemes for serialized AMD Quark MXFP4 checkpoints.

``register_quark_mxfp4_methods`` (called from ``init_backend``) makes core build
these subclasses wherever ``QuarkConfig`` builds the in-tree scheme. A dense
linear is dequantized to bf16 at load; MoE experts reuse
``prepare_tpu_mxfp4_moe_weights`` and ``apply_tpu_nvfp4_moe``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import Parameter

from sglang.srt.layers.moe import get_moe_runner_backend
from sglang.srt.layers.quantization.mxfp4_tensor import MXFP4QuantizeUtil
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4 import (
    QuarkW4A4MXFP4,
)
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
    QuarkW4A4MXFp4MoE,
)
from sglang.srt.plugins.oot_classes import register_oot_replacement
from sglang_tpu.fp4_moe import apply_tpu_nvfp4_moe
from sglang_tpu.moe.mxfp4_tpu_util import (
    MXFP4_BLOCK_SIZE,
    prepare_tpu_mxfp4_moe_weights,
    prepare_tpu_mxfp4_vmem_fp8_scales,
)
from sglang_tpu.moe.pallas.fused_moe_decode.fused_moe_decode_op import (
    is_fused_moe_decode_enabled,
)
from sglang_tpu.quantization.moe import _register_fused_moe_op

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )


class TpuQuarkW4A4MXFP4(QuarkW4A4MXFP4):
    """Serialized Quark MXFP4 dense linear, dequantized to bf16 at load."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = MXFP4QuantizeUtil.dequantize(
            quantized_data=layer.weight.data,
            scale=layer.weight_scale.data,
            dtype=torch.bfloat16,
            block_sizes=[MXFP4_BLOCK_SIZE],
        )
        if is_fused_moe_decode_enabled():
            # moe_tp_decode reads the shared expert packed: it copies these
            # K-major and drops them.
            layer.mxfp4_weight = layer.weight.data
            layer.mxfp4_weight_scale = layer.weight_scale.data
        layer.weight = Parameter(weight, requires_grad=False)
        layer.weight_scale = None
        # The parent's apply_weights runs a plain bf16 linear on this flag.
        layer.dequantized_bf16 = True


class TpuQuarkW4A4MXFp4MoE(QuarkW4A4MXFp4MoE):
    """Serialized Quark MXFP4 MoE routed through the TPU packed-FP4 path."""

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ) -> None:
        if get_moe_runner_backend().is_pallas_tpu_fused_rs():
            # Core leaves the EP sum to that backend, which this scheme lacks.
            raise NotImplementedError(
                "Quark MXFP4 MoE has no pallas_tpu_fused_rs backend on TPU."
            )
        # No MoeRunner backend: apply_weights dispatches directly to the
        # Pallas fused grouped-GEMM bridge.
        _register_fused_moe_op()
        self.moe_runner_config = moe_runner_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        prepare_tpu_mxfp4_moe_weights(layer, with_bias=False)
        prepare_tpu_mxfp4_vmem_fp8_scales(layer)

    def apply_weights(
        self, layer: torch.nn.Module, dispatch_output: StandardDispatchOutput
    ) -> CombineInput:
        cfg = self.moe_runner_config
        return apply_tpu_nvfp4_moe(
            layer=layer,
            dispatch_output=dispatch_output,
            activation=cfg.activation,
            apply_router_weight_on_input=cfg.apply_router_weight_on_input,
            no_combine=cfg.no_combine,
            use_fused_rs=False,
            swiglu_limit=cfg.swiglu_limit,
        )


class TpuQuarkConfig(QuarkConfig):
    """``QuarkConfig`` that answers the CUDA capability gate for TPU."""

    def _check_scheme_supported(self, min_capability: int, error: bool = True) -> bool:
        # get_device_capability() is (None, None) on TPU. Only the W8A8 FP8
        # dense scheme reads the answer, and TPU has no replacement for it.
        return False


def register_quark_mxfp4_methods() -> None:
    register_oot_replacement(QuarkW4A4MXFP4, TpuQuarkW4A4MXFP4)
    register_oot_replacement(QuarkW4A4MXFp4MoE, TpuQuarkW4A4MXFp4MoE)
