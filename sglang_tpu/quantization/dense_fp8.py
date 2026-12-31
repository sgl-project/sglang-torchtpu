# SPDX-License-Identifier: Apache-2.0
"""TPU dense FP8 method and compressed-tensor scheme replacements."""

import logging

import torch
from torch.nn import Parameter

from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import (
    CompressedTensorsW8A8Fp8,
)
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import block_quant_dequant
from sglang.srt.plugins.oot_classes import register_oot_replacement
from sglang.srt.runtime_context import get_exec
from sglang_tpu.fp8_linear import (
    apply_tpu_fp8_linear,
    compute_tpu_fp8_linear_scale_shape,
    make_tpu_block_scale_loader,
    prepare_tpu_fp8_linear_weights,
    prepare_tpu_online_fp8_linear_weights,
    prepare_tpu_per_tensor_fp8_linear_weights,
)

logger = logging.getLogger(__name__)


def _requantize_ct_block_fp8_to_channelwise(layer: torch.nn.Module) -> None:
    """Compressed-tensors block FP8 (``weight_scale``) to per-row FP8 stored [K, N]."""
    assert layer.weight_block_size is not None
    weight = layer.weight.data
    weight_dequant = block_quant_dequant(
        weight,
        layer.weight_scale.data,
        layer.weight_block_size,
        torch.float32,
    )
    dtype_max = torch.finfo(weight.dtype).max
    weight_scale = torch.clamp(
        weight_dequant.abs().amax(dim=1, keepdim=True) / dtype_max,
        min=1e-12,
    )
    weight = torch.clamp(
        weight_dequant / weight_scale,
        min=-dtype_max,
        max=dtype_max,
    ).to(weight.dtype)

    layer.weight = Parameter(weight.t().contiguous(), requires_grad=False)
    layer.weight_scale = Parameter(weight_scale, requires_grad=False)
    layer.weight_block_size = None


def _rebind_weight_loader(param: Parameter, loader) -> None:
    """Rebind a parameter's loader (BasevLLMParameter backs it with _weight_loader)."""
    if hasattr(param, "_weight_loader"):
        param._weight_loader = loader
    else:
        param.weight_loader = loader


class TpuDenseFp8LinearMethod(Fp8LinearMethod):
    """``Fp8LinearMethod`` with the TPU scale geometry, weight preparation and GEMM.

    MXFP8 keeps the shared path.
    """

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        skip_block_quant_check=False,
        **extra_weight_attrs,
    ):
        # Sub-block TP shards load on TPU: the scale covers every block a shard overlaps.
        result = super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            skip_block_quant_check=skip_block_quant_check or not self.use_mxfp8,
            **extra_weight_attrs,
        )
        scale = getattr(layer, "weight_scale_inv", None)
        if self.block_quant and not self.use_mxfp8 and scale is not None:
            # Bind TPU's overlapping sub-block scale loader on parallel linear
            # layers (BasevLLMParameter exposes weight_loader as a read-only
            # property backed by _weight_loader).
            _rebind_weight_loader(
                scale,
                make_tpu_block_scale_loader(
                    layer,
                    scale.weight_loader,
                    weight_block_size=self.quant_config.weight_block_size,
                ),
            )
        return result

    @staticmethod
    def _block_scale_shape(layer, *, use_mxfp8, **shape):
        if use_mxfp8:
            return Fp8LinearMethod._block_scale_shape(layer, use_mxfp8=True, **shape)
        return compute_tpu_fp8_linear_scale_shape(layer, **shape)

    def process_weights_after_loading(self, layer):
        if self.use_mxfp8:
            super().process_weights_after_loading(layer)
        elif self.block_quant:
            # Not super(): the shared block path ends with the DeepGEMM-MXFP8 input
            # step, which is CUDA-only and must not run on TPU.
            self.process_weights_after_loading_block_quant(layer)
            prepare_tpu_fp8_linear_weights(
                layer, weight_block_size=self.quant_config.weight_block_size
            )
        elif not self.is_checkpoint_fp8_serialized:
            prepare_tpu_online_fp8_linear_weights(layer)
        else:
            prepare_tpu_per_tensor_fp8_linear_weights(layer)

    def apply(self, layer, x, bias=None):
        if not self.use_mxfp8 and (
            not self.block_quant or layer.weight_block_size is None
        ):
            return apply_tpu_fp8_linear(
                x=x, weight=layer.weight, weight_scale=layer.weight_scale, bias=bias
            )
        return super().apply(layer, x, bias)


class TpuCompressedTensorsW8A8Fp8(CompressedTensorsW8A8Fp8):
    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        weight_loader,
        **kwargs,
    ):
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            weight_loader,
            **kwargs,
        )
        scale = getattr(layer, "weight_scale", None)
        if layer.weight_block_size is not None and scale is not None:
            # Keep QKV/Merged/Row block-scale loader parity (e.g. tail padding)
            # with TpuDenseFp8LinearMethod for blockwise compressed-tensors.
            _rebind_weight_loader(
                scale,
                make_tpu_block_scale_loader(
                    layer,
                    scale.weight_loader,
                    weight_block_size=layer.weight_block_size,
                ),
            )

    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        if (
            layer.weight_block_size is not None
            and get_exec().kernel.tpu_fp8_runtime == "channelwise"
        ):
            logger.warning_once(
                "TPU dense FP8 linear is converting block-FP8 checkpoint "
                "weights to channelwise runtime scales by default for "
                "performance. Use --tpu-fp8-runtime=channelwise to make "
                "this explicit, or --tpu-fp8-runtime=blockwise to preserve "
                "blockwise runtime scales."
            )
            _requantize_ct_block_fp8_to_channelwise(layer)

    def apply_weights(self, layer, x, bias=None):
        if isinstance(x, tuple) or layer.weight_block_size is not None:
            return super().apply_weights(layer, x, bias)
        return apply_tpu_fp8_linear(
            x=x, weight=layer.weight, weight_scale=layer.weight_scale, bias=bias
        )

    def apply_weights_into(self, layer, x, output, bias=None):
        if isinstance(x, tuple) or layer.weight_block_size is not None:
            return super().apply_weights_into(layer, x, output, bias)
        return output.copy_(self.apply_weights(layer, x, bias))


def register_dense_fp8_methods():
    register_oot_replacement(Fp8LinearMethod, TpuDenseFp8LinearMethod)
    register_oot_replacement(CompressedTensorsW8A8Fp8, TpuCompressedTensorsW8A8Fp8)
