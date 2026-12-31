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
        return super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            skip_block_quant_check=skip_block_quant_check or not self.use_mxfp8,
            **extra_weight_attrs,
        )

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
            unpadded_n = getattr(layer, "_tpu_fp8_unpadded_n", None)
            if unpadded_n is None:
                osp = getattr(layer, "output_size_per_partition", None)
                if osp is not None and osp < layer.weight.shape[1]:
                    unpadded_n = osp
            kwargs = {"unpadded_n": unpadded_n} if unpadded_n is not None else {}
            return apply_tpu_fp8_linear(
                x=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                bias=bias,
                **kwargs,
            )
        return super().apply(layer, x, bias)


class TpuCompressedTensorsW8A8Fp8(CompressedTensorsW8A8Fp8):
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
