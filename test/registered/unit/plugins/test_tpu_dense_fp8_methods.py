# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for plugin-owned dense FP8 methods and checkpoint layouts."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationStrategy

from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
    Fp8Config as DiffusionFp8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
    Fp8LinearMethod as DiffusionFp8LinearMethod,
)
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import (
    CompressedTensorsW8A8Fp8,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.plugins import oot_classes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import fp8_linear
from sglang_tpu.platform import TpuOOTPlatform
from sglang_tpu.quantization import dense_fp8
from sglang_tpu.quantization.dense_fp8 import (
    TpuCompressedTensorsW8A8Fp8,
    TpuDenseFp8LinearMethod,
    register_dense_fp8_methods,
)
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _config():
    return Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])


def _isolate_oot_registry(test):
    """Run ``test`` on an empty registry and put back what was registered before."""
    for registry in (oot_classes._OOT_REPLACEMENTS, oot_classes._OOT_BASES):
        patcher = patch.dict(registry, clear=True)
        patcher.start()
        test.addCleanup(patcher.stop)


def _fp8_method(*, block_quant, use_mxfp8=False, serialized=True):
    method = object.__new__(TpuDenseFp8LinearMethod)
    method.quant_config = _config()
    method.block_quant = block_quant
    method.use_mxfp8 = use_mxfp8
    method.is_checkpoint_fp8_serialized = serialized
    return method


class TestDenseFp8Methods(unittest.TestCase):
    def setUp(self):
        _isolate_oot_registry(self)

    def test_direct_construction_selects_only_registered_classes(self):
        config = _config()
        self.assertIs(type(Fp8LinearMethod(config)), Fp8LinearMethod)
        register_dense_fp8_methods()
        self.assertIs(type(Fp8LinearMethod(config)), TpuDenseFp8LinearMethod)
        scheme = CompressedTensorsW8A8Fp8(
            QuantizationArgs(strategy=QuantizationStrategy.CHANNEL), False
        )
        self.assertIs(type(scheme), TpuCompressedTensorsW8A8Fp8)

    def test_partition_scale_geometry_and_loader_metadata_are_preserved(self):
        method = TpuDenseFp8LinearMethod(_config())
        layer = torch.nn.Module()
        layer.tp_rank = 1
        loader = lambda *args: None
        method.create_weights(
            layer, 80, [80, 48], 160, 256, torch.bfloat16, weight_loader=loader
        )
        # Both output shards overlap two global scale blocks at this TP rank;
        # the input shard also overlaps two blocks starting at column 80.
        self.assertEqual(tuple(layer.weight_scale_inv.shape), (3, 2))
        self.assertEqual(layer.tpu_fp8_input_offset, 80)
        self.assertEqual(layer.tpu_fp8_output_tp_rank, 1)
        self.assertIs(layer.weight.weight_loader, loader)
        self.assertIs(layer.weight_scale_inv.weight_loader, loader)
        self.assertEqual(layer.logical_widths, [80, 48])

    def test_generic_scale_helper_keeps_ceil_division(self):
        layer = torch.nn.Module()
        Fp8LinearMethod.create_fp8_weight_(
            layer=layer,
            block_quant=True,
            quant_config=_config(),
            use_mxfp8=False,
            output_size_per_partition=128,
            input_size_per_partition=80,
            output_partition_sizes=[80, 48],
            input_size=160,
            output_size=256,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *args: None,
            is_checkpoint_fp8_serialized=True,
            skip_block_quant_check=True,
        )
        self.assertEqual(tuple(layer.weight_scale_inv.shape), (1, 1))
        self.assertFalse(hasattr(layer, "tpu_fp8_input_offset"))

    def test_block_conversion_preserves_channel_values(self):
        scheme = TpuCompressedTensorsW8A8Fp8(
            QuantizationArgs(
                strategy=QuantizationStrategy.BLOCK, block_structure=[2, 2]
            ),
            False,
        )
        layer = torch.nn.Module()
        layer.tp_group = None
        scheme.create_weights(layer, 4, [4], 4, 4, torch.bfloat16, lambda *args: None)
        layer.weight.data.fill_(1.0)
        layer.weight_scale.data.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        runtime = SimpleNamespace(kernel=SimpleNamespace(tpu_fp8_runtime="channelwise"))
        with patch.object(dense_fp8, "get_exec", return_value=runtime):
            scheme.process_weights_after_loading(layer)
        restored = layer.weight.float().t() * layer.weight_scale.float()
        expected = torch.tensor(
            [
                [1.0, 1.0, 2.0, 2.0],
                [1.0, 1.0, 2.0, 2.0],
                [3.0, 3.0, 4.0, 4.0],
                [3.0, 3.0, 4.0, 4.0],
            ]
        )
        torch.testing.assert_close(restored, expected, atol=0.15, rtol=0.05)
        self.assertIsNone(layer.weight_block_size)
        self.assertIsNone(layer.input_scale)

    def test_weight_preparation_takes_the_in_tree_tpu_arms(self):
        # (block_quant, use_mxfp8, serialized) -> the step that prepares the layer.
        cases = {
            (True, False, True): "tpu_block",
            (False, False, False): "tpu_online",
            (False, False, True): "tpu_per_tensor",
            (True, True, True): "shared",
        }
        for (block_quant, use_mxfp8, serialized), expected in cases.items():
            with self.subTest(block=block_quant, mxfp8=use_mxfp8, ckpt=serialized):
                method = _fp8_method(
                    block_quant=block_quant, use_mxfp8=use_mxfp8, serialized=serialized
                )
                layer = torch.nn.Module()
                layer.deepgemm_mxfp8_input = True
                with (
                    patch.object(
                        Fp8LinearMethod, "process_weights_after_loading"
                    ) as shared,
                    patch.object(
                        Fp8LinearMethod, "process_weights_after_loading_block_quant"
                    ) as block_quant_step,
                    patch.object(dense_fp8, "prepare_tpu_fp8_linear_weights") as block,
                    patch.object(
                        dense_fp8, "prepare_tpu_online_fp8_linear_weights"
                    ) as online,
                    patch.object(
                        dense_fp8, "prepare_tpu_per_tensor_fp8_linear_weights"
                    ) as per_tensor,
                ):
                    method.process_weights_after_loading(layer)
                called = {
                    "shared": shared.called,
                    "tpu_block": block.called,
                    "tpu_online": online.called,
                    "tpu_per_tensor": per_tensor.called,
                }
                self.assertEqual([k for k, v in called.items() if v], [expected])
                if expected == "tpu_block":
                    block_quant_step.assert_called_once_with(layer)
                    block.assert_called_once_with(layer, weight_block_size=[128, 128])
                    self.assertTrue(layer.deepgemm_mxfp8_input)

    def test_apply_takes_the_tpu_gemm_where_the_in_tree_arm_did(self):
        # (block_quant, use_mxfp8, layer.weight_block_size, TPU GEMM?)
        cases = [
            (False, False, None, True),
            (True, False, None, True),
            (True, False, [128, 128], False),
            (True, True, None, False),
        ]
        x, bias = torch.ones(2, 4), torch.zeros(3)
        for block_quant, use_mxfp8, block_size, tpu_gemm in cases:
            with self.subTest(block=block_quant, mxfp8=use_mxfp8, size=block_size):
                method = _fp8_method(block_quant=block_quant, use_mxfp8=use_mxfp8)
                layer = SimpleNamespace(
                    weight="w", weight_scale="s", weight_block_size=block_size
                )
                with (
                    patch.object(Fp8LinearMethod, "apply") as shared,
                    patch.object(dense_fp8, "apply_tpu_fp8_linear") as tpu,
                ):
                    method.apply(layer, x, bias)
                self.assertEqual((tpu.called, shared.called), (tpu_gemm, not tpu_gemm))
                if tpu_gemm:
                    tpu.assert_called_once_with(
                        x=x, weight="w", weight_scale="s", bias=bias
                    )

    def test_compressed_tensors_apply_takes_the_tpu_gemm_for_tensor_input(self):
        scheme = TpuCompressedTensorsW8A8Fp8(
            QuantizationArgs(strategy=QuantizationStrategy.CHANNEL), False
        )
        layer = SimpleNamespace(weight="w", weight_scale="s", weight_block_size=None)
        x, out = torch.ones(2, 4), torch.zeros(2, 3)
        with patch.object(
            dense_fp8, "apply_tpu_fp8_linear", return_value=torch.full((2, 3), 7.0)
        ) as tpu:
            scheme.apply_weights(layer, x)
            self.assertIs(scheme.apply_weights_into(layer, x, out), out)
        self.assertEqual(tpu.call_count, 2)
        self.assertTrue(torch.equal(out, torch.full((2, 3), 7.0)))

        quantized = (torch.ones(2, 4), torch.ones(1))
        block_layer = SimpleNamespace(weight_block_size=[128, 128])
        for args in ((layer, quantized), (block_layer, x)):
            with (
                patch.object(CompressedTensorsW8A8Fp8, "apply_weights") as shared,
                patch.object(
                    CompressedTensorsW8A8Fp8, "apply_weights_into"
                ) as shared_into,
                patch.object(dense_fp8, "apply_tpu_fp8_linear") as tpu,
            ):
                scheme.apply_weights(*args)
                scheme.apply_weights_into(*args, out)
            tpu.assert_not_called()
            shared.assert_called_once()
            shared_into.assert_called_once()


class TestBlockFp8LinearDispatch(unittest.TestCase):
    """Block-FP8 dense layers reach the TPU GEMM through the platform in both modes."""

    def test_dispatch_returns_the_tpu_linear_and_registers_its_op_once_known(self):
        for platform_cls in (TpuSRTPlatform, TpuOOTPlatform):
            for block_size, registrations in (([128, 128], 1), (None, 0)):
                with (
                    patch.object(fp8_utils, "current_platform", platform_cls()),
                    patch.object(
                        fp8_linear, "register_tpu_block_fp8_linear"
                    ) as register,
                    patch.object(fp8_utils, "get_fp8_gemm_runner_backend") as backend,
                ):
                    linear = fp8_utils.dispatch_w8a8_block_fp8_linear(
                        weight_block_size=block_size
                    )
                with self.subTest(platform=platform_cls.__name__, block=block_size):
                    self.assertIs(linear, fp8_linear.tpu_w8a8_block_fp8_linear)
                    self.assertEqual(register.call_count, registrations)
                    backend.assert_not_called()

    def test_block_fp8_constructors_register_op_before_forward(self):
        cases = [
            (
                "fp8_block",
                lambda: TpuDenseFp8LinearMethod(_config()),
                1,
                True,
            ),
            (
                "fp8_per_tensor",
                lambda: TpuDenseFp8LinearMethod(
                    Fp8Config(is_checkpoint_fp8_serialized=True)
                ),
                0,
                True,
            ),
            (
                "compressed_tensors_block",
                lambda: TpuCompressedTensorsW8A8Fp8(
                    QuantizationArgs(
                        strategy=QuantizationStrategy.BLOCK,
                        block_structure=[128, 128],
                    ),
                    False,
                ),
                1,
                True,
            ),
            (
                "compressed_tensors_channel",
                lambda: TpuCompressedTensorsW8A8Fp8(
                    QuantizationArgs(strategy=QuantizationStrategy.CHANNEL),
                    False,
                ),
                0,
                False,
            ),
            (
                "diffusion_block",
                lambda: DiffusionFp8LinearMethod(
                    DiffusionFp8Config(
                        is_checkpoint_fp8_serialized=True,
                        weight_block_size=[128, 128],
                    )
                ),
                1,
                True,
            ),
            (
                "diffusion_per_tensor",
                lambda: DiffusionFp8LinearMethod(
                    DiffusionFp8Config(is_checkpoint_fp8_serialized=True)
                ),
                0,
                True,
            ),
        ]
        for platform_cls in (TpuSRTPlatform, TpuOOTPlatform):
            for name, build, expected_registrations, has_linear in cases:
                with (
                    patch.object(fp8_utils, "current_platform", platform_cls()),
                    patch.object(
                        fp8_linear, "register_tpu_block_fp8_linear"
                    ) as register,
                    patch.object(fp8_utils, "get_fp8_gemm_runner_backend") as backend,
                ):
                    obj = build()
                with self.subTest(platform=platform_cls.__name__, case=name):
                    self.assertEqual(register.call_count, expected_registrations)
                    backend.assert_not_called()
                    if has_linear:
                        self.assertIs(
                            obj.w8a8_block_fp8_linear,
                            fp8_linear.tpu_w8a8_block_fp8_linear,
                        )


if __name__ == "__main__":
    unittest.main()
