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


class TestTpuBlockScaleLoaders(unittest.TestCase):
    """Real parallel linear layers load TPU sub-block & tail-padded scales via OOT method."""

    def setUp(self):
        _isolate_oot_registry(self)

    @staticmethod
    def _logical_parallel(tp_rank: int, tp_size: int):
        return SimpleNamespace(
            tp_group=None,
            tp_rank=tp_rank,
            tp_size=tp_size,
            attn_tp_group=None,
            attn_tp_rank=tp_rank,
            attn_tp_size=tp_size,
        )

    def test_merged_column_parallel_subblock_and_tail_pad_scale_loading(self):
        from sglang.srt.layers import linear as linear_module
        from sglang.srt.layers.linear import MergedColumnParallelLinear

        register_dense_fp8_methods()
        cfg = _config()  # block_size = [128, 128]
        # output_sizes=[384, 384] at tp_size=2 -> local 192 per shard (sub-block!)
        gate_scale = torch.arange(1, 7, dtype=torch.float32).reshape(3, 2)
        up_scale = torch.arange(11, 17, dtype=torch.float32).reshape(3, 2)
        fused_scale = torch.cat([gate_scale, up_scale], dim=0)

        for tp_rank, expected in (
            (0, torch.cat([gate_scale[0:2], up_scale[0:2]], dim=0)),
            (1, torch.cat([gate_scale[1:3], up_scale[1:3]], dim=0)),
        ):
            with patch.object(
                linear_module,
                "get_parallel",
                return_value=self._logical_parallel(tp_rank, 2),
            ):
                layer = MergedColumnParallelLinear(
                    input_size=256,
                    output_sizes=[384, 384],
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=cfg,
                )
            self.assertIsInstance(layer.quant_method, TpuDenseFp8LinearMethod)
            self.assertEqual(tuple(layer.weight_scale_inv.shape), (4, 2))
            # Per-shard loading
            layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, gate_scale, 0)
            layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, up_scale, 1)
            torch.testing.assert_close(layer.weight_scale_inv.data, expected)
            # Fused-in-checkpoint loading
            layer.weight_scale_inv.data.zero_()
            layer.weight_scale_inv.weight_loader(
                layer.weight_scale_inv, fused_scale, None
            )
            torch.testing.assert_close(layer.weight_scale_inv.data, expected)

        # Tail-padded checkpoint (checkpoint has only 2 rows instead of 3 on rank 1).
        short_gate = gate_scale[:2]
        with patch.object(
            linear_module,
            "get_parallel",
            return_value=self._logical_parallel(1, 2),
        ):
            layer = MergedColumnParallelLinear(
                input_size=256,
                output_sizes=[384, 384],
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=cfg,
            )
        layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, short_gate, 0)
        torch.testing.assert_close(
            layer.weight_scale_inv.data[:2],
            torch.cat([gate_scale[1:2], torch.zeros(1, 2)], dim=0),
        )

    def test_qkv_parallel_subblock_and_replicated_kv_scale_loading(self):
        from sglang.srt.layers import linear as linear_module
        from sglang.srt.layers.linear import QKVParallelLinear

        register_dense_fp8_methods()
        cfg = _config()  # block_size = [128, 128]
        # total_num_heads=6 (head_size=64 -> Q=384, local 192 at tp=2),
        # total_num_kv_heads=1 (replicated across tp=2 -> local K=V=64, 1 block each).
        q_scale = torch.arange(1, 7, dtype=torch.float32).reshape(3, 2)
        k_scale = torch.tensor([[21.0, 22.0]])
        v_scale = torch.tensor([[31.0, 32.0]])
        fused_scale = torch.cat([q_scale, k_scale, v_scale], dim=0)

        for tp_rank, q_slice in ((0, q_scale[0:2]), (1, q_scale[1:3])):
            expected = torch.cat([q_slice, k_scale, v_scale], dim=0)
            with patch.object(
                linear_module,
                "get_parallel",
                return_value=self._logical_parallel(tp_rank, 2),
            ):
                layer = QKVParallelLinear(
                    hidden_size=256,
                    head_size=64,
                    total_num_heads=6,
                    total_num_kv_heads=1,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=cfg,
                )
            self.assertEqual(tuple(layer.weight_scale_inv.shape), (4, 2))
            layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, q_scale, "q")
            layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, k_scale, "k")
            layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, v_scale, "v")
            torch.testing.assert_close(layer.weight_scale_inv.data, expected)

            layer.weight_scale_inv.data.zero_()
            layer.weight_scale_inv.weight_loader(
                layer.weight_scale_inv, fused_scale, None
            )
            torch.testing.assert_close(layer.weight_scale_inv.data, expected)

    def test_row_parallel_subblock_and_tail_pad_scale_loading_and_non_tpu_untouched(
        self,
    ):
        from sglang.srt.layers import linear as linear_module
        from sglang.srt.layers.linear import RowParallelLinear

        register_dense_fp8_methods()
        cfg = _config()  # block_size = [128, 128]
        # input_size=384 at tp=2 -> local 192 (sub-block along K!)
        full_scale = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)

        for tp_rank, expected in ((0, full_scale[:, 0:2]), (1, full_scale[:, 1:3])):
            with patch.object(
                linear_module,
                "get_parallel",
                return_value=self._logical_parallel(tp_rank, 2),
            ):
                layer = RowParallelLinear(
                    input_size=384,
                    output_size=256,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=cfg,
                )
            self.assertEqual(tuple(layer.weight_scale_inv.shape), (2, 2))
            layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, full_scale)
            torch.testing.assert_close(layer.weight_scale_inv.data, expected)

        # Tail-padded checkpoint on rank 1 (only 2 K-blocks instead of 3).
        with patch.object(
            linear_module,
            "get_parallel",
            return_value=self._logical_parallel(1, 2),
        ):
            layer = RowParallelLinear(
                input_size=384,
                output_size=256,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=cfg,
            )
        layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, full_scale[:, :2])
        torch.testing.assert_close(
            layer.weight_scale_inv.data,
            torch.cat([full_scale[:, 1:2], torch.zeros(2, 1)], dim=1),
        )

        # Non-TPU (without OOT registration) keeps core weight_loader_v2.
        _isolate_oot_registry(self)
        with patch.object(
            linear_module,
            "get_parallel",
            return_value=self._logical_parallel(0, 2),
        ):
            non_tpu_layer = RowParallelLinear(
                input_size=512,
                output_size=256,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=cfg,
            )
        self.assertIs(type(non_tpu_layer.quant_method), Fp8LinearMethod)
        self.assertEqual(
            non_tpu_layer.weight_scale_inv.weight_loader,
            non_tpu_layer.weight_loader_v2,
        )

    def test_compressed_tensors_block_qkv_binds_tpu_scale_loader(self):
        from sglang.srt.layers import linear as linear_module
        from sglang.srt.layers.linear import QKVParallelLinear

        register_dense_fp8_methods()
        scheme = TpuCompressedTensorsW8A8Fp8(
            QuantizationArgs(
                strategy=QuantizationStrategy.BLOCK, block_structure=[128, 128]
            ),
            False,
        )
        # Construct an unquantized QKVParallelLinear shell and attach block
        # compressed-tensors weights on rank 1 with tail-padded Q scale.
        with patch.object(
            linear_module,
            "get_parallel",
            return_value=self._logical_parallel(1, 2),
        ):
            layer = QKVParallelLinear(
                hidden_size=256,
                head_size=128,
                total_num_heads=4,
                total_num_kv_heads=2,
                bias=False,
                params_dtype=torch.bfloat16,
            )
        scheme.create_weights(
            layer,
            input_size_per_partition=256,
            output_partition_sizes=layer.output_partition_sizes,
            input_size=256,
            output_size=layer.output_size,
            params_dtype=torch.bfloat16,
            weight_loader=layer.weight_loader_v2,
        )
        self.assertNotEqual(layer.weight_scale.weight_loader, layer.weight_loader_v2)
        # Rank 1 owns Q blocks [2, 4); checkpoint with only 3 rows tail-pads row 3.
        short_q_scale = torch.arange(1, 7, dtype=torch.float32).reshape(3, 2)
        layer.weight_scale.weight_loader(layer.weight_scale, short_q_scale, "q")
        torch.testing.assert_close(
            layer.weight_scale.data[:2],
            torch.cat([short_q_scale[2:3], torch.zeros(1, 2)], dim=0),
        )


if __name__ == "__main__":
    unittest.main()
