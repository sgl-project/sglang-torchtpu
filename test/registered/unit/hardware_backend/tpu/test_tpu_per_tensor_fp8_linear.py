"""Serialized per-tensor FP8 dense linear preparation and execution on TPU."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers.parameter import PerTensorScaleParameter
from sglang.srt.layers.quantization import fp8, fp8_utils
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.fp8_linear import (
    apply_tpu_fp8_linear,
    prepare_tpu_per_tensor_fp8_linear_weights,
)

_FP8 = torch.float8_e4m3fn
_UNLOADED = torch.finfo(torch.float32).min


def _serialized_per_tensor_fp8_method(
    activation_scheme: str = "static",
) -> Fp8LinearMethod:
    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme=activation_scheme,
        weight_block_size=None,
    )
    with patch.object(fp8_utils, "_is_tpu", True):
        return Fp8LinearMethod(config)


def _quantize_shards(
    logical_widths: list[int],
    in_size: int,
    shard_scales: list[float],
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build FP8 [N, K] weights with distinct per-shard scales and exact FP32 reference."""
    gen = torch.Generator().manual_seed(seed)
    fp8_max = torch.finfo(_FP8).max
    q_shards = []
    ref_shards = []
    for width, scale in zip(logical_widths, shard_scales):
        raw = (torch.randn(width, in_size, generator=gen) * (scale * 120.0)).clamp(
            -scale * fp8_max, scale * fp8_max
        )
        q = (raw / scale).clamp(-fp8_max, fp8_max).to(_FP8)
        q_shards.append(q)
        ref_shards.append(q.float() * scale)
    return (
        torch.cat(q_shards, dim=0),
        torch.tensor(shard_scales, dtype=torch.float32),
        torch.cat(ref_shards, dim=0),
    )


def _make_layer(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    logical_widths: list[int] | None = None,
    input_scale: torch.Tensor | None = None,
    orig_dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    layer = nn.Module()
    layer.orig_dtype = orig_dtype
    if logical_widths is not None:
        layer.logical_widths = logical_widths
    layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
    layer.weight_scale = nn.Parameter(weight_scale.clone(), requires_grad=False)
    if input_scale is not None:
        layer.input_scale = nn.Parameter(input_scale.clone(), requires_grad=False)
    else:
        layer.input_scale = None
    return layer


def _cpu_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return (a.float() @ b.float()).to(out_dtype) * scale_a.float() * scale_b.float()


class TestTpuPerTensorFp8Linear(CustomTestCase):
    def test_single_shard_prep_keeps_exact_fp8_bytes_and_scalar_scale(self):
        weight_q, scale, weight_ref = _quantize_shards([32], 64, [0.03], seed=1)
        layer = _make_layer(
            weight_q,
            scale,
            logical_widths=[32],
            input_scale=torch.tensor([0.02], dtype=torch.float32),
        )
        stale_input_scale = layer.input_scale

        with patch.object(fp8, "_is_tpu", True):
            _serialized_per_tensor_fp8_method().process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, _FP8)
        self.assertEqual(tuple(layer.weight.shape), (64, 32))
        self.assertTrue(layer.weight.is_contiguous())
        self.assertIsNone(layer.weight.data._base)
        self.assertTrue(
            torch.equal(
                layer.weight.view(torch.uint8),
                weight_q.t().contiguous().view(torch.uint8),
            )
        )
        self.assertEqual(tuple(layer.weight_scale.shape), (1,))
        self.assertEqual(layer.weight_scale.dtype, torch.float32)
        self.assertIsNone(layer.weight_scale.data._base)
        self.assertIsNone(layer.input_scale)
        self.assertEqual(stale_input_scale.data.numel(), 0)
        torch.testing.assert_close(
            layer.weight.t().float() * layer.weight_scale, weight_ref, rtol=0, atol=0
        )

    def test_fused_multi_shard_prep_expands_scales_without_requantizing(self):
        # Distinct scales spanning 200x (e.g. qkv_proj / in_proj_qkvz): expanding
        # per-shard scales to [N, 1] avoids max-scale requantization precision loss.
        logical_widths = [64, 32, 32]
        shard_scales = [0.002, 0.05, 0.4]
        weight_q, scales, weight_ref = _quantize_shards(
            logical_widths, 128, shard_scales, seed=2
        )
        layer = _make_layer(
            weight_q,
            scales,
            logical_widths=logical_widths,
            input_scale=torch.tensor([0.01, 0.02, 0.03], dtype=torch.float32),
        )

        with patch.object(fp8, "_is_tpu", True):
            method = _serialized_per_tensor_fp8_method()
            method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, _FP8)
        self.assertEqual(tuple(layer.weight.shape), (128, 128))
        self.assertTrue(layer.weight.is_contiguous())
        self.assertIsNone(layer.weight.data._base)
        self.assertTrue(
            torch.equal(
                layer.weight.view(torch.uint8),
                weight_q.t().contiguous().view(torch.uint8),
            )
        )
        self.assertEqual(tuple(layer.weight_scale.shape), (128, 1))
        self.assertTrue(layer.weight_scale.is_contiguous())
        self.assertIsNone(layer.weight_scale.data._base)
        self.assertIsNone(layer.input_scale)
        torch.testing.assert_close(
            layer.weight.t().float() * layer.weight_scale, weight_ref, rtol=0, atol=0
        )

        # Verify apply_tpu_fp8_linear parity per shard vs FP32 reference (proving
        # small-scale shards keep full FP8 precision without max-scale loss).
        gen = torch.Generator().manual_seed(3)
        x = torch.randn(5, 128, generator=gen, dtype=torch.bfloat16)
        bias_val = torch.randn(128, generator=gen, dtype=torch.bfloat16) * 0.1
        for bias in (None, bias_val):
            with (
                self.subTest(has_bias=bias is not None),
                patch.object(fp8, "_is_tpu", True),
                patch("torch._scaled_mm", side_effect=_cpu_scaled_mm),
            ):
                out = method.apply(layer, x, bias=bias)
                ref = x.float() @ weight_ref.t()
                if bias is not None:
                    ref = ref + bias.float()
                self.assertEqual(out.shape, (5, 128))
                self.assertEqual(out.dtype, torch.bfloat16)
                offset = 0
                for width in logical_widths:
                    o_shard = out[:, offset : offset + width].float()
                    r_shard = ref[:, offset : offset + width]
                    rel_err = (o_shard - r_shard).abs().max() / r_shard.abs().max()
                    self.assertLess(rel_err.item(), 0.08)
                    offset += width

    def test_gdn_replicated_qk_shards_stay_byte_identical_across_tp_ranks(self):
        # Simulates PR #2288 GDN in_proj_qkvz at TP > 16 (qk_rep = 2): two ranks
        # share Q/K rows with scale s_qkv while holding different V/Z shards.
        gen = torch.Generator().manual_seed(4)
        fp8_max = torch.finfo(_FP8).max
        s_qkv, s_z = 0.02, 0.25
        qk = (torch.randn(32, 64, generator=gen) * 100.0).clamp(-fp8_max, fp8_max).to(
            _FP8
        )
        vz_r0 = (torch.randn(64, 64, generator=gen) * 100.0).clamp(
            -fp8_max, fp8_max
        ).to(_FP8)
        vz_r1 = (torch.randn(64, 64, generator=gen) * 100.0).clamp(
            -fp8_max, fp8_max
        ).to(_FP8)

        scales = torch.tensor([s_qkv, s_qkv, s_qkv, s_z], dtype=torch.float32)
        layer0 = _make_layer(
            torch.cat([qk, vz_r0], dim=0), scales, logical_widths=[16, 16, 32, 32]
        )
        layer1 = _make_layer(
            torch.cat([qk, vz_r1], dim=0), scales, logical_widths=[16, 16, 32, 32]
        )

        prepare_tpu_per_tensor_fp8_linear_weights(layer0)
        prepare_tpu_per_tensor_fp8_linear_weights(layer1)

        self.assertTrue(
            torch.equal(
                layer0.weight.view(torch.uint8)[:, :32],
                layer1.weight.view(torch.uint8)[:, :32],
            )
        )
        self.assertTrue(torch.equal(layer0.weight_scale[:32], layer1.weight_scale[:32]))

    def test_fused_in_checkpoint_single_loaded_scale_broadcasts_cleanly(self):
        weight_q, _, weight_ref = _quantize_shards([16, 16, 16], 32, [0.04, 0.04, 0.04])
        # Legacy fused-in-checkpoint load fills slot 0 and leaves slots 1..2 at sentinel.
        fused_scale = torch.tensor([0.04, _UNLOADED, _UNLOADED], dtype=torch.float32)
        layer = _make_layer(weight_q, fused_scale, logical_widths=[16, 16, 16])

        prepare_tpu_per_tensor_fp8_linear_weights(layer)

        self.assertEqual(tuple(layer.weight_scale.shape), (1,))
        torch.testing.assert_close(
            layer.weight.t().float() * layer.weight_scale, weight_ref, rtol=0, atol=0
        )

    def test_unaligned_in_proj_ba_dequantizes_to_dense_bf16_and_matches_fp32(self):
        # Qwen3.8 GDN in_proj_ba at TP=32 (or 4L proxy at TP=8): N=8 (4 + 4), K=512.
        logical_widths = [4, 4]
        shard_scales = [0.015, 0.12]
        weight_q, scales, weight_ref = _quantize_shards(
            logical_widths, 512, shard_scales, seed=5
        )
        layer = _make_layer(
            weight_q,
            scales,
            logical_widths=logical_widths,
            input_scale=torch.tensor([0.05, 0.06], dtype=torch.float32),
            orig_dtype=torch.bfloat16,
        )
        stale_w_scale = layer.weight_scale
        stale_in_scale = layer.input_scale

        with patch.object(fp8, "_is_tpu", True):
            method = _serialized_per_tensor_fp8_method()
            method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.weight.shape), (512, 8))
        self.assertTrue(layer.weight.is_contiguous())
        self.assertIsNone(layer.weight.data._base)
        self.assertIsNone(layer.weight_scale)
        self.assertIsNone(layer.input_scale)
        self.assertEqual(stale_w_scale.data.numel(), 0)
        self.assertEqual(stale_in_scale.data.numel(), 0)

        gen = torch.Generator().manual_seed(6)
        bias = torch.randn(8, generator=gen, dtype=torch.bfloat16) * 0.1
        for shape in ((5, 512), (2, 3, 512)):
            with self.subTest(shape=shape):
                x = torch.randn(*shape, generator=gen, dtype=torch.bfloat16)
                with patch.object(fp8, "_is_tpu", True):
                    out = method.apply(layer, x, bias=bias)
                ref = x.float() @ weight_ref.t() + bias.float()
                self.assertEqual(out.shape, (*shape[:-1], 8))
                self.assertEqual(out.dtype, torch.bfloat16)
                offset = 0
                for width in logical_widths:
                    o_shard = out[..., offset : offset + width].float()
                    r_shard = ref[..., offset : offset + width]
                    rel_err = (o_shard - r_shard).abs().max() / r_shard.abs().max()
                    self.assertLess(rel_err.item(), 0.02)
                    offset += width

    def test_unaligned_k_also_dequantizes_to_dense_bf16(self):
        weight_q, scales, weight_ref = _quantize_shards([32], 24, [0.05], seed=7)
        layer = _make_layer(weight_q, scales, logical_widths=[32])

        prepare_tpu_per_tensor_fp8_linear_weights(layer)

        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.weight.shape), (24, 32))
        self.assertIsNone(layer.weight_scale)
        x = torch.randn(
            4, 24, generator=torch.Generator().manual_seed(10), dtype=torch.bfloat16
        )
        out = apply_tpu_fp8_linear(x, layer.weight, layer.weight_scale)
        ref = x.float() @ weight_ref.t()
        rel_err = (out.float() - ref).abs().max() / ref.abs().max()
        self.assertLess(rel_err.item(), 0.02)

    def test_scalar_scale_loading_through_per_tensor_scale_parameter(self):
        # Verifies 0-D scalar checkpoint scales (ModelOpt export format) load cleanly
        # into Fp8LinearMethod's PerTensorScaleParameter slots for fused shards.
        method = _serialized_per_tensor_fp8_method(activation_scheme="static")
        layer = nn.Module()
        method.create_weights(
            layer=layer,
            input_size_per_partition=64,
            output_partition_sizes=[4, 4],
            input_size=64,
            output_size=8,
            params_dtype=torch.bfloat16,
        )
        self.assertIsInstance(layer.weight_scale, PerTensorScaleParameter)
        self.assertIsInstance(layer.input_scale, PerTensorScaleParameter)

        layer.weight_scale.load_merged_column_weight(
            loaded_weight=torch.tensor(0.02, dtype=torch.float32), shard_id=0
        )
        layer.weight_scale.load_merged_column_weight(
            loaded_weight=torch.tensor([0.08], dtype=torch.float32), shard_id=1
        )
        layer.input_scale.load_merged_column_weight(
            loaded_weight=torch.tensor(0.03, dtype=torch.float32), shard_id=0
        )
        layer.input_scale.load_merged_column_weight(
            loaded_weight=torch.tensor(0.04, dtype=torch.float32), shard_id=1
        )
        weight_q, _, weight_ref = _quantize_shards([4, 4], 64, [0.02, 0.08], seed=8)
        layer.weight.data.copy_(weight_q)

        with patch.object(fp8, "_is_tpu", True):
            method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.weight.shape), (64, 8))
        self.assertIsNone(layer.weight_scale)
        self.assertIsNone(layer.input_scale)
        self.assertTrue(
            torch.equal(layer.weight.t(), weight_ref.to(torch.bfloat16))
        )

    def test_validation_guards(self):
        weight_q, _, _ = _quantize_shards([16, 16], 32, [0.02, 0.03], seed=9)

        with self.assertRaisesRegex(ValueError, "was not loaded"):
            prepare_tpu_per_tensor_fp8_linear_weights(
                _make_layer(
                    weight_q,
                    torch.tensor([_UNLOADED, _UNLOADED], dtype=torch.float32),
                    logical_widths=[16, 16],
                )
            )
        with self.assertRaisesRegex(ValueError, "unloaded shard"):
            prepare_tpu_per_tensor_fp8_linear_weights(
                _make_layer(
                    weight_q,
                    torch.tensor([0.02, _UNLOADED, 0.03], dtype=torch.float32),
                    logical_widths=[8, 8, 16],
                )
            )
        with self.assertRaisesRegex(ValueError, "requires weight_scale"):
            apply_tpu_fp8_linear(
                torch.randn(2, 32, dtype=torch.bfloat16),
                weight_q.t().contiguous(),
                None,
            )
        with self.assertRaisesRegex(ValueError, "multiples of 16"):
            apply_tpu_fp8_linear(
                torch.randn(2, 64, dtype=torch.bfloat16),
                torch.empty(64, 8, dtype=_FP8),
                torch.ones(8, dtype=torch.float32),
            )


if __name__ == "__main__":
    unittest.main()
