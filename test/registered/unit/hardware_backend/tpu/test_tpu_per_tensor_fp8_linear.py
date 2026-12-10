# SPDX-License-Identifier: Apache-2.0
"""Serialized per-tensor FP8 dense linear preparation and execution on TPU."""

import unittest
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers.parameter import PerTensorScaleParameter
from sglang.srt.layers.quantization import fp8, fp8_utils
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.fp8_linear import (
    apply_tpu_fp8_linear,
    prepare_tpu_per_tensor_fp8_linear_weights,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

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
    gen = torch.Generator().manual_seed(seed)
    fp8_max = torch.finfo(_FP8).max
    q_shards, ref_shards = [], []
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
) -> nn.Module:
    layer = nn.Module()
    layer.orig_dtype = torch.bfloat16
    if logical_widths is not None:
        layer.logical_widths = logical_widths
    layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
    layer.weight_scale = nn.Parameter(weight_scale.clone(), requires_grad=False)
    layer.input_scale = (
        nn.Parameter(input_scale.clone(), requires_grad=False)
        if input_scale is not None
        else None
    )
    return layer


def _cpu_scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.float32):
    return (a.float() @ b.float()).to(out_dtype) * scale_a.float() * scale_b.float()


class TestTpuPerTensorFp8Linear(CustomTestCase):
    def _assert_shard_parity(
        self, out: torch.Tensor, ref: torch.Tensor, widths: list[int], tol: float
    ) -> None:
        offset = 0
        for width in widths:
            o_s = out[..., offset : offset + width].float()
            r_s = ref[..., offset : offset + width]
            self.assertLess(((o_s - r_s).abs().max() / r_s.abs().max()).item(), tol)
            offset += width

    def test_aligned_prep_preserves_fp8_bytes_and_expands_or_collapses_scales(self):
        cases = (
            ("single_shard", [32], 64, [0.03], (1,), False),
            ("fused_distinct", [64, 32, 32], 128, [0.002, 0.05, 0.4], (128, 1), True),
            ("fused_equal", [16, 16, 16], 32, [0.04, 0.04, 0.04], (1,), False),
        )
        for idx, (name, widths, in_size, scales, exp_shape, check_apply) in enumerate(
            cases
        ):
            with self.subTest(case=name):
                weight_q, scale_t, weight_ref = _quantize_shards(
                    widths, in_size, scales, seed=idx + 1
                )
                layer = _make_layer(
                    weight_q,
                    scale_t,
                    logical_widths=widths,
                    input_scale=torch.full((len(widths),), 0.02),
                )
                stale_in = layer.input_scale
                method = _serialized_per_tensor_fp8_method()
                with patch.object(fp8, "_is_tpu", True):
                    method.process_weights_after_loading(layer)

                self.assertEqual(layer.weight.dtype, _FP8)
                self.assertEqual(tuple(layer.weight.shape), (in_size, sum(widths)))
                self.assertTrue(layer.weight.is_contiguous())
                self.assertIsNone(layer.weight.data._base)
                self.assertTrue(
                    torch.equal(
                        layer.weight.view(torch.uint8),
                        weight_q.t().contiguous().view(torch.uint8),
                    )
                )
                self.assertEqual(tuple(layer.weight_scale.shape), exp_shape)
                self.assertIsNone(layer.weight_scale.data._base)
                self.assertIsNone(layer.input_scale)
                self.assertEqual(stale_in.data.numel(), 0)
                torch.testing.assert_close(
                    layer.weight.t().float() * layer.weight_scale,
                    weight_ref,
                    rtol=0,
                    atol=0,
                )

                if check_apply:
                    gen = torch.Generator().manual_seed(3)
                    x = torch.randn(5, in_size, generator=gen, dtype=torch.bfloat16)
                    bias_val = (
                        torch.randn(sum(widths), generator=gen, dtype=torch.bfloat16)
                        * 0.1
                    )
                    for bias in (None, bias_val):
                        with (
                            patch.object(fp8, "_is_tpu", True),
                            patch("torch._scaled_mm", side_effect=_cpu_scaled_mm),
                        ):
                            out = method.apply(layer, x, bias=bias)
                        ref = x.float() @ weight_ref.t() + (
                            bias.float() if bias is not None else 0.0
                        )
                        self.assertEqual(out.dtype, torch.bfloat16)
                        self._assert_shard_parity(out, ref, widths, tol=0.08)

        # Per-channel scale (numel == out_size) passes through as [N, 1].
        weight_q, _, _ = _quantize_shards([32], 32, [0.05], seed=11)
        ch_scales = torch.linspace(0.01, 0.32, 32, dtype=torch.float32)
        layer = _make_layer(weight_q, ch_scales, logical_widths=[32])
        prepare_tpu_per_tensor_fp8_linear_weights(layer)
        self.assertEqual(tuple(layer.weight_scale.shape), (32, 1))
        self.assertTrue(torch.equal(layer.weight_scale.reshape(-1), ch_scales))

    def test_replicated_shards_stay_byte_identical_across_tp_ranks(self):
        qk, _, _ = _quantize_shards([16, 16], 64, [0.02, 0.02], seed=4)
        vz0, _, _ = _quantize_shards([32, 32], 64, [0.02, 0.25], seed=5)
        vz1, _, _ = _quantize_shards([32, 32], 64, [0.02, 0.25], seed=6)
        scales = torch.tensor([0.02, 0.02, 0.02, 0.25], dtype=torch.float32)
        l0 = _make_layer(torch.cat([qk, vz0]), scales, logical_widths=[16, 16, 32, 32])
        l1 = _make_layer(torch.cat([qk, vz1]), scales, logical_widths=[16, 16, 32, 32])
        prepare_tpu_per_tensor_fp8_linear_weights(l0)
        prepare_tpu_per_tensor_fp8_linear_weights(l1)
        self.assertTrue(
            torch.equal(
                l0.weight.view(torch.uint8)[:, :32], l1.weight.view(torch.uint8)[:, :32]
            )
        )
        self.assertTrue(torch.equal(l0.weight_scale[:32], l1.weight_scale[:32]))

    def test_unaligned_projections_dequantize_to_dense_bf16(self):
        cases = (
            ("unaligned_n", [4, 4], 512, [0.015, 0.12], ((5, 512), (2, 3, 512)), True),
            ("unaligned_k", [32], 24, [0.05], ((4, 24),), False),
        )
        for idx, (name, widths, in_size, scales, x_shapes, use_bias) in enumerate(
            cases
        ):
            with self.subTest(case=name):
                weight_q, scale_t, weight_ref = _quantize_shards(
                    widths, in_size, scales, seed=idx + 7
                )
                layer = _make_layer(
                    weight_q,
                    scale_t,
                    logical_widths=widths,
                    input_scale=torch.full((len(widths),), 0.05),
                )
                stale_w, stale_in = layer.weight_scale, layer.input_scale
                method = _serialized_per_tensor_fp8_method()
                with patch.object(fp8, "_is_tpu", True):
                    method.process_weights_after_loading(layer)

                out_size = sum(widths)
                self.assertEqual(layer.weight.dtype, torch.bfloat16)
                self.assertEqual(tuple(layer.weight.shape), (in_size, out_size))
                self.assertIsNone(layer.weight.data._base)
                self.assertIsNone(layer.weight_scale)
                self.assertIsNone(layer.input_scale)
                self.assertEqual((stale_w.data.numel(), stale_in.data.numel()), (0, 0))

                gen = torch.Generator().manual_seed(idx + 20)
                bias = (
                    torch.randn(out_size, generator=gen, dtype=torch.bfloat16) * 0.1
                    if use_bias
                    else None
                )
                for shape in x_shapes:
                    x = torch.randn(*shape, generator=gen, dtype=torch.bfloat16)
                    with patch.object(fp8, "_is_tpu", True):
                        out = method.apply(layer, x, bias=bias)
                    ref = x.float() @ weight_ref.t() + (
                        bias.float() if bias is not None else 0.0
                    )
                    self.assertEqual(out.shape, (*shape[:-1], out_size))
                    self.assertEqual(out.dtype, torch.bfloat16)
                    self._assert_shard_parity(out, ref, widths, tol=0.02)

    def test_scalar_scale_loading_through_per_tensor_scale_parameter(self):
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
        for shard_id, ws, xs in (
            (0, torch.tensor(0.02), torch.tensor(0.03)),
            (1, torch.tensor([0.08]), torch.tensor(0.04)),
        ):
            layer.weight_scale.load_merged_column_weight(
                loaded_weight=ws, shard_id=shard_id
            )
            layer.input_scale.load_merged_column_weight(
                loaded_weight=xs, shard_id=shard_id
            )
        weight_q, _, weight_ref = _quantize_shards([4, 4], 64, [0.02, 0.08], seed=8)
        layer.weight.data.copy_(weight_q)

        with patch.object(fp8, "_is_tpu", True):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertIsNone(layer.weight_scale)
        self.assertIsNone(layer.input_scale)
        self.assertTrue(torch.equal(layer.weight.t(), weight_ref.to(torch.bfloat16)))

    def test_validation_guards(self):
        weight_q, _, _ = _quantize_shards([16, 16], 32, [0.02, 0.03], seed=9)
        bad_scale_cases = (
            ("all_unloaded", [_UNLOADED, _UNLOADED], [16, 16], "was not loaded"),
            ("two_shard_partial", [0.02, _UNLOADED], [16, 16], "unloaded entries"),
            ("three_shard_partial", [0.02, _UNLOADED, 0.03], [8, 8, 16], "unloaded"),
            ("nan_scale", [0.02, float("nan")], [16, 16], "finite and non-negative"),
            ("inf_scale", [0.02, float("inf")], [16, 16], "finite and non-negative"),
            ("neg_scale", [0.02, -0.01], [16, 16], "finite and non-negative"),
            ("bad_widths_sum", [0.02, 0.03], [16, 8], "logical widths"),
            ("bad_scale_shape", [0.02, 0.03, 0.04], [16, 16], "Unsupported"),
        )
        for name, scale_vals, widths, pattern in bad_scale_cases:
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, pattern):
                prepare_tpu_per_tensor_fp8_linear_weights(
                    _make_layer(
                        weight_q,
                        torch.tensor(scale_vals, dtype=torch.float32),
                        logical_widths=widths,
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
