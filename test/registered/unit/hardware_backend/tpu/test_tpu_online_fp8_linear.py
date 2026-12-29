"""Online fp8 quantization of dense linear weights on TPU (#1767)."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from unittest import mock

import torch
from torch import nn

from sglang.srt.layers.parameter import PerTensorScaleParameter
from sglang.srt.layers.quantization import fp8
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.fp8_linear import (
    apply_tpu_fp8_linear,
    prepare_tpu_online_fp8_linear_weights,
    prepare_tpu_per_tensor_fp8_linear_weights,
)
from sglang_tpu.quantization.dense_fp8 import TpuDenseFp8LinearMethod

_FP8 = torch.float8_e4m3fn
_UNLOADED = torch.finfo(torch.float32).min


def _online_fp8_method() -> TpuDenseFp8LinearMethod:
    """The TPU Fp8LinearMethod for an unquantized checkpoint, as `Fp8Config()` builds."""
    method = object.__new__(TpuDenseFp8LinearMethod)
    method.block_quant = False
    method.use_mxfp8 = False
    method.is_checkpoint_fp8_serialized = False
    method.cutlass_fp8_supported = False
    method.use_marlin = False
    return method


def _quantize_on_tpu(weight: torch.Tensor) -> nn.Module:
    layer = nn.Module()
    layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
    _online_fp8_method().process_weights_after_loading(layer)
    return layer


def _replica_qkv_shards() -> tuple[torch.Tensor, torch.Tensor]:
    """Two TP ranks' fused q|k|v shards that share one replicated kv head.

    Each rank holds different q rows. Rank 0's q rows have the larger amax,
    so a shard-wide scale would differ between the replicas.
    """
    generator = torch.Generator().manual_seed(0)
    kv = torch.randn(2 * 16, 32, generator=generator)
    q_rank0 = torch.randn(32, 32, generator=generator) * 8.0
    q_rank1 = torch.randn(32, 32, generator=generator)
    return torch.cat([q_rank0, kv]), torch.cat([q_rank1, kv])


class TestTpuOnlineFp8Linear(CustomTestCase):
    def test_replicated_kv_rows_are_byte_identical_across_ranks(self):
        shard0, shard1 = _replica_qkv_shards()

        layer0 = _quantize_on_tpu(shard0)
        layer1 = _quantize_on_tpu(shard1)

        # Post-load layout is a contiguous [K, N]; kv columns follow the 32 q
        # columns.
        self.assertTrue(layer0.weight.is_contiguous())
        self.assertTrue(layer1.weight.is_contiguous())
        kv0 = layer0.weight.view(torch.uint8)[:, 32:]
        kv1 = layer1.weight.view(torch.uint8)[:, 32:]
        self.assertTrue(torch.equal(kv0, kv1))
        self.assertTrue(torch.equal(layer0.weight_scale[32:], layer1.weight_scale[32:]))

    def test_per_tensor_scale_would_split_the_replicas(self):
        # Guards the premise of the test above: without per-row scales the
        # same kv rows get different fp8 bytes on the two ranks.
        shard0, shard1 = _replica_qkv_shards()

        q0, _ = fp8.input_to_float8(shard0, dtype=_FP8)
        q1, _ = fp8.input_to_float8(shard1, dtype=_FP8)

        self.assertFalse(
            torch.equal(q0[32:].view(torch.uint8), q1[32:].view(torch.uint8))
        )

    def test_layer_keeps_post_load_layout_and_row_scales(self):
        # _scaled_mm needs K, N % 16 == 0: rows 2..15 and columns 4..31 are zero.
        weight = torch.zeros(16, 32)
        weight[0, :4] = torch.tensor([1.0, -2.0, 0.5, 0.0])

        layer = _quantize_on_tpu(weight)

        self.assertEqual(layer.weight.dtype, _FP8)
        self.assertEqual(tuple(layer.weight.shape), (32, 16))
        # apply_tpu_fp8_linear reads a contiguous [K, N] base tensor, not a
        # transposed view of the [N, K] weight.
        self.assertTrue(layer.weight.is_contiguous())
        self.assertIsNone(layer.weight.data._base)
        self.assertTrue(layer.weight_scale.is_contiguous())
        self.assertEqual(tuple(layer.weight_scale.shape), (16, 1))
        self.assertIsNone(layer.input_scale)
        fp8_max = torch.finfo(_FP8).max
        expected_scales = torch.tensor([[2.0 / fp8_max]] + [[1e-12]] * 15)
        self.assertTrue(torch.equal(layer.weight_scale, expected_scales))
        # An all-zero row keeps the finite floor scale and quantizes to zeros.
        self.assertEqual(layer.weight[:, 1].float().tolist(), [0.0] * 32)
        self.assertEqual(
            layer.weight[:4, 0].float().tolist(), [224.0, -448.0, 112.0, 0.0]
        )

    def test_channelwise_round_trip_is_within_fp8_precision(self):
        weight = torch.randn(64, 128, generator=torch.Generator().manual_seed(1))

        layer = nn.Module()
        layer.weight = nn.Parameter(weight.clone(), requires_grad=False)

        prepare_tpu_online_fp8_linear_weights(layer, dtype=_FP8)

        dequant = layer.weight.t().float() * layer.weight_scale
        relative_error = (dequant - weight).abs().max() / weight.abs().max()
        self.assertLess(relative_error.item(), 0.07)

    def test_unaligned_projections_stay_in_checkpoint_dtype(self):
        # A GDN in_proj_ba shard at TP8 is [N=4, K=2048]; _scaled_mm needs K, N % 16 == 0.
        gen = torch.Generator().manual_seed(2)
        for out_size, in_size in ((4, 2048), (32, 24)):
            with self.subTest(n=out_size, k=in_size):
                weight = torch.randn(out_size, in_size, generator=gen).to(
                    torch.bfloat16
                )
                layer = nn.Module()
                layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
                param = layer.weight

                prepare_tpu_online_fp8_linear_weights(layer, dtype=_FP8)

                self.assertIs(layer.weight, param)
                self.assertEqual(layer.weight.dtype, torch.bfloat16)
                self.assertTrue(layer.weight.is_contiguous())
                self.assertTrue(torch.equal(layer.weight, weight.t()))
                self.assertIsNone(layer.weight_scale)
                self.assertIsNone(layer.input_scale)

                x = torch.randn(3, in_size, generator=gen).to(torch.bfloat16)
                out = apply_tpu_fp8_linear(
                    x=x, weight=layer.weight, weight_scale=layer.weight_scale
                )
                torch.testing.assert_close(out, x @ weight.t())


def _serialized_per_tensor_fp8_method(
    activation_scheme: str = "static",
) -> TpuDenseFp8LinearMethod:
    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme=activation_scheme,
        weight_block_size=None,
    )
    return TpuDenseFp8LinearMethod(config)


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


def _make_per_tensor_layer(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    logical_widths: list[int] | None = None,
    input_scale: torch.Tensor | None = None,
) -> nn.Module:
    layer = nn.Module()
    layer.orig_dtype = torch.bfloat16
    layer.logical_widths = (
        logical_widths if logical_widths is not None else [weight.shape[0]]
    )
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
                layer = _make_per_tensor_layer(
                    weight_q,
                    scale_t,
                    logical_widths=widths,
                    input_scale=torch.full((len(widths),), 0.02),
                )
                stale_in = layer.input_scale
                method = _serialized_per_tensor_fp8_method()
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
                        with mock.patch("torch._scaled_mm", side_effect=_cpu_scaled_mm):
                            out = method.apply(layer, x, bias=bias)
                        ref = x.float() @ weight_ref.t() + (
                            bias.float() if bias is not None else 0.0
                        )
                        self.assertEqual(out.dtype, torch.bfloat16)
                        self._assert_shard_parity(out, ref, widths, tol=0.08)

        weight_q, _, _ = _quantize_shards([32], 32, [0.05], seed=11)
        ch_scales = torch.linspace(0.01, 0.32, 32, dtype=torch.float32)
        layer = _make_per_tensor_layer(weight_q, ch_scales, logical_widths=[32])
        prepare_tpu_per_tensor_fp8_linear_weights(layer)
        self.assertEqual(tuple(layer.weight_scale.shape), (32, 1))
        self.assertTrue(torch.equal(layer.weight_scale.reshape(-1), ch_scales))

    def test_replicated_shards_stay_byte_identical_across_tp_ranks(self):
        qk, _, _ = _quantize_shards([16, 16], 64, [0.02, 0.02], seed=4)
        vz0, _, _ = _quantize_shards([32, 32], 64, [0.02, 0.25], seed=5)
        vz1, _, _ = _quantize_shards([32, 32], 64, [0.02, 0.25], seed=6)
        scales = torch.tensor([0.02, 0.02, 0.02, 0.25], dtype=torch.float32)
        l0 = _make_per_tensor_layer(
            torch.cat([qk, vz0]), scales, logical_widths=[16, 16, 32, 32]
        )
        l1 = _make_per_tensor_layer(
            torch.cat([qk, vz1]), scales, logical_widths=[16, 16, 32, 32]
        )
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
                layer = _make_per_tensor_layer(
                    weight_q,
                    scale_t,
                    logical_widths=widths,
                    input_scale=torch.full((len(widths),), 0.05),
                )
                stale_w, stale_in = layer.weight_scale, layer.input_scale
                method = _serialized_per_tensor_fp8_method()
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
            (
                "neg_inf_scale",
                [float("-inf"), float("-inf")],
                [16, 16],
                "finite and non-negative",
            ),
            ("neg_scale", [0.02, -0.01], [16, 16], "finite and non-negative"),
            ("bad_widths_sum", [0.02, 0.03], [16, 8], "logical widths"),
            ("bad_scale_shape", [0.02, 0.03, 0.04], [16, 16], "Unsupported"),
        )
        for name, scale_vals, widths, pattern in bad_scale_cases:
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, pattern):
                prepare_tpu_per_tensor_fp8_linear_weights(
                    _make_per_tensor_layer(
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
