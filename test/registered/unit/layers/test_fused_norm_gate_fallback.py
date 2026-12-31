"""FusedRMSNormGated BaseFusedOp dispatch and pure-PyTorch fallback."""

import unittest
from unittest.mock import patch

import torch

import sglang.kernels.fused_op as fused_op
from sglang.kernels.ops.attention.fla import fused_norm_gate
from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _reference(x, g, weight, eps, activation):
    x_f = x.float()
    y = x_f * torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
    y = y * weight.float()
    gate = torch.sigmoid(g.float())
    if activation in ("swish", "silu"):
        gate = g.float() * gate
    return (y * gate).to(x.dtype)


def _norm(activation, dtype=torch.float32):
    torch.manual_seed(0)
    norm = FusedRMSNormGated(64, eps=1e-5, activation=activation)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    return norm.to(dtype)


class TestFusedRMSNormGatedFallback(CustomTestCase):
    def test_tpu_oot_and_in_tree_dispatch_use_torch_path(self):
        """TPU (both OOT Mode B and in-tree Mode A) has no Triton; it must
        resolve to forward_native without reaching the Triton launcher."""
        x, g = torch.randn(3, 64), torch.randn(3, 64)
        for mode, oot_key, platform_key in (
            ("oot", "tpu", ""),
            ("mode_a", None, "tpu"),
            ("cpu_no_amx", None, ""),
        ):
            for activation in ("swish", "silu", "sigmoid"):
                with self.subTest(mode=mode, activation=activation):
                    norm = _norm(activation)
                    with (
                        patch.object(
                            fused_op, "_oot_dispatch_key", return_value=oot_key
                        ),
                        patch.object(
                            fused_op, "_platform_key", return_value=platform_key
                        ),
                        patch.object(
                            fused_norm_gate,
                            "rms_norm_gated",
                            side_effect=AssertionError("unexpected Triton call"),
                        ),
                    ):
                        out = norm(x, g)
                    torch.testing.assert_close(
                        out, _reference(x, g, norm.weight, norm.eps, activation)
                    )

    def test_cuda_dispatches_to_triton(self):
        x, g = torch.randn(3, 64), torch.randn(3, 64)
        norm = _norm("silu")
        sentinel = torch.zeros_like(x)
        with (
            patch.object(fused_op, "_oot_dispatch_key", return_value=None),
            patch.object(fused_op, "_platform_key", return_value="cuda"),
            patch.object(
                fused_norm_gate, "rms_norm_gated", return_value=sentinel
            ) as triton_fn,
        ):
            out = norm(x, g)
        triton_fn.assert_called_once()
        self.assertIs(out, sentinel)

    def test_prenorm_residual_out_follows_triton(self):
        """residual_out is the pre-norm stream, in layer_norm_gated_fwd's dtype."""
        x, g, residual = (torch.randn(3, 64, dtype=torch.bfloat16) for _ in range(3))
        norm = _norm("silu", torch.bfloat16)
        with patch.object(fused_op, "_oot_dispatch_key", return_value="tpu"):
            _, with_residual = norm(
                x, g, residual=residual, prenorm=True, residual_in_fp32=True
            )
            _, fp32_no_residual = norm(x, g, prenorm=True, residual_in_fp32=True)
            _, plain = norm(x, g, prenorm=True)
        self.assertEqual(with_residual.dtype, torch.bfloat16)
        torch.testing.assert_close(
            with_residual, (x.float() + residual.float()).bfloat16()
        )
        self.assertEqual(fp32_no_residual.dtype, torch.float32)
        torch.testing.assert_close(fp32_no_residual, x.float())
        torch.testing.assert_close(plain, x)


if __name__ == "__main__":
    unittest.main()
