"""MoEGate fp32 router logits for configs that ask for the reference gate numerics.

Off CUDA the gate used to return bf16 logits even when the config asked for the
reference's fp32 gate (router_aot_gate_numerics). bf16 logits and their bf16
sigmoid move every biased choice by up to ~2 bf16 ULPs, which swaps experts
that sit that close to the top-k boundary. Pure CPU math, no device needed.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.models.deepseek_v2 as dv2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

E, H, TOKENS = 256, 512, 2048


def _logits(x, fp32_numerics):
    """MoEGate.forward on the plain non-CUDA branch (TPU, CPU without AMX)."""
    config = SimpleNamespace(n_routed_experts=E, hidden_size=H, topk_method="noaux_tc")
    if fp32_numerics is not None:
        config.router_aot_gate_numerics = fp32_numerics
    no_determinism = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False)
    )
    with (
        patch.object(dv2, "_use_aiter", False),
        patch.object(dv2, "_is_cpu", False),
        patch.object(dv2, "_is_cuda", False),
        patch.object(dv2, "get_exec", return_value=no_determinism),
    ):
        gate = dv2.MoEGate(config=config, quant_config=None)
        g = torch.Generator().manual_seed(0)
        gate.weight.data = (torch.randn(E, H, generator=g) * 0.05).to(torch.bfloat16)
        return gate(x), gate.weight.data


class TestMoEGateFp32Logits(CustomTestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(1)
        self.x = torch.randn(TOKENS, H, generator=g).to(torch.bfloat16)

    def test_requested_numerics_give_fp32_logits(self):
        got, w = _logits(self.x, True)
        self.assertEqual(got.dtype, torch.float32)
        torch.testing.assert_close(
            got, self.x.float() @ w.float().t(), rtol=0, atol=1e-5
        )
        # Absent or off, the gate keeps its bf16 logits.
        for numerics in (None, False):
            with self.subTest(router_aot_gate_numerics=numerics):
                self.assertEqual(_logits(self.x, numerics)[0].dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
