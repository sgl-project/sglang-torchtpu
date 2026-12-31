"""SGLANG_TPU_ENABLE_MOE_ROUTER_FP32_ACCUM (sglang_tpu/hooks/moe_router_fp32_accum.py):
fp32-accumulated router logits from a bf16 MoEGate weight on TPU.

On TPU, MoEGate's bf16 path is the non-CUDA F.linear in bf16, so top-k sees
bf16-rounded logits where CUDA's cuBLAS tier (linear_bf16_fp32) returns fp32
accumulation. With the variable set, the AROUND hook on MoEGate.forward returns
F.linear(x.float(), w.float()); unset, no hook is registered.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.models import deepseek_v2
from sglang.srt.models.deepseek_v2 import MoEGate
from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs
from sglang_tpu.hooks import moe_router_fp32_accum as hooks

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BF16, FP32 = torch.bfloat16, torch.float32
EXPERTS, HIDDEN = 256, 7168  # DeepSeek-V3's router shape
ROUTER_INIT_STD = 0.02
# fp32 eps x sqrt(HIDDEN), about 1e-5: the accumulation error of an fp32 sum of
# HIDDEN exact products, relative to fp64. bf16 logits are off by about 1e-3.
FP32_ROUTER_MAX_REL_ERROR = 1e-5
TARGET = "sglang.srt.models.deepseek_v2.MoEGate.forward"


def _gate(weight_dtype=BF16, tokens=64, seed=0):
    """A MoEGate holding a router-like weight, and bf16 hidden states."""
    g = torch.Generator().manual_seed(seed)
    config = SimpleNamespace(
        n_routed_experts=EXPERTS,
        hidden_size=HIDDEN,
        topk_method="greedy",
        router_fp32=weight_dtype == FP32,
    )
    gate = MoEGate(config, quant_config=None)
    weight = torch.randn(EXPERTS, HIDDEN, generator=g) * ROUTER_INIT_STD
    gate.weight.data = weight.to(weight_dtype)
    x = torch.randn(tokens, HIDDEN, generator=g).to(BF16)
    return gate, x


def _reference(x, gate):
    """fp64 ``x @ W.T`` with the gate's own weight."""
    return x.double() @ gate.weight.data.double().T


def _router_error(logits, reference):
    return ((logits.double() - reference).abs().max() / reference.abs().max()).item()


class TestMoeRouterFp32Accum(CustomTestCase):
    def setUp(self):
        # MoEGate.forward reads the deterministic-inference flag; no engine is published.
        exec_config = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )
        patcher = mock.patch.object(deepseek_v2, "get_exec", return_value=exec_config)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.hooked_forward = _wrap_fn(
            MoEGate.forward, hooks.moe_gate_forward, HookType.AROUND
        )

    @torch.no_grad()
    def test_stock_bf16_gate_returns_bf16_logits_off_cuda(self):
        """The TPU path the hook replaces: bf16 logits, outside the fp32 bound."""
        gate, x = _gate()
        logits = MoEGate.forward(gate, x)
        self.assertEqual(logits.dtype, BF16)
        self.assertGreater(
            _router_error(logits, _reference(x, gate)), FP32_ROUTER_MAX_REL_ERROR
        )

    @torch.no_grad()
    def test_bf16_gate_is_fp32_accumulated(self):
        gate, x = _gate()
        logits = self.hooked_forward(gate, x)
        self.assertEqual(logits.dtype, FP32)
        torch.testing.assert_close(
            logits,
            torch.nn.functional.linear(x.float(), gate.weight.float()),
            rtol=0,
            atol=0,
        )
        self.assertLessEqual(
            _router_error(logits, _reference(x, gate)), FP32_ROUTER_MAX_REL_ERROR
        )

    @torch.no_grad()
    def test_fp32_weight_gate_keeps_the_original(self):
        """An fp32 weight (router_fp32) keeps core's own fp32 path."""
        gate, x = _gate(weight_dtype=FP32)
        with mock.patch.object(
            hooks, "fp32_accumulated_router_logits", side_effect=AssertionError
        ):
            torch.testing.assert_close(
                self.hooked_forward(gate, x), MoEGate.forward(gate, x), rtol=0, atol=0
            )

    def test_hook_is_registered_only_when_enabled(self):
        with envs.SGLANG_TPU_ENABLE_MOE_ROUTER_FP32_ACCUM.override(False):
            self.assertEqual(hooks.hook_specs(), [])
        with envs.SGLANG_TPU_ENABLE_MOE_ROUTER_FP32_ACCUM.override(True):
            self.assertEqual(
                hooks.hook_specs(),
                [(TARGET, hooks.moe_gate_forward, HookType.AROUND)],
            )

    def test_hook_target_is_the_moe_gate_forward(self):
        """Every MoEGate user (DeepSeek-V2/V3/V4, Kimi-K2.5, Kimi-K3) imports this class."""
        module, cls, method = TARGET.rsplit(".", 2)
        self.assertEqual(module, MoEGate.__module__)
        self.assertIs(getattr(deepseek_v2, cls).__dict__[method], MoEGate.forward)
        from sglang.srt.models import kimi_k3

        self.assertIs(kimi_k3.MoEGate, MoEGate)


if __name__ == "__main__":
    unittest.main()
