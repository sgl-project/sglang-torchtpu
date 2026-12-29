# SPDX-License-Identifier: Apache-2.0
"""The SwiGLU clamp Ling-3.3 applies after the SiLU on its last eight layers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F
from parameterized import parameterized

from sglang.srt.models.bailing_moe_v3 import BailingMoE
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import fp8_moe
from sglang_tpu.moe.activation import clamped_silu_activation
from sglang_tpu.moe.pallas import fused_moe_op
from sglang_tpu.moe.pallas.fused_rs import gmm_v2_gather_scatter
from sglang_tpu.moe.pallas.gmm_v2 import apply_act_fn
from sglang_tpu.quantization.moe import TpuFp8MoEMethod

register_tpu_ci(est_time=15, suite="stage-a-test-tpu-unit", chips=1)

LIMIT = 10.0


def reference(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    # BailingMoeV3MLP.forward in the checkpoint's modeling_bailing_moe_v3_3.py.
    return F.silu(gate).clamp(max=LIMIT) * up.clamp(min=-LIMIT, max=LIMIT)


class TestPostSiluClamp(CustomTestCase):
    @parameterized.expand(["gmm_v2", "fused_rs"])
    def test_kernels_match_the_checkpoint_model(self, kernel):
        # 5e-5 of the product separates clamping after the SiLU from before it.
        gate = torch.linspace(-20, 20, 401).repeat(2, 1)
        up = torch.linspace(-15, 15, 401).flip(0).repeat(2, 1)
        acc = jnp.asarray(torch.cat((gate, up), dim=-1).numpy())
        name = clamped_silu_activation("silu", gemm1_clamp_limit=LIMIT)
        if kernel == "gmm_v2":
            got = apply_act_fn(acc, 401, name)
            before = apply_act_fn(acc, 401, f"silu_and_mul_clamp:{LIMIT}")
        else:
            got = gmm_v2_gather_scatter.apply_act_fn(acc, name)
            before = gmm_v2_gather_scatter.apply_act_fn(
                acc, f"silu_and_mul_clamp:{LIMIT}"
            )
        want = reference(gate, up).numpy()
        np.testing.assert_allclose(np.asarray(got), want, rtol=2e-6, atol=1e-6)
        self.assertGreater(np.abs(np.asarray(before) - want).max(), 1e-4)

    def test_only_the_configured_layers_clamp(self):
        limits = [0] * 64 + [10] * 8
        got = [BailingMoE._get_swiglu_limit(limits, i) for i in range(72)]
        self.assertEqual(got, [None] * 64 + [10] * 8)

    @parameterized.expand(
        [
            ("ling", dict(gemm1_clamp_limit=10), "silu_post_clamp:10.0"),
            ("glm", dict(swiglu_limit=10), "silu_and_mul_clamp:10.0"),
            ("unclamped", {}, "silu"),
            # MiniMax-M3: an alpha makes the limit part of another activation.
            ("alpha", dict(gemm1_clamp_limit=7, gemm1_alpha=1.7), "silu"),
        ]
    )
    def test_fp8_experts_pass_the_clamp_to_the_kernel(self, _, limits, want):
        method = object.__new__(TpuFp8MoEMethod)
        config = dict(
            activation="silu",
            apply_router_weight_on_input=False,
            no_combine=False,
            swiglu_limit=None,
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
        )
        method.moe_runner_config = SimpleNamespace(**{**config, **limits})
        method.block_quant = False
        method.handles_moe_reduction = False
        layer = SimpleNamespace(
            num_fused_shared_experts=0,
            num_local_experts=2,
            w13_weight=None,
            w2_weight=None,
            w13_weight_scale=None,
            w2_weight_scale=None,
        )
        dispatch = SimpleNamespace(
            hidden_states=torch.zeros(1, 8, dtype=torch.bfloat16),
            topk_output=(torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int64), None),
        )
        parallel = SimpleNamespace(moe_ep_size=1, moe_ep_rank=0)
        with (
            patch.object(fp8_moe, "get_parallel", return_value=parallel),
            patch.object(fused_moe_op, "fused_moe_call") as kernel,
        ):
            method.apply(layer, dispatch)
        self.assertEqual(kernel.call_args.kwargs["activation"], want)

    def test_two_clamps_are_an_error(self):
        with self.assertRaisesRegex(ValueError, "cannot set both"):
            clamped_silu_activation("silu", swiglu_limit=7, gemm1_clamp_limit=7)


if __name__ == "__main__":
    unittest.main()
