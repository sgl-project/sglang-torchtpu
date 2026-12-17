# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the matched draft MoE reference (draft_moe_matched_ref): the
quantization follows gmm_v2's and fp8_linear's formulas and the reference stays
close to the unquantized math."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.deepseek_v41 import draft_moe_matched_ref as ref


class TestMatchedRef(CustomTestCase):
    def test_block_quant_is_per_512_and_zero_safe(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, (4, 1024)).astype(np.float32)
        x[:, 512:] *= 100.0  # a hot block must not coarsen the cold one
        x[1, :512] = 0.0
        q, s = ref.quant_blocks(jnp.asarray(x, jnp.bfloat16))
        self.assertEqual(s.shape, (4, 2))
        self.assertEqual(float(s[1, 0]), 0.0)
        self.assertTrue(np.all(np.asarray(q[1, :512], np.float32) == 0))
        back = (
            np.asarray(q, np.float32).reshape(4, 2, 512)
            * np.asarray(s, np.float32)[..., None]
        )
        cold = np.abs(back[:, 0] - x[:, :512]).max()
        self.assertLess(cold, 0.2)  # fp8 error at the cold block's own scale

    def test_expert_ffn_tracks_unquantized_math(self):
        rng = np.random.default_rng(1)
        hidden, inter = 1024, 512
        x = jnp.asarray(rng.normal(0, 0.5, (8, hidden)), jnp.bfloat16)
        w1 = rng.choice([-2, -1, -0.5, 0, 0.5, 1, 2], (hidden, 2 * inter))
        w2 = rng.choice([-2, -1, -0.5, 0, 0.5, 1, 2], (inter, hidden))
        s1 = rng.uniform(0.01, 0.02, (hidden // 512, 2 * inter))
        s2 = rng.uniform(0.01, 0.02, (inter // 512, hidden))
        out = ref.expert_ffn(
            x,
            jnp.asarray(w1, ref.FP8),
            jnp.asarray(s1, jnp.float32),
            jnp.asarray(w2, ref.FP8),
            jnp.asarray(s2, jnp.float32),
            inter_padded=inter,
            tile_k1=512,
            tile_k2=512,
        )
        w1f = w1 * np.repeat(s1, 512, axis=0)
        w2f = w2 * np.repeat(s2, 512, axis=0)
        acc1 = np.asarray(x, np.float32) @ w1f
        mid = np.asarray(
            ref.clamped_swiglu(
                jnp.asarray(acc1[:, :inter]), jnp.asarray(acc1[:, inter:])
            )
        )
        exact = mid @ w2f
        rel = np.abs(np.asarray(out, np.float32) - exact).max() / np.abs(exact).max()
        self.assertLess(rel, 0.08)

    def test_bf16_scaling_matches_gmm_v2_not_f32(self):
        """gmm_v2 casts each block dot to the BF16 accumulator and scales it in
        BF16: x = e0, w[0, 0] = 6 (scale 0.01) gives 6 * 0.01 rounded the BF16 way
        (0.06005859375), not the f32 product's BF16 (0.059814453125)."""
        x = np.zeros((1, 5120), np.float32)
        x[0, 0] = 1.0
        q, s = ref.quant_blocks(jnp.asarray(x, jnp.bfloat16))
        w = np.zeros((5120, 1), np.float32)
        w[0, 0] = 6.0
        ws = jnp.full((10, 1), 0.01, jnp.float32)
        out = ref.block_gemm(q, s, jnp.asarray(w, ref.FP8), ws, tile_k=512)
        self.assertEqual(float(out[0, 0]), 0.06005859375)
        f32 = ref.block_gemm(
            q,
            s,
            jnp.asarray(w, ref.FP8),
            ws,
            tile_k=512,
            acc_dtype=jnp.float32,
        ).astype(jnp.bfloat16)
        self.assertEqual(float(f32[0, 0]), 0.059814453125)

    def test_tile_grouping_changes_the_bf16_sum(self):
        rng = np.random.default_rng(3)
        x = jnp.asarray(rng.normal(0, 1, (8, 2048)), jnp.bfloat16)
        w = jnp.asarray(rng.choice([-1, 1, 0.5, -0.5], (2048, 64)), ref.FP8)
        ws = jnp.asarray(rng.uniform(0.5, 2, (4, 64)), jnp.float32)
        q, s = ref.quant_blocks(x)
        a = ref.block_gemm(q, s, w, ws, tile_k=512)
        b = ref.block_gemm(q, s, w, ws, tile_k=1024)  # (b0+b1)+(b2+b3), not sequential
        self.assertEqual(a.dtype, jnp.bfloat16)
        self.assertFalse(bool(jnp.all(a == b)))  # the grouping is part of the spec

    def test_activation_consumes_bf16_gate_up(self):
        g = jnp.asarray([[3.0], [20.0]], jnp.bfloat16)
        u = jnp.asarray([[0.5], [-30.0]], jnp.bfloat16)
        out = ref.clamped_swiglu(g, u)
        self.assertEqual(out.dtype, jnp.bfloat16)
        exp = (np.array([3.0, 10.0]) / (1 + np.exp(-np.array([3.0, 10.0])))) * np.array(
            [0.5, -10.0]
        )
        np.testing.assert_allclose(np.asarray(out, np.float32)[:, 0], exp, rtol=1e-2)

    def test_shared_tp_equivalent_split_matters_only_for_down(self):
        rng = np.random.default_rng(2)
        hidden, inter = 256, 256
        x = jnp.asarray(rng.normal(0, 0.5, (4, hidden)), jnp.bfloat16)
        wgu = jnp.asarray(rng.normal(0, 0.05, (2 * inter, hidden)), jnp.float32)
        wd = jnp.asarray(rng.normal(0, 0.05, (hidden, inter)), jnp.float32)
        wd = wd.at[:, :32].multiply(50.0)  # one hot K shard
        tp8 = ref.shared_expert_tp_equivalent(x, wgu, wd, tp=8)
        tp1 = ref.shared_expert_tp_equivalent(x, wgu, wd, tp=1)
        xf = np.asarray(x, np.float32)
        gu = xf @ np.asarray(wgu).T
        mid = np.asarray(
            ref.clamped_swiglu(jnp.asarray(gu[:, :inter]), jnp.asarray(gu[:, inter:]))
        )
        exact = mid @ np.asarray(wd).T
        e8 = np.abs(np.asarray(tp8, np.float32) - exact).mean()
        e1 = np.abs(np.asarray(tp1, np.float32) - exact).mean()
        self.assertLess(e8, e1)  # per-shard scales are finer than one over all K

    def test_shared_activation_rounds_after_the_silu(self):
        """torch_tpu's SiLU rounds its f32 result to BF16 before the BF16 product
        with up: gate 1.3125, up 1.5 gives 1.546875 (not 1.5625 rounding after
        the sigmoid, nor 1.5546875 rounding after the product)."""
        g = jnp.asarray([[1.3125, 20.0]], jnp.bfloat16)
        u = jnp.asarray([[1.5, -30.0]], jnp.bfloat16)  # 20 and -30 clamp to +-10
        out = ref.shared_swiglu(g, u)
        self.assertEqual(out.dtype, jnp.bfloat16)
        self.assertEqual(float(out[0, 0]), 1.546875)
        self.assertAlmostEqual(float(out[0, 1]), -100.0, delta=0.5)

    def test_routed_scale_multiplies_the_bf16_combined_output(self):
        """Weight 0.3 (BF16 0.30078125) on a unit expert output, scale 1.5:
        0.451171875 (folding 1.5 into the weight before BF16 gives 0.44921875)."""
        out = ref.routed_partial(
            jnp.ones((1, 1, 4), jnp.bfloat16), jnp.asarray([[0.3]], jnp.float32), 1.5
        )
        self.assertEqual(float(out[0, 0]), 0.451171875)
        folded = ref.combine(jnp.ones((1, 1, 4), jnp.bfloat16), jnp.asarray([[0.45]]))
        self.assertEqual(float(folded[0, 0]), 0.44921875)

    def test_router_rounds_scores_to_bf16_before_the_bias(self):
        """A near tie for the last slot: logits 0 (bias 5e-4) and 2^-8 (bias 0).
        With BF16 softplus and sqrt the first wins (0.832531 vs 0.832031); in f32
        the second would (0.833055 vs 0.833728)."""
        logits = jnp.asarray([[4.0, 3.0, 0.0, 0.00390625]], jnp.bfloat16)
        bias = jnp.asarray([0.0, 0.0, 0.0005, 0.0], jnp.float32)
        w, ids = ref.fallback_route(logits, bias, topk=3)
        self.assertEqual(sorted(np.asarray(ids)[0].tolist()), [0, 1, 2])
        f32 = jnp.sqrt(jax.nn.softplus(logits.astype(jnp.float32))) + bias
        self.assertEqual(
            sorted(np.asarray(jax.lax.top_k(f32, 3)[1])[0].tolist()), [0, 1, 3]
        )
        np.testing.assert_allclose(float(jnp.sum(w)), 1.0, rtol=1e-6)

    def test_router_keeps_bf16_through_exp_and_log1p(self):
        """torch_tpu's BF16 softplus rounds after exp as well: logits 0.7421875
        (bias 1e-3) and 0.75 (bias 0) for the last slot pick the first (1.0635
        vs 1.0625); exp kept in f32 until after log1p would pick the second
        (1.0635 vs 1.0703125)."""
        logits = jnp.asarray([[4.0, 3.0, 0.7421875, 0.75]], jnp.bfloat16)
        bias = jnp.asarray([0.0, 0.0, 0.001, 0.0], jnp.float32)
        _, ids = ref.fallback_route(logits, bias, topk=3)
        self.assertEqual(sorted(np.asarray(ids)[0].tolist()), [0, 1, 2])
        x = logits.astype(jnp.float32)
        f32_exp = jnp.log1p(jnp.exp(x)).astype(jnp.bfloat16).astype(jnp.float32)
        f32_exp = jnp.sqrt(f32_exp).astype(jnp.bfloat16).astype(jnp.float32) + bias
        self.assertEqual(
            sorted(np.asarray(jax.lax.top_k(f32_exp, 3)[1])[0].tolist()), [0, 1, 3]
        )


if __name__ == "__main__":
    unittest.main()
