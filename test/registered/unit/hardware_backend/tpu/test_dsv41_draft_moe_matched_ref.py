# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the matched draft MoE reference (draft_moe_matched_ref): the
quantization follows gmm_v2's and fp8_linear's formulas and the reference stays
close to the unquantized math."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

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


if __name__ == "__main__":
    unittest.main()
