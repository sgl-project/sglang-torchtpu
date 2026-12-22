"""Single-token packed-MXFP4 MoE kernel vs the gmm_v2 path of _fused_moe_jax."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

import unittest
from unittest import mock

from sglang.test.test_utils import CustomTestCase

try:
    import jax
    import jax.numpy as jnp
    import numpy as np

    _HAS_TPU = any(d.platform == "tpu" for d in jax.devices())
except Exception:  # pragma: no cover - non-TPU host
    _HAS_TPU = False

# Scaled-down Kimi-K3 shape: EP4, 16 local of 64 experts, top-8, SiTU. Not a
# validated MoE, so these cases force validated() to exercise the kernel math.
H, N, LOCAL, GLOBAL, K = 512, 256, 16, 64, 8
ACT = "situ:4.0:25.0"
# Kimi-K3's validated MoE: latent 3584, intermediate 3072 / 4 per rank (TP32),
# top-16 of 896. 16 local experts instead of EP8's 112 keep the test small; the
# gate and the expert offsets do not depend on the local count.
K3_H, K3_N, K3_LOCAL, K3_GLOBAL, K3_K = 3584, 768, 16, 896, 16


def _weights(h, n, local, seed=0):
    """Random packed-MXFP4 w13 [E, h/2, 2n], w2 [E, n/2, h] and their scales."""
    keys = jax.random.split(jax.random.PRNGKey(seed), 4)
    u8 = lambda key, shape: jax.random.randint(key, shape, 0, 256, jnp.int32).astype(
        jnp.uint8
    )
    e8 = lambda key, shape: (
        2.0 ** jax.random.randint(key, shape, -9, -5).astype(jnp.float32)
    )
    return dict(
        w1=u8(keys[0], (local, h // 2, 2 * n)),
        w2=u8(keys[1], (local, n // 2, h)),
        w1_scale=e8(keys[2], (local, h // 32, 1, 2 * n)),
        w2_scale=e8(keys[3], (local, n // 32, 1, h)),
    )


def _x(h, scale=0.5, seed=1):
    return jnp.asarray(
        np.random.default_rng(seed).standard_normal((1, h)) * scale, jnp.bfloat16
    )


@unittest.skipUnless(_HAS_TPU, "requires a TPU backend")
class TestSingleTokenMoe(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = _weights(H, N, LOCAL)
        cls.x = _x(H)

    def _run(
        self,
        ids,
        offset,
        kernel_on,
        weights=None,
        x=None,
        num_global=GLOBAL,
        threshold=512,
        force_validated=True,
    ):
        """_fused_moe_jax output, and whether the fused kernel ran."""
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.moe.pallas import single_token_moe
        from sglang_tpu.moe.pallas.fused_moe_op import _fused_moe_jax

        weights = self.weights if weights is None else weights
        x = self.x if x is None else x
        k = len(ids)
        w = np.random.default_rng(k).random(k).astype(np.float32)
        w /= w.sum()

        # Arrays go in as arguments, not closed-over constants, so cases that
        # share a shape share one executable (and the compile cache sees the
        # same HLO across runs). The jit is per call: the spy fires at trace.
        def moe(x, weights, topk_weights, topk_ids):
            return _fused_moe_jax(
                hidden_states=x,
                **weights,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                w1_bias=None,
                w2_bias=None,
                topk=k,
                activation_name=ACT,
                global_num_experts=num_global,
                expert_group_offset=offset,
                permute_dense_threshold=threshold,
            )

        with (
            tpu_envs.SGLANG_TPU_ENABLE_SINGLE_TOKEN_MOE_KERNEL.override(kernel_on),
            mock.patch.object(
                single_token_moe,
                "single_token_moe",
                wraps=single_token_moe.single_token_moe,
            ) as spy,
            mock.patch.object(
                single_token_moe,
                "validated",
                (lambda *a: True) if force_validated else single_token_moe.validated,
            ),
        ):
            out = jax.jit(moe)(
                x,
                weights,
                jnp.asarray(w[None], jnp.bfloat16),
                jnp.asarray(np.asarray(ids)[None], jnp.int32),
            )
        return np.asarray(out.astype(jnp.float32)), spy.called

    def _check(self, ids, offset, msg, **kw):
        ref, ref_ran = self._run(ids, offset, kernel_on=False, **kw)
        got, ran = self._run(ids, offset, kernel_on=True, **kw)
        self.assertFalse(ref_ran, msg)
        self.assertTrue(ran, f"kernel did not run: {msg}")
        self.assertEqual(got.shape, ref.shape)
        rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        self.assertLess(float(rel), 1e-2, msg)

    def test_matches_gmm_path(self):
        rng = np.random.default_rng(0)
        cases = [
            (rng.choice(GLOBAL, K, replace=False), 16),  # some local hits
            (np.arange(K) + 16, 16),  # every slot local
            (np.r_[np.arange(K - 1) + 40, -1], 32),  # a padded (-1) slot
        ]
        for ids, offset in cases:
            self._check(ids, offset, f"{ids=} {offset=}")

    def test_no_local_hit_is_zero(self):
        got, ran = self._run(np.arange(K) + 40, 0, kernel_on=True)
        self.assertTrue(ran)
        np.testing.assert_array_equal(got, np.zeros((1, H), np.float32))

    def test_independent_of_permute_dense_threshold(self):
        """The kernel reads topk_ids directly, so it also runs with the default
        threshold of 0 (argsort permute on the general path)."""
        self._check(np.arange(K) + 16, 16, "threshold=0", threshold=0)

    def test_unvalidated_moe_keeps_gmm_path(self):
        """Only VALIDATED_MOE takes the kernel; this scaled-down MoE does not."""
        _, ran = self._run(np.arange(K) + 16, 16, kernel_on=True, force_validated=False)
        self.assertFalse(ran)

    def test_kimi_k3_shape(self):
        """The validated Kimi-K3 MoE takes the kernel and matches gmm_v2."""
        offset = K3_LOCAL * 2  # this rank owns experts 32..47
        rng = np.random.default_rng(3)
        remote = np.setdiff1d(
            np.arange(K3_GLOBAL), np.arange(offset, offset + K3_LOCAL)
        )
        # 4 local hits among the 16, the rest on other ranks.
        ids = np.r_[
            offset + rng.choice(K3_LOCAL, 4, replace=False),
            rng.choice(remote, K3_K - 4, replace=False),
        ]
        self._check(
            rng.permutation(ids),
            offset,
            "Kimi-K3 TP32/EP8",
            weights=_weights(K3_H, K3_N, K3_LOCAL, seed=3),
            x=_x(K3_H),
            num_global=K3_GLOBAL,
            force_validated=False,
        )

    def test_validated_gate(self):
        from sglang_tpu.moe.pallas.single_token_moe import validated

        for n in (3072, 1536, 768, 384):  # any TP split of the intermediate
            self.assertTrue(validated(3584, n, 896, 16, "situ:4.0:25.0"))
        self.assertFalse(validated(3584, 768, 384, 16, "situ:4.0:25.0"))  # experts
        self.assertFalse(validated(3584, 768, 896, 8, "situ:4.0:25.0"))  # top-k
        self.assertFalse(validated(3584, 768, 896, 16, "silu"))  # activation
        self.assertFalse(validated(7168, 768, 896, 16, "situ:4.0:25.0"))  # width
        self.assertFalse(validated(3584, 1000, 896, 16, "situ:4.0:25.0"))  # not a split

    def test_multiple_intermediate_tiles(self):
        # N=1536 -> two 768-wide tiles; N=640 -> five 128-wide tiles.
        for n in (1536, 640):
            with self.subTest(n=n):
                self._check(
                    np.arange(4),
                    0,
                    f"{n=}",
                    weights=_weights(H, n, 4, seed=n),
                    num_global=4,
                )

    def test_kimi_k3_shard_shape(self):
        """K=3584 latent, N=768 shard (TP32 / EP8), as Kimi-K3 runs it, with a
        larger activation so SiTU saturates."""
        self._check(
            np.arange(4),
            0,
            "K3 shard",
            weights=_weights(3584, 768, 4, seed=3),
            x=_x(3584, scale=4.0),
            num_global=4,
        )


@unittest.skipUnless(_HAS_TPU, "requires a TPU backend")
class TestFewTokenMoe(CustomTestCase):
    """few_token_moe (2..32 tokens, speculative verify) against the gmm_v2 path:
    each distinct local expert runs every row once, weighted per token."""

    def _run(self, ids, wts, x, weights, offset, num_global, kernel_tokens):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.moe.pallas import single_token_moe
        from sglang_tpu.moe.pallas.fused_moe_op import _fused_moe_jax

        k = ids.shape[1]

        def moe(x, weights, topk_weights, topk_ids):
            return _fused_moe_jax(
                hidden_states=x,
                **weights,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                w1_bias=None,
                w2_bias=None,
                topk=k,
                activation_name=ACT,
                global_num_experts=num_global,
                expert_group_offset=offset,
                permute_dense_threshold=512,
            )

        with (
            tpu_envs.SGLANG_TPU_FEW_TOKEN_MOE_MAX_TOKENS.override(kernel_tokens),
            mock.patch.object(
                single_token_moe,
                "few_token_moe",
                wraps=single_token_moe.few_token_moe,
            ) as spy,
            mock.patch.object(single_token_moe, "validated", lambda *a: True),
        ):
            out = jax.jit(moe)(
                x,
                weights,
                jnp.asarray(wts, jnp.bfloat16),
                jnp.asarray(ids, jnp.int32),
            )
        return np.asarray(out.astype(jnp.float32)), spy.called

    def _check(self, tokens, *, h, n, local, num_global, k, offset, seed, x_scale=0.5):
        rng = np.random.default_rng(seed)
        weights = _weights(h, n, local, seed=seed)
        # Every token mixes local experts (shared across tokens, so experts are
        # hit by several rows) with other ranks' experts; the last token is a
        # padding row (TopK's -1) when there are at least 3 tokens.
        remote = np.setdiff1d(np.arange(num_global), np.arange(offset, offset + local))
        ids = np.stack(
            [
                rng.permutation(
                    np.r_[
                        offset + rng.choice(local, k // 2, replace=False),
                        rng.choice(remote, k - k // 2, replace=False),
                    ]
                )
                for _ in range(tokens)
            ]
        )
        if tokens >= 3:
            ids[-1] = -1
        wts = rng.random((tokens, k)).astype(np.float32)
        wts /= wts.sum(-1, keepdims=True)
        x = jnp.asarray(rng.standard_normal((tokens, h)) * x_scale, jnp.bfloat16)
        args = (ids, wts, x, weights, offset, num_global)
        ref, ref_ran = self._run(*args, kernel_tokens=0)
        got, ran = self._run(*args, kernel_tokens=32)
        msg = f"{tokens=} {h=} {n=}"
        self.assertFalse(ref_ran, msg)
        self.assertTrue(ran, f"kernel did not run: {msg}")
        self.assertEqual(got.shape, ref.shape, msg)
        rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        self.assertLess(float(rel), 1e-2, msg)
        if tokens >= 3:
            np.testing.assert_array_equal(got[-1], np.zeros(h, np.float32))

    def test_matches_gmm_path(self):
        for tokens in (2, 8, 32):
            with self.subTest(tokens=tokens):
                self._check(
                    tokens, h=H, n=N, local=LOCAL, num_global=GLOBAL, k=K,
                    offset=LOCAL, seed=tokens,
                )  # fmt: skip

    def test_kimi_k3_shard_shape(self):
        """K=3584 latent, N=768 shard, top-16 of 896 (TP32 / EP8 offsets), with
        a larger activation so SiTU saturates; 8 tokens = one bs1 verify."""
        self._check(
            8, h=K3_H, n=K3_N, local=K3_LOCAL, num_global=K3_GLOBAL, k=K3_K,
            offset=K3_LOCAL * 2, seed=3, x_scale=4.0,
        )  # fmt: skip

    def test_off_keeps_gmm_path(self):
        rng = np.random.default_rng(0)
        ids = np.stack([rng.choice(GLOBAL, K, replace=False) for _ in range(4)])
        wts = np.full((4, K), 1.0 / K, np.float32)
        x = jnp.asarray(rng.standard_normal((4, H)), jnp.bfloat16)
        _, ran = self._run(ids, wts, x, _weights(H, N, LOCAL), LOCAL, GLOBAL, 0)
        self.assertFalse(ran)

    def test_above_cap_keeps_gmm_path(self):
        # 33 tokens exceed FEW_TOKENS_MAX (32) even when the switch allows more.
        rng = np.random.default_rng(1)
        ids = np.stack([rng.choice(GLOBAL, K, replace=False) for _ in range(33)])
        wts = np.full((33, K), 1.0 / K, np.float32)
        x = jnp.asarray(rng.standard_normal((33, H)), jnp.bfloat16)
        _, ran = self._run(ids, wts, x, _weights(H, N, LOCAL), LOCAL, GLOBAL, 64)
        self.assertFalse(ran)


def _weights_nongated_u8(h, n, local, seed=0):
    """Random non-gated packed-MXFP4 weights with 3-D raw uint8 e8m0 scales and
    per-expert RMSNorm weights."""
    keys = jax.random.split(jax.random.PRNGKey(seed), 5)
    u8 = lambda key, shape: jax.random.randint(key, shape, 0, 256, jnp.int32).astype(
        jnp.uint8
    )
    e8 = lambda key, shape: jax.random.randint(key, shape, 118, 123, jnp.int32).astype(
        jnp.uint8
    )
    norm_w = (1.0 + 0.1 * jax.random.normal(keys[4], (local, h), jnp.float32)).astype(
        jnp.float32
    )
    return dict(
        w1=u8(keys[0], (local, h // 2, n)),
        w2=u8(keys[1], (local, n // 2, h)),
        w1_scale=e8(keys[2], (local, h // 32, n)),
        w2_scale=e8(keys[3], (local, n // 32, h)),
        post_expert_rms_norm_weight=norm_w,
    )


@unittest.skipUnless(_HAS_TPU, "requires a TPU backend")
class TestFewTokenMoeNongated(CustomTestCase):
    """Non-gated relu2 + per-expert RMSNorm + 3-D uint8 e8m0 few-token kernel
    (Ergo) vs the gmm_v2 + _apply_post_expert_rms_norm path."""

    # K=2048, N=2048 -> tn=1024 (32-sublane aligned for 3D u8) and num_tiles=2,
    # exercising multi-tile exp_acc_ref accumulation before per-expert RMSNorm.
    H_NG, N_NG, LOCAL_NG, GLOBAL_NG, K_NG = 2048, 2048, 8, 32, 8

    def _run(self, ids, wts, x, weights, offset, num_global, max_tokens):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.moe.pallas import single_token_moe
        from sglang_tpu.moe.pallas.fused_moe_op import _fused_moe_jax

        def moe(x, weights, topk_weights, topk_ids):
            return _fused_moe_jax(
                hidden_states=x,
                w1=weights["w1"],
                w2=weights["w2"],
                w1_scale=weights["w1_scale"],
                w2_scale=weights["w2_scale"],
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                w1_bias=None,
                w2_bias=None,
                topk=ids.shape[1],
                activation_name="relu2",
                global_num_experts=num_global,
                expert_group_offset=offset,
                permute_dense_threshold=512,
                post_expert_rms_norm_weight=weights["post_expert_rms_norm_weight"],
                post_expert_rms_norm_eps=1e-12,
            )

        with (
            tpu_envs.SGLANG_TPU_FEW_TOKEN_MOE_MAX_TOKENS.override(max_tokens),
            mock.patch.object(
                single_token_moe,
                "few_token_moe_nongated",
                wraps=single_token_moe.few_token_moe_nongated,
            ) as spy,
            mock.patch.object(single_token_moe, "validated", lambda *a: True),
        ):
            out = jax.jit(moe)(
                x,
                weights,
                jnp.asarray(wts, jnp.bfloat16),
                jnp.asarray(ids, jnp.int32),
            )
        return np.asarray(out.astype(jnp.float32)), spy.called

    def _check_matches_gmm_path_with_offset_and_padding(self, tokens: int):
        weights = _weights_nongated_u8(self.H_NG, self.N_NG, self.LOCAL_NG, seed=7)
        rng = np.random.default_rng(100 + tokens)
        ids = np.stack(
            [
                rng.choice(self.GLOBAL_NG, self.K_NG, replace=False)
                for _ in range(tokens)
            ]
        )
        if tokens >= 3:
            # Share a local expert across rows 0 and 1, and drop the last row (-1).
            ids[0, 0] = self.LOCAL_NG + 1
            ids[1, 0] = self.LOCAL_NG + 1
            ids[-1, :] = -1
        wts = rng.random((tokens, self.K_NG)).astype(np.float32)
        wts /= wts.sum(axis=-1, keepdims=True)
        x = jnp.asarray(rng.standard_normal((tokens, self.H_NG)) * 0.5, jnp.bfloat16)
        ref, ran_ref = self._run(ids, wts, x, weights, self.LOCAL_NG, self.GLOBAL_NG, 0)
        got, ran_got = self._run(
            ids, wts, x, weights, self.LOCAL_NG, self.GLOBAL_NG, 32
        )
        self.assertFalse(ran_ref)
        self.assertTrue(ran_got)
        np.testing.assert_allclose(got, ref, rtol=3e-2, atol=3e-2)
        if tokens >= 3:
            np.testing.assert_array_equal(got[-1], np.zeros(self.H_NG, np.float32))

    def test_matches_gmm_path_tokens_1(self):
        self._check_matches_gmm_path_with_offset_and_padding(1)

    def test_matches_gmm_path_tokens_9(self):
        self._check_matches_gmm_path_with_offset_and_padding(9)

    def test_matches_gmm_path_tokens_16(self):
        self._check_matches_gmm_path_with_offset_and_padding(16)

    def test_matches_gmm_path_tokens_32(self):
        self._check_matches_gmm_path_with_offset_and_padding(32)

    def test_zero_local_hits_returns_exact_zeros(self):
        weights = _weights_nongated_u8(self.H_NG, self.N_NG, self.LOCAL_NG, seed=9)
        tokens = 9
        # All routed experts lie outside [offset, offset + LOCAL_NG) = [8, 16).
        ids = np.tile(np.arange(self.K_NG, dtype=np.int32), (tokens, 1))
        wts = np.full((tokens, self.K_NG), 1.0 / self.K_NG, np.float32)
        x = jnp.ones((tokens, self.H_NG), jnp.bfloat16)
        got, ran = self._run(ids, wts, x, weights, self.LOCAL_NG, self.GLOBAL_NG, 32)
        self.assertTrue(ran)
        np.testing.assert_array_equal(got, np.zeros((tokens, self.H_NG), np.float32))

    def test_ergo_validated_hit_and_kimi_miss(self):
        from sglang_tpu.moe.pallas import single_token_moe

        self.assertTrue(single_token_moe.validated(8192, 4096, 256, 8, "relu2"))
        self.assertFalse(single_token_moe.validated(3584, 3072, 896, 16, "relu2"))
        self.assertTrue(
            single_token_moe.eligible_nongated(
                jax.ShapeDtypeStruct((9, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((32, 4096, 4096), jnp.uint8),
                jax.ShapeDtypeStruct((32, 2048, 8192), jnp.uint8),
                jax.ShapeDtypeStruct((32, 256, 4096), jnp.uint8),
                jax.ShapeDtypeStruct((32, 128, 8192), jnp.uint8),
                None,
                None,
                None,
                None,
                jax.ShapeDtypeStruct((32, 8192), jnp.float32),
            )
        )

    def test_nongated_non_multiple_of_8_experts_2d_norm_pad(self):
        """2-D norm_w (8, H) block DMA pads cleanly when num_experts % 8 != 0."""
        local_e, global_e, tokens = 6, 24, 9
        weights = _weights_nongated_u8(self.H_NG, self.N_NG, local_e, seed=11)
        rng = np.random.default_rng(111)
        ids = np.stack(
            [rng.choice(global_e, self.K_NG, replace=False) for _ in range(tokens)]
        )
        ids[0, 0] = local_e + 5  # last local expert (idx 5, pads to 8)
        wts = rng.random((tokens, self.K_NG)).astype(np.float32)
        wts /= wts.sum(axis=-1, keepdims=True)
        x = jnp.asarray(rng.standard_normal((tokens, self.H_NG)) * 0.5, jnp.bfloat16)
        ref, ran_ref = self._run(ids, wts, x, weights, local_e, global_e, 0)
        got, ran_got = self._run(ids, wts, x, weights, local_e, global_e, 16)
        self.assertFalse(ran_ref)
        self.assertTrue(ran_got)
        np.testing.assert_allclose(got, ref, rtol=3e-2, atol=3e-2)


if __name__ == "__main__":
    unittest.main()
