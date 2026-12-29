"""gmm_v2's lhs row gather and weighted row combine, compiled on TPU.

* GMM1 with ``lhs_gather_rows`` on the pre-quantized tokens equals GMM1 on the
  one-hot permuted bf16 rows, bit for bit.
* GMM2 with ``combine_rows`` writes each expert row as the plain kernel does
  (one owned slot per token, weight 1).
* ``_fused_moe_jax`` with SGLANG_TPU_FUSED_MOE_DENSE_ROUTE_IN_GMM on vs off on the
  multi-token dense route: within one bf16 ulp (f32 slot-sum order), tokens with
  no owned slot exactly zero; per case ulp stats are printed.

Shapes are an EP16 rank of a 256-expert top-8 model (16 local experts, hidden
6144, intermediate 2048, fp8 channelwise), as served with attention DP16.
    SGLANG_PLATFORM=tpu SGLANG_TPU_FP8_MOE_FP32_SCALES=1 python \\
      test/registered/tpu/unit/test_gmm_v2_row_gather_combine.py
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=400, suite="stage-a-test-tpu-unit", chips=1)

import importlib
import json
import unittest
from unittest import mock

try:
    import jax
    import jax.numpy as jnp
    import numpy as np

    _HAS_TPU = any(d.platform == "tpu" for d in jax.devices())
except Exception:  # pragma: no cover - non-TPU host
    _HAS_TPU = False

_SKIP = "requires a TPU backend"
H, N, E, G, TOPK = 6144, 2048, 256, 16, 8
OFF = 5 * G  # a middle EP rank's first expert
FLAG = "SGLANG_TPU_FUSED_MOE_DENSE_ROUTE_IN_GMM"
# Above every routed-row count here, so the combine stays the one-hot one.
THRESHOLD = 4096


def _fp8_weights(key, shape):
    @jax.jit
    def make(key):
        w = jax.random.normal(key, shape, jnp.float32) * 0.05
        scale = jnp.max(jnp.abs(w), axis=1, keepdims=True) / 448.0  # [g, 1, n]
        return (w / scale).astype(jnp.float8_e4m3fn), scale[:, None]

    return make(key)


def _bits(x):
    """bf16 sign-magnitude bits as an ordered integer (+0 and -0 both 0)."""
    b = np.asarray(x).view(np.uint16).astype(np.int32)
    return np.where(b & 0x8000, -(b & 0x7FFF), b)


def _routing(m, kind, seed):
    """Global top-8 ids for m tokens and router weights summing to 1."""
    rng = np.random.default_rng(seed)
    local = np.arange(OFF, OFF + G)
    remote = np.setdiff1d(np.arange(E), local)
    rows = []
    for t in range(m):
        if kind == "uniform":
            row = rng.choice(E, TOPK, replace=False)
        elif kind == "local":  # 0..8 local slots per token, across groups
            n_local = int(rng.integers(0, TOPK + 1))
            row = np.concatenate(
                [
                    rng.choice(local, n_local, replace=False),
                    rng.choice(remote, TOPK - n_local, replace=False),
                ]
            )
        elif kind == "hot":  # one group past 128 rows, most groups empty
            first = OFF if t % 4 else OFF + 7
            row = np.concatenate([[first], rng.choice(remote, TOPK - 1, replace=False)])
        elif kind == "none":
            row = rng.choice(remote, TOPK, replace=False)
        else:
            raise ValueError(kind)
        rows.append(rng.permutation(row))
    w = rng.random((m, TOPK)).astype(np.float32)
    return np.stack(rows).astype(np.int32), w / w.sum(-1, keepdims=True)


@unittest.skipUnless(_HAS_TPU, _SKIP)
class TestGmmV2RowGatherCombine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        k1, k2 = jax.random.split(jax.random.PRNGKey(0))
        cls.w1, cls.s1 = _fp8_weights(k1, (G, H, 2 * N))
        cls.w2, cls.s2 = _fp8_weights(k2, (G, N, H))

    def _route(self, ids, w):
        from sglang_tpu.moe.pallas import fused_moe_op

        route_fn = jax.jit(fused_moe_op._dense_rank_route, static_argnums=(2, 3))
        return route_fn(jnp.asarray(ids.reshape(-1)), jnp.asarray(w), G, OFF)

    def _gmm1(self, x, route, gather):
        from sglang_tpu.moe.pallas import gmm_v2 as g

        common = dict(
            rhs=self.w1,
            group_sizes=route.group_sizes,
            rhs_scale=self.s1,
            zero_initialize=False,
            preferred_element_type=jnp.bfloat16,
            fuse_act="silu",
        )
        if not gather:
            one_hot = jax.nn.one_hot(route.sorted_token_ids, x.shape[0], dtype=x.dtype)
            return jax.jit(lambda x: g.gmm_v2(lhs=one_hot @ x, **common))(x)

        def run(x):
            q, s = g.prequantize_lhs_fp8(x)
            return g.gmm_v2(
                lhs=q, lhs_scale=s, lhs_gather_rows=route.sorted_token_ids, **common
            )

        return jax.jit(run)(x)

    def test_gather_matches_one_hot_permute(self):
        for m, kind in ((192, "uniform"), (192, "local"), (256, "hot"), (48, "local")):
            with self.subTest(m=m, kind=kind):
                ids, w = _routing(m, kind, m)
                route = self._route(ids, w)
                x = jax.random.normal(jax.random.PRNGKey(m), (m, H), jnp.bfloat16)
                owned = int(route.num_owned)
                self.assertGreater(owned, 0)
                ref = np.asarray(self._gmm1(x, route, gather=False))[:owned]
                got = np.asarray(self._gmm1(x, route, gather=True))[:owned]
                self.assertGreater(np.abs(ref.astype(np.float32)).max(), 0)
                np.testing.assert_array_equal(_bits(got), _bits(ref))

    def test_combine_rows_are_expert_outputs(self):
        """One owned slot per token (none for every fourth) and weight 1: each
        combined row is that slot's GMM2 row as the plain kernel writes it."""
        from sglang_tpu.moe.pallas import gmm_v2 as g

        m = 192
        rng = np.random.default_rng(1)
        local = np.arange(OFF, OFF + G)
        remote = np.setdiff1d(np.arange(E), local)
        ids = np.stack(
            [
                rng.permutation(
                    np.concatenate(
                        [
                            [local[t % G]] if t % 4 else [],
                            rng.choice(remote, TOPK - bool(t % 4), replace=False),
                        ]
                    )
                )
                for t in range(m)
            ]
        ).astype(np.int32)
        route = self._route(ids, np.ones((m, TOPK), np.float32))
        h = jax.random.normal(jax.random.PRNGKey(2), (m * TOPK, N), jnp.bfloat16)
        common = dict(
            rhs=self.w2,
            group_sizes=route.group_sizes,
            rhs_scale=self.s2,
            preferred_element_type=jnp.bfloat16,
        )
        plain = jax.jit(lambda h: g.gmm_v2(lhs=h, zero_initialize=False, **common))(h)
        combined = jax.jit(
            lambda h: g.gmm_v2(
                lhs=h,
                combine_rows=route.sorted_token_ids,
                combine_weights=jnp.ones((m * TOPK,), jnp.float32),
                combine_num_rows=m,
                **common,
            )
        )(h)
        owned = int(route.num_owned)
        tokens = np.asarray(route.sorted_token_ids)[:owned]
        expected = np.zeros((m, H), np.int32)
        expected[tokens] = _bits(np.asarray(plain)[:owned])
        self.assertEqual(owned, m - m // 4)
        np.testing.assert_array_equal(_bits(combined), expected)

    def _op(self, m, ids, w, *, on, hidden):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.moe.pallas import fused_moe_op

        fn = jax.jit(
            lambda h, w1, w2, s1, s2: fused_moe_op._fused_moe_jax(
                h,
                w1,
                w2,
                jnp.asarray(w, jnp.bfloat16),
                jnp.asarray(ids),
                s1,
                s2,
                None,
                None,
                TOPK,
                "silu",
                global_num_experts=E,
                expert_group_offset=OFF,
                use_sc_gather=1,
                permute_dense_threshold=THRESHOLD,
            )
        )
        gmm_mod = importlib.import_module("sglang_tpu.moe.pallas.gmm_v2")
        with (
            getattr(tpu_envs, FLAG).override(on),
            mock.patch.object(
                gmm_mod, "prequantize_lhs_fp8", wraps=gmm_mod.prequantize_lhs_fp8
            ) as prequant,
            mock.patch.object(
                fused_moe_op,
                "_dense_route_combine",
                wraps=fused_moe_op._dense_route_combine,
            ) as one_hot_combine,
        ):
            out = jax.block_until_ready(fn(hidden, self.w1, self.w2, self.s1, self.s2))
        # The flag picks the path: the in-GMM route replaces the one-hot combine.
        self.assertEqual(prequant.called, on)
        self.assertEqual(one_hot_combine.called, not on)
        return np.asarray(out)

    def test_fused_op_matches_one_hot_path(self):
        cases = (
            (192, "uniform"),  # EP16 verify batch: 1,536 routed rows
            (192, "local"),  # a token's slots in several groups and row tiles
            (48, "uniform"),  # 384 routed rows
            (256, "uniform"),  # 2,048 routed rows, the rank-route cap
            (256, "hot"),  # a 192-row group over two row tiles, 14 empty groups
            (192, "none"),  # no owned row: no grid step runs
            (13, "local"),  # pads to 14 tokens
            (3, "local"),  # pads to 4 tokens
        )
        for m, kind in cases:
            with self.subTest(m=m, kind=kind):
                ids, w = _routing(m, kind, m + 7)
                if m > 4:
                    ids[1] = -1  # a padded token: every slot dropped
                key = jax.random.PRNGKey(m + 3)
                hidden = jax.random.normal(key, (m, H), jnp.float32)
                hidden = hidden.at[1].set(jnp.nan)
                # A live token's non-finite element is zeroed on both paths.
                hidden = hidden.at[m - 1, 7].set(jnp.inf).astype(jnp.bfloat16)
                off = self._op(m, ids, w, on=False, hidden=hidden)
                on = self._op(m, ids, w, on=True, hidden=hidden)
                self.assertTrue(np.all(np.isfinite(on.astype(np.float32))))
                self.assertTrue(np.all(np.isfinite(off.astype(np.float32))))
                owned = ((ids >= OFF) & (ids < OFF + G)).any(axis=1)
                np.testing.assert_array_equal(_bits(on)[~owned], 0)
                np.testing.assert_array_equal(_bits(off)[~owned], 0)
                ulp = np.abs(_bits(on) - _bits(off))
                print(
                    json.dumps(
                        {
                            "m": m,
                            "kind": kind,
                            "tokens_owned": int(owned.sum()),
                            "max_ulp": int(ulp.max()),
                            "mean_ulp": float(ulp.mean()),
                            "frac_diff": float((ulp > 0).mean()),
                        }
                    ),
                    flush=True,
                )
                if kind != "none":
                    self.assertGreater(np.abs(off.astype(np.float32)).max(), 0)
                self.assertLessEqual(int(ulp.max()), 1)


if __name__ == "__main__":
    unittest.main()
