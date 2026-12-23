"""The dense MoE route's token tables against the rank route, compiled on TPU.

* ``_dense_token_route`` equals ``_dense_rank_route`` on the owned rows (token
  ids and f32 weights bit for bit), with the same group sizes and owned count;
  its rows past the owned prefix are zero.
* ``_fused_moe_jax`` with the in-GMM dense route gives the same bits with
  SGLANG_TPU_FUSED_MOE_DENSE_ROUTE_TOKEN_TABLES on and off.

Shapes are an EP16 rank of a 256-expert top-8 model (16 local experts, hidden
6144, intermediate 2048, fp8 channelwise).
    SGLANG_PLATFORM=tpu SGLANG_TPU_FP8_MOE_FP32_SCALES=1 python \\
      test/registered/tpu/unit/test_fused_moe_dense_token_route.py
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=300, suite="stage-a-test-tpu-unit", chips=1)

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
# Above every routed-row count here, so the combine stays the one-hot one.
THRESHOLD = 4096
CASES = (
    (256, "uniform"),  # 2,048 routed rows, the rank-route cap
    (256, "hot"),  # a 192-row group, 14 empty groups
    (192, "local"),  # 0..8 local slots per token
    (192, "none"),  # no owned row
    (48, "uniform"),
    (14, "local"),
    (4, "local"),
)


def _routing(m, kind, seed):
    """Global top-8 ids for m tokens (token 1 padded when m > 4) and weights."""
    rng = np.random.default_rng(seed)
    local = np.arange(OFF, OFF + G)
    remote = np.setdiff1d(np.arange(E), local)
    rows = []
    for t in range(m):
        if kind == "uniform":
            row = rng.choice(E, TOPK, replace=False)
        else:
            if kind == "local":
                picks = rng.choice(local, int(rng.integers(0, TOPK + 1)), replace=False)
            elif kind == "hot":
                picks = [OFF if t % 4 else OFF + 7]
            else:
                picks = []
            rest = rng.choice(remote, TOPK - len(picks), replace=False)
            row = rng.permutation(np.concatenate([picks, rest]))
        rows.append(row)
    ids = np.stack(rows).astype(np.int32)
    if m > 4:
        ids[1] = -1
    w = rng.random((m, TOPK)).astype(np.float32)
    return ids, w / w.sum(-1, keepdims=True)


@unittest.skipUnless(_HAS_TPU, _SKIP)
class TestFusedMoeDenseTokenRoute(unittest.TestCase):
    def test_tables_match_rank_route_on_owned_rows(self):
        from sglang_tpu.moe.pallas import fused_moe_op as op

        def both(ids, w):
            _, ids, w = op._drop_invalid_slots(
                jnp.zeros((ids.shape[0], 1)), ids, w, E, one_hot_permute=False
            )
            rank = op._dense_rank_route(ids.reshape(-1), w, G, OFF)
            return tuple(rank[:4]), tuple(op._dense_token_route(ids, w, G, OFF)[:4])

        for m, kind in CASES:
            with self.subTest(m=m, kind=kind):
                ids, w = _routing(m, kind, m)
                rank, token = jax.jit(both)(jnp.asarray(ids), jnp.asarray(w))
                rank, token = [[np.asarray(a) for a in t] for t in (rank, token)]
                owned = int(rank[3])
                self.assertEqual(owned > 0, kind != "none")
                self.assertEqual(int(token[3]), owned)
                np.testing.assert_array_equal(token[2], rank[2])
                np.testing.assert_array_equal(token[0][:owned], rank[0][:owned])
                np.testing.assert_array_equal(
                    token[1][:owned].view(np.uint32), rank[1][:owned].view(np.uint32)
                )
                self.assertFalse(token[0][owned:].any())
                self.assertFalse(token[1][owned:].any())

    def test_fused_op_bits_unchanged(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.moe.pallas import fused_moe_op as op

        def fp8(key, shape):
            w = jax.random.normal(key, shape, jnp.float32) * 0.05
            scale = jnp.max(jnp.abs(w), axis=1, keepdims=True) / 448.0
            return (w / scale).astype(jnp.float8_e4m3fn), scale[:, None]

        k1, k2 = jax.random.split(jax.random.PRNGKey(0))
        w1, s1 = jax.jit(fp8, static_argnums=1)(k1, (G, H, 2 * N))
        w2, s2 = jax.jit(fp8, static_argnums=1)(k2, (G, N, H))

        def run(hidden, ids, w, *, token_tables):
            fn = jax.jit(
                lambda h, w1, w2, s1, s2: op._fused_moe_jax(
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
            with (
                tpu_envs.SGLANG_TPU_FUSED_MOE_DENSE_ROUTE_IN_GMM.override(True),
                tpu_envs.SGLANG_TPU_FUSED_MOE_DENSE_ROUTE_TOKEN_TABLES.override(
                    token_tables
                ),
                mock.patch.object(
                    op, "_dense_token_route", wraps=op._dense_token_route
                ) as token_route,
            ):
                out = jax.block_until_ready(fn(hidden, w1, w2, s1, s2))
            self.assertEqual(token_route.called, token_tables)
            return np.asarray(out).view(np.uint16)

        for m, kind in ((256, "uniform"), (256, "hot"), (192, "local"), (13, "local")):
            with self.subTest(m=m, kind=kind):
                ids, w = _routing(m, kind, m + 7)
                hidden = jax.random.normal(jax.random.PRNGKey(m), (m, H), jnp.bfloat16)
                ref = run(hidden, ids, w, token_tables=False)
                got = run(hidden, ids, w, token_tables=True)
                self.assertTrue(ref.any())
                np.testing.assert_array_equal(got, ref)


if __name__ == "__main__":
    unittest.main()
