# SPDX-License-Identifier: Apache-2.0
"""The MoE ring kernel must match the gmm_v2 fused-MoE path per (token, expert)
bit for bit, and up to the f32 combine order with real routing weights."""

import contextlib
import sys
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

try:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from sglang_tpu.moe.pallas import moe_ring  # noqa: F401  (needs torch_tpu)

    _HAS_JAX = True
    _HAS_TPU = any(d.platform == "tpu" for d in jax.devices())
except Exception:  # pragma: no cover - host without the TPU stack
    _HAS_JAX = _HAS_TPU = False

register_tpu_ci(est_time=240, suite="stage-a-test-tpu-unit", chips=1)

# 288 tensor-parallel experts of width 256 (one TP8 rank of a 2048-wide expert).
HIDDEN, INTER, EXPERTS, TOPK, LIMIT = 4096, 256, 288, 8, 10.0


def _edge_routings(experts):
    """Routings [6, 4] (six rows: not a whole 8-row vreg) at the edges of the
    dense kernel's weight ring: it copies 3 experts ahead into 5 buffers, and
    starts with token 0's distinct valid experts."""

    def pool(*ids):  # every token picks from ids, token t starting at its t-th
        return [[ids[(t + j) % len(ids)] for j in range(4)] for t in range(6)]

    others = pool(6, 2, 9, 4, 11)
    last = experts - 1
    return {
        "no expert": [[-1] * 4] * 6,
        "1 expert": pool(3),
        "2 experts": pool(3, 8),
        "3 experts": pool(3, 8, 5),  # all copied ahead
        "4 experts": pool(3, 8, 5, 10),
        "5 experts": pool(3, 8, 5, 10, 1),  # one a buffer
        "7 experts": pool(3, 8, 5, 10, 1, 12, 7),  # buffers reused
        "token 0 repeats": [[3, 3, 5, 3]] + others[1:],
        "token 0 has no pair": [[-1] * 4] + others[1:],
        "token 0 partly out of range": [[-1, 7, experts, 2]] + others[1:],
        "token 0 has the last experts": [[last, last - 1, last - 2, 0]] + others[1:],
    }


@unittest.skipUnless(_HAS_JAX, "requires JAX and torch_tpu")
class TestMoeRingRoute(CustomTestCase):
    def test_pairs_are_expert_major_and_complete(self):
        from sglang_tpu.moe.pallas.moe_ring import _route

        rng = np.random.default_rng(0)
        tokens, experts, k = 24, 40, 4
        ids = np.stack([rng.choice(experts, k, replace=False) for _ in range(tokens)])
        ids[3, 1] = ids[3, 2]  # duplicate top-k
        ids[7] = -1  # padding row
        ids[9, 0] = experts  # out of range
        wts = rng.random((tokens, k)).astype(np.float32)
        tile_rows = (2, 4, 8)
        counts, offsets, tok, wt, active, ends = (
            np.asarray(v)
            for v in _route(jnp.asarray(ids), jnp.asarray(wts), experts, tile_rows)
        )
        for e in range(experts):
            want = sorted(
                (t, j) for t in range(tokens) for j in range(k) if ids[t, j] == e
            )
            self.assertEqual(counts[e], len(want))
            got = slice(offsets[e], offsets[e] + counts[e])
            np.testing.assert_array_equal(tok[got], [t for t, _ in want])
            np.testing.assert_array_equal(wt[got], [wts[t, j] for t, j in want])
        # Hit experts by tile size (1-2, 3-4, 5+ pairs here), then by id.
        size = [
            [e for e in range(experts) if lo < counts[e] <= hi]
            for lo, hi in ((0, 2), (2, 4), (4, tokens * k))
        ]
        self.assertTrue(all(size))  # every size is exercised
        np.testing.assert_array_equal(ends, np.cumsum([len(g) for g in size]))
        np.testing.assert_array_equal(active[: ends[-1]], sum(size, []))


@unittest.skipUnless(_HAS_JAX, "requires JAX and torch_tpu")
class TestMoeRingCostModel(CustomTestCase):
    """The trace-time choice between the ring and gmm_v2 (static shapes only)."""

    def test_timed_calls(self):
        from sglang_tpu.moe.pallas.moe_ring import gmm_cost_cycles, ring_cost_cycles

        # (experts, hidden, width, tokens, topk, ring cycles, gmm_v2 cycles): timed
        # calls on one tpu7x TensorCore, routing spread over all experts. The
        # model is not fitted to them; this checks it stays near them.
        timed = (
            (288, 4096, 256, 2, 8, 37200, 88700),
            (288, 4096, 256, 64, 8, 455000, 862800),
            (288, 4096, 256, 256, 8, 627700, 1184500),
            (288, 4096, 256, 16, 16, 310300, 650800),
            (288, 4096, 256, 256, 16, 807200, 1241600),
            (288, 4096, 512, 16, 8, 381400, 546700),
            (288, 4096, 128, 256, 8, 513900, 1076300),
            (128, 2048, 256, 64, 16, 148700, 421800),
            (96, 8192, 128, 8, 8, 100800, 188900),
            (96, 8192, 256, 64, 16, 379100, 647900),
        )
        for experts, hidden, n, tokens, topk, ring, gmm in timed:
            with self.subTest(
                experts=experts, hidden=hidden, n=n, tokens=tokens, topk=topk
            ):
                args = (tokens, topk, experts, hidden, n)
                self.assertAlmostEqual(ring_cost_cycles(*args) / ring, 1, delta=0.15)
                self.assertAlmostEqual(gmm_cost_cycles(*args) / gmm, 1, delta=0.3)

    def test_scales_with_the_model_shape(self):
        from sglang_tpu.moe.pallas.moe_ring import gmm_cost_cycles, ring_cost_cycles

        base = (64, TOPK, EXPERTS, HIDDEN, INTER)
        for cost in (ring_cost_cycles, gmm_cost_cycles):
            with self.subTest(cost=cost.__name__):
                self.assertGreater(
                    cost(64, TOPK, 2 * EXPERTS, HIDDEN, INTER), cost(*base)
                )
                self.assertGreater(
                    cost(64, TOPK, EXPERTS, 2 * HIDDEN, INTER), cost(*base)
                )
                self.assertGreater(
                    cost(64, TOPK, EXPERTS, HIDDEN, 2 * INTER), cost(*base)
                )
                self.assertGreater(
                    cost(64, 2 * TOPK, EXPERTS, HIDDEN, INTER), cost(*base)
                )

    def test_prefers_ring_at_decode_sizes(self):
        from sglang_tpu.moe.pallas.moe_ring import prefers_ring

        for tokens in (1, 2, 8, 32, 64, 128, 256, 512):
            for hidden, n in ((4096, 256), (4096, 512), (4096, 128), (2048, 256)):
                for topk in (8, 16):
                    if tokens * topk > 4096:
                        continue  # beyond the dumped sizes; _route's compare dominates
                    with self.subTest(tokens=tokens, hidden=hidden, n=n, topk=topk):
                        self.assertTrue(prefers_ring(tokens, topk, EXPERTS, hidden, n))

    def test_dense_kernel_by_shape(self):
        from sglang_tpu.moe.pallas.moe_ring import _SLOTS, _dense, _Tpu7xInfo

        # (experts, hidden, width, topk): a token count that runs the dense
        # kernel, and one that does not. Its vector work grows with tokens x
        # hidden, and it hides under the weight copy (hidden x width).
        for shape, dense, rows in (
            ((288, 4096, 256, 8), 96, 97),  # _DENSE_MAX_TOKENS
            ((288, 8192, 128, 8), 32, 64),  # twice the vector work, same copy
            ((288, 4096, 128, 8), 64, 96),  # the same vector work, half the copy
            ((288, 8192, 256, 8), 32, 64),  # its ring does not fit VMEM
            ((16, 4096, 256, 4), 96, 97),  # many rows an expert
        ):
            experts, hidden, n, topk = shape
            for tokens, want in ((dense, True), (rows, False)):
                with self.subTest(shape=shape, tokens=tokens):
                    self.assertIs(
                        _dense(tokens, topk, experts, hidden, n, _SLOTS, _Tpu7xInfo()),
                        want,
                    )

    def test_few_experts_many_tokens_prefers_gmm(self):
        from sglang_tpu.moe.pallas.moe_ring import prefers_ring

        # Every expert gets hundreds of rows: row tiles, not weight bytes, set the
        # cost, and gmm_v2's larger tiles win.
        self.assertFalse(prefers_ring(512, TOPK, 16, HIDDEN, INTER))
        self.assertTrue(prefers_ring(16, TOPK, 16, HIDDEN, INTER))

    def test_expert_parallel_scaling(self):
        from sglang_tpu.moe.pallas.moe_ring import (
            gmm_cost_cycles,
            prefers_ring,
            ring_cost_cycles,
        )

        # EP = 1 default matches explicit global_num_experts == num_experts.
        for cost in (ring_cost_cycles, gmm_cost_cycles):
            self.assertEqual(
                cost(64, TOPK, 72, HIDDEN, INTER),
                cost(64, TOPK, 72, HIDDEN, INTER, global_num_experts=72),
            )
            # Holding local experts fixed, larger global_num_experts (higher EP)
            # means fewer local hits and fewer owned rows, so lower cost.
            self.assertLess(
                cost(64, TOPK, 72, HIDDEN, INTER, global_num_experts=EXPERTS),
                cost(64, TOPK, 72, HIDDEN, INTER),
            )
        # Decode sizes under EP4 still prefer the ring; at T=512 EP8 (4096
        # global pairs, 512 owned), _route's O(pairs^2) compare pushes gmm ahead.
        self.assertTrue(
            prefers_ring(64, TOPK, 72, HIDDEN, INTER, global_num_experts=EXPERTS)
        )
        self.assertFalse(
            prefers_ring(512, TOPK, 36, HIDDEN, INTER, global_num_experts=EXPERTS)
        )


@unittest.skipUnless(_HAS_JAX, "requires JAX and torch_tpu")
class TestMoeRingInterpret(CustomTestCase):
    """The dense kernel in Pallas interpret mode on the host CPU, with the DMA
    race detector, against the gathered-row kernel."""

    def test_weight_ring_edges(self):
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

        from sglang_tpu.moe.pallas.moe_ring import moe_ring

        experts, hidden, n, tokens, topk = 14, 512, 128, 6, 4
        rng = np.random.default_rng(0)
        x = rng.normal(size=(tokens, hidden), scale=3)
        # One pair a row: exact sums, so the two kernels agree bit for bit.
        wts = np.eye(topk, dtype=np.float32)[[0, 3, 1, 2, 3, 0]]
        w1 = rng.normal(size=(experts, hidden, 2 * n), scale=0.5)
        w2 = rng.normal(size=(experts, n, hidden), scale=0.5)
        s1 = rng.uniform(1e-3, 1e-2, (experts, 1, 1, 2 * n))
        s2 = rng.uniform(1e-3, 1e-2, (experts, 1, 1, hidden))
        f8, f32 = jnp.float8_e4m3fn, jnp.float32
        interpreter = sys.modules[pltpu.reset_tpu_interpret_mode_state.__module__]
        self.addCleanup(pltpu.reset_tpu_interpret_mode_state)
        tpu7x = AbstractDevice("TPU7x", 1, "tpu")
        with (
            jax.default_device(jax.devices("cpu")[0]),
            use_abstract_mesh(AbstractMesh((), (), (), abstract_device=tpu7x)),
            pltpu.force_tpu_interpret_mode(
                pltpu.InterpretParams(detect_races=True, vector_clock_size=512)
            ),
        ):
            operands = [
                jnp.asarray(value, dtype)
                for value, dtype in ((w1, f8), (s1, f32), (w2, f8), (s2, f32))
            ]

            def run(ids, dense):
                with mock.patch(
                    "sglang_tpu.moe.pallas.moe_ring._dense", return_value=dense
                ):
                    out = moe_ring(
                        jnp.asarray(x, jnp.bfloat16),
                        jnp.asarray(ids, jnp.int32),
                        jnp.asarray(wts),
                        *operands,
                        LIMIT,
                    )
                return np.asarray(out, np.float32)

            for name, ids in _edge_routings(experts).items():
                with self.subTest(name):
                    # Each copy draws a random virtual clock; fix the draw.
                    np.random.seed(0)
                    pltpu.reset_tpu_interpret_mode_state()
                    got = run(ids, dense=True)
                    self.assertFalse(interpreter.races.races_found)
                    np.testing.assert_array_equal(got, run(ids, dense=False))


@unittest.skipUnless(_HAS_TPU, "requires a JAX TPU backend")
class TestMoeRing(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang_tpu.envs import envs as tpu_envs

        stack = contextlib.ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(
            tpu_envs.SGLANG_TPU_FUSED_MOE_PERMUTE_DENSE_THRESHOLD.override(512)
        )
        keys = iter(jax.random.split(jax.random.PRNGKey(0), 8))
        f8 = jnp.float8_e4m3fn
        cls.w1 = (
            jax.random.normal(next(keys), (EXPERTS, HIDDEN, 2 * INTER)) * 0.5
        ).astype(f8)
        cls.w2 = (jax.random.normal(next(keys), (EXPERTS, INTER, HIDDEN)) * 0.5).astype(
            f8
        )
        cls.s1 = jax.random.uniform(
            next(keys), (EXPERTS, 1, 1, 2 * INTER), minval=1e-3, maxval=1e-2
        )
        cls.s2 = jax.random.uniform(
            next(keys), (EXPERTS, 1, 1, HIDDEN), minval=1e-3, maxval=1e-2
        )

    def routed(self, x, ids, wts):
        """The gmm_v2 path, with both streaming dispatches disabled."""
        from sglang_tpu.moe.pallas.fused_moe_op import _fused_moe_jax

        with (
            mock.patch(
                "sglang_tpu.moe.pallas.moe_stream.maybe_moe_stream", return_value=None
            ),
            mock.patch(
                "sglang_tpu.moe.pallas.moe_ring.maybe_moe_ring", return_value=None
            ),
        ):
            return _fused_moe_jax(
                x,
                self.w1,
                self.w2,
                wts,
                ids,
                self.s1,
                self.s2,
                None,
                None,
                topk=TOPK,
                activation_name=f"silu_and_mul_clamp:{LIMIT}",
                permute_dense_threshold=512,
            )

    def ring(self, x, ids, wts, **kw):
        from sglang_tpu.moe.pallas.moe_ring import moe_ring

        return moe_ring(x, ids, wts, self.w1, self.s1, self.w2, self.s2, LIMIT, **kw)

    def batch(self, tokens, seed, pool=EXPERTS):
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
        x = (jax.random.normal(k1, (tokens, HIDDEN)) * 3).astype(jnp.bfloat16)
        ids = jnp.stack(
            [
                jax.random.permutation(k, pool)[:TOPK]
                for k in jax.random.split(k2, tokens)
            ]
        ).astype(jnp.int32)
        wts = jax.nn.softmax(jax.random.normal(k3, (tokens, TOPK))).astype(jnp.bfloat16)
        return x, ids, wts

    @staticmethod
    def edge_ids(ids):
        ids = ids.at[:, 0].set(5)  # one expert in every row: several row tiles
        ids = ids.at[1, 1].set(ids[1, 2])  # duplicate top-k
        return ids.at[-1].set(-1)  # padding row

    def test_one_hot_weights_bit_identical(self):
        """Exact sums: every routed (token, expert) output equals gmm_v2's."""
        for tokens, seed, pool, kw in (
            (16, 1, EXPERTS, {}),
            (64, 2, EXPERTS, {}),
            (192, 3, EXPERTS, {}),
            (32, 4, 12, {}),  # few experts: every count class, multi-tile experts
            (24, 5, 40, dict(tile_rows=(4, 16), slots=3, w1_chunks=4, w2_chunks=2)),
            (16, 6, 40, dict(tile_rows=(8,), slots=2)),
            # The largest dense call, then the gathered-row kernel with every
            # option changed (up to 96 tokens the dense kernel runs).
            (96, 7, EXPERTS, {}),
            (160, 8, 40, dict(tile_rows=(4, 16), slots=3, w1_chunks=4, w2_chunks=2)),
        ):
            with self.subTest(tokens=tokens, pool=pool, **kw):
                x, ids, _ = self.batch(tokens, seed, pool)
                ids = self.edge_ids(ids)
                hot = jax.random.randint(jax.random.PRNGKey(seed), (tokens,), 0, TOPK)
                wts = jax.nn.one_hot(hot, TOPK, dtype=jnp.bfloat16)
                np.testing.assert_array_equal(
                    np.asarray(self.ring(x, ids, wts, **kw), np.float32),
                    np.asarray(self.routed(x, ids, wts), np.float32),
                )

    def test_weight_ring_edges(self):
        """The dense kernel equals the gathered-row one where few experts are
        hit and whatever token 0, whose copies start first, is routed to."""
        x = self.batch(6, 61)[0]
        wts = jnp.eye(4, dtype=jnp.float32)[jnp.array([0, 3, 1, 2, 3, 0])]
        for name, ids in _edge_routings(EXPERTS).items():
            ids = jnp.asarray(ids, jnp.int32)
            with self.subTest(name):
                out = []
                for dense in (True, False):
                    with mock.patch(
                        "sglang_tpu.moe.pallas.moe_ring._dense", return_value=dense
                    ):
                        out.append(np.asarray(self.ring(x, ids, wts), np.float32))
                np.testing.assert_array_equal(*out)

    def test_routing_weights_match_up_to_combine_order(self):
        for tokens, seed in ((16, 11), (64, 12), (128, 13)):
            with self.subTest(tokens=tokens):
                x, ids, wts = self.batch(tokens, seed)
                ids = self.edge_ids(ids)
                got = np.asarray(self.ring(x, ids, wts), np.float32)
                want = np.asarray(self.routed(x, ids, wts), np.float32)
                # f32 sums in expert vs top-k order: at most one bf16 rounding apart.
                np.testing.assert_allclose(got, want, rtol=2**-7, atol=1e-6)
                np.testing.assert_array_equal(got[-1], 0)

    def test_all_padding(self):
        x, ids, wts = self.batch(16, 21)
        out = self.ring(x, jnp.full_like(ids, -1), wts)
        np.testing.assert_array_equal(np.asarray(out, np.float32), 0)

    def test_rows_without_pairs_stay_zero(self):
        """A row with no valid pair is exactly 0 even where x is inf or nan
        (the dense kernel runs every row through every hit expert), and the
        other rows do not change."""
        for tokens in (16, 128):  # dense kernel, gathered-row kernel
            with self.subTest(tokens=tokens):
                x, ids, wts = self.batch(tokens, 51)
                dead = jnp.zeros((tokens,), bool).at[jnp.array([2, 5, 9])].set(True)
                ids = jnp.where(dead[:, None], -1, ids)
                ids = ids.at[9, 0].set(EXPERTS)  # out of range counts as padding
                bad = x.at[2].set(jnp.inf).at[5].set(jnp.nan).at[9, :7].set(-jnp.inf)
                got = np.asarray(self.ring(bad, ids, wts), np.float32)
                want = np.asarray(self.ring(x, ids, wts), np.float32)
                np.testing.assert_array_equal(got[np.asarray(dead)], 0)
                np.testing.assert_array_equal(got, want)

    def test_dispatch(self):
        from sglang_tpu.moe.pallas.fused_moe_op import _fused_moe_jax

        x, ids, wts = self.batch(32, 31)
        call = dict(
            topk=TOPK,
            activation_name=f"silu_and_mul_clamp:{LIMIT}",
            permute_dense_threshold=512,
        )
        args = (x, self.w1, self.w2, wts, ids, self.s1, self.s2, None, None)
        with mock.patch(
            "sglang_tpu.moe.pallas.moe_ring.moe_ring", wraps=lambda *a, **k: x
        ) as ring:
            # No flag: the kernel takes every call it covers and its model prefers.
            out = _fused_moe_jax(*args, **call)
            self.assertTrue(ring.called)
            self.assertIs(out, x)
            ring.reset_mock()
            with mock.patch(
                "sglang_tpu.moe.pallas.moe_ring.prefers_ring", return_value=False
            ):
                _fused_moe_jax(*args, **call)
            self.assertFalse(ring.called)
            # Expert parallelism dispatches to moe_ring with shifted local ids.
            _fused_moe_jax(
                *args,
                **call,
                global_num_experts=2 * EXPERTS,
                expert_group_offset=EXPERTS,
            )
            self.assertTrue(ring.called)
            np.testing.assert_array_equal(
                np.asarray(ring.call_args.args[1]),
                np.asarray(ids.astype(jnp.int32) - EXPERTS),
            )
            # One token is not the ring's case.
            ring.reset_mock()
            one = (
                x[:1],
                self.w1,
                self.w2,
                wts[:1],
                ids[:1],
                self.s1,
                self.s2,
                None,
                None,
            )
            _fused_moe_jax(*one, **call)
            self.assertFalse(ring.called)

    def test_expert_parallel_matches_gmm(self):
        from sglang_tpu.moe.pallas.fused_moe_op import _fused_moe_jax

        local_experts = EXPERTS // 4
        offset = local_experts
        w1 = self.w1[offset : offset + local_experts]
        w2 = self.w2[offset : offset + local_experts]
        s1 = self.s1[offset : offset + local_experts]
        s2 = self.s2[offset : offset + local_experts]
        x, ids, wts = self.batch(32, 41, pool=EXPERTS)
        common = dict(
            topk=TOPK,
            global_num_experts=EXPERTS,
            activation_name=f"silu_and_mul_clamp:{LIMIT}",
            permute_dense_threshold=512,
        )
        with (
            mock.patch(
                "sglang_tpu.moe.pallas.moe_stream.maybe_moe_stream", return_value=None
            ),
            mock.patch(
                "sglang_tpu.moe.pallas.moe_ring.maybe_moe_ring", return_value=None
            ),
        ):
            want = np.asarray(
                _fused_moe_jax(
                    x,
                    w1,
                    w2,
                    wts,
                    ids,
                    s1,
                    s2,
                    None,
                    None,
                    expert_group_offset=offset,
                    **common,
                ),
                np.float32,
            )
        for label, offset_kw in (
            ("int_offset", dict(expert_group_offset=offset)),
            ("tensor_offset", dict(expert_group_offset_tensor=jnp.int32(offset))),
        ):
            with self.subTest(label=label):
                got = np.asarray(
                    _fused_moe_jax(
                        x,
                        w1,
                        w2,
                        wts,
                        ids,
                        s1,
                        s2,
                        None,
                        None,
                        **offset_kw,
                        **common,
                    ),
                    np.float32,
                )
                np.testing.assert_allclose(got, want, rtol=2**-7, atol=1e-6)
        # All pairs outside this rank's local window produce zeros.
        other_ids = jnp.zeros_like(ids)
        out = np.asarray(
            _fused_moe_jax(
                x,
                w1,
                w2,
                wts,
                other_ids,
                s1,
                s2,
                None,
                None,
                expert_group_offset=offset,
                **common,
            ),
            np.float32,
        )
        np.testing.assert_array_equal(out, 0)

    def test_fit_moe_ring(self):
        from sglang_tpu.moe.pallas.moe_ring import fit_moe_ring

        self.assertTrue(fit_moe_ring(2, HIDDEN, 2 * INTER))
        self.assertTrue(fit_moe_ring(256, HIDDEN, 2 * INTER))
        # The row buffers grow with tokens * hidden until they pass the VMEM limit.
        self.assertFalse(fit_moe_ring(2048, HIDDEN, 2 * INTER))
        # Wider than one quantization block: not gmm_v2's down projection.
        self.assertTrue(fit_moe_ring(16, HIDDEN, 2 * 512))
        self.assertFalse(fit_moe_ring(16, HIDDEN, 2 * 640))
        # One EP8 rank's full-width experts are refused.
        self.assertFalse(fit_moe_ring(16, HIDDEN, 2 * 2048))


if __name__ == "__main__":
    unittest.main()
