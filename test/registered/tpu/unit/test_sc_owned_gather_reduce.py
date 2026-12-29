"""EP-route MoE kernels: bit-equality checks.

* ``sparse_core.owned_gather_reduce`` (bf16 out) equals ``ragged_gather_reduce_v2`` with
  ``valid = sorted_pos < num_owned`` and its masked cast, bit for bit: EP counting-route
  metadata, NaN in every row of ``x`` past ``num_owned`` (never read), zero / f32 / bf16
  weights, dropped (-1) slots, no / all slots owned, several tile shapes.
* ``sparse_core.row_gather_ragged(x, idx, end)[:end] == x[idx[:end]]``.
* ``_fused_moe_jax`` on the EP counting route: the owned combine and the ragged prequant
  dispatch each equal the PR route (both off), and the kernels show up in the HLO
  (ragged_gather_reduce_v2 now through pl.kernel: no aliased lax.empty output).

    SGLANG_PLATFORM=tpu SGLANG_TPU_FP8_MOE_FP32_SCALES=1 python \\
      test/registered/tpu/unit/test_sc_owned_gather_reduce.py
"""

from __future__ import annotations

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=240, suite="stage-a-test-tpu-unit", chips=1)

import functools
import unittest

try:
    import jax
    import jax.numpy as jnp
    import numpy as np

    _HAS_JAX = True
except Exception:  # pragma: no cover
    _HAS_JAX = False


def _has_tpu_via_jax() -> bool:
    if not _HAS_JAX:
        return False
    try:
        return any(getattr(d, "platform", "") == "tpu" for d in jax.devices())
    except Exception:
        return False


_SKIP_REASON = "Requires JAX with a TPU backend visible to jax.devices()"


def _bits_equal(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view = {2: np.uint16, 4: np.uint32, 1: np.uint8}[a.dtype.itemsize]
    return bool((a.view(view) == b.view(view)).all())


def _route(key, tokens, topk, n_glob, n_loc, offset):
    from sglang_tpu.moe.pallas.fused_moe_op import _ep_counting_route

    g = jax.random.gumbel(key, (tokens, n_glob))
    ids = jax.lax.top_k(g, topk)[1].astype(jnp.int32)
    ids = ids.at[::13].set(-1)  # dropped (padding) slots
    route = jax.jit(
        functools.partial(
            _ep_counting_route,
            topk=topk,
            num_experts=n_loc,
            expert_group_offset=offset,
        )
    )(ids.reshape(-1))
    return route.sorted_pos, route.num_owned


@unittest.skipUnless(_has_tpu_via_jax(), _SKIP_REASON)
class TestOwnedGatherReduce(unittest.TestCase):
    def _check(
        self,
        tokens,
        h,
        n_glob,
        n_loc,
        offset,
        w_dtype,
        seed,
        tiles=(64, 512),
        num_owned_override=None,
        streams=1,
    ):
        from sglang_tpu.moe.pallas.sparse_core.owned_gather_reduce import (
            owned_gather_reduce,
            supported,
        )
        from sglang_tpu.moe.pallas.sparse_core.ragged_gather_reduce_v2 import (
            ragged_gather_reduce,
        )

        topk = 8
        n = tokens * topk
        kr, kx, kw = jax.random.split(jax.random.PRNGKey(seed), 3)
        pos, num_owned = _route(kr, tokens, topk, n_glob, n_loc, offset)
        if (
            num_owned_override is not None
        ):  # override the owned prefix (0: nothing owned)
            num_owned = jnp.asarray(num_owned_override, jnp.int32)
        x = (jax.random.normal(kx, (n, h)) * 3).astype(jnp.bfloat16)
        x = jnp.where(jnp.arange(n)[:, None] < num_owned, x, jnp.nan).astype(
            jnp.bfloat16
        )
        w = jax.nn.softmax(jax.random.normal(kw, (tokens, topk)), -1)
        w = w.at[::5, 3].set(0.0).astype(w_dtype)
        tb, cc = tiles
        x_sds = jax.ShapeDtypeStruct(x.shape, x.dtype)
        self.assertTrue(supported(x_sds, topk, tb, cc))
        got = jax.jit(
            functools.partial(
                owned_gather_reduce,
                topk=topk,
                block_tokens=tb,
                col_chunk=cc,
                streams=streams,
            )
        )(x, pos, w, num_owned)
        want = jax.jit(ragged_gather_reduce, static_argnames="reduce_group_size")(
            x, pos, w.reshape(-1), pos < num_owned, reduce_group_size=topk
        )
        self.assertEqual(got.dtype, jnp.bfloat16)
        self.assertFalse(bool(jnp.isnan(got.astype(jnp.float32)).any()))
        self.assertTrue(_bits_equal(got, want))

    def test_glm_shapes(self):
        for n_loc, offset in ((128, 128), (64, 64), (32, 96), (16, 240)):
            with self.subTest(n_loc=n_loc, offset=offset):
                self._check(8192, 6144, 256, n_loc, offset, jnp.bfloat16, seed=n_loc)

    def test_tiles(self):
        for tiles in ((32, 1024), (128, 256), (16, 1024)):
            with self.subTest(tiles=tiles):
                self._check(2048, 6144, 256, 32, 32, jnp.bfloat16, seed=1, tiles=tiles)
        for streams in (2,):  # two 16-row gathers per step
            with self.subTest(streams=streams):
                self._check(
                    2048, 6144, 256, 32, 32, jnp.bfloat16, seed=1, streams=streams
                )
                self._check(
                    2048,
                    6144,
                    256,
                    16,
                    0,
                    jnp.bfloat16,
                    seed=8,
                    streams=streams,
                    num_owned_override=0,
                )

    def test_other_shapes(self):
        # DeepSeek-style hidden 7168; f32 weights; small hidden; 256-expert window 0.
        self._check(2048, 7168, 256, 16, 0, jnp.float32, seed=2, tiles=(64, 512))
        self._check(4096, 1024, 128, 32, 0, jnp.bfloat16, seed=3, tiles=(64, 512))
        self._check(
            64 * 40, 6144, 256, 64, 192, jnp.bfloat16, seed=4
        )  # 40 blocks on 32 subcores

    def test_edges(self):
        self._check(
            2048, 6144, 256, 32, 0, jnp.bfloat16, seed=5, num_owned_override=0
        )  # nothing owned
        self._check(
            2048, 6144, 256, 256, 0, jnp.bfloat16, seed=6
        )  # every live slot owned


@unittest.skipUnless(_has_tpu_via_jax(), _SKIP_REASON)
class TestRowGatherRagged(unittest.TestCase):
    def test_prefix_matches_take(self):
        from sglang_tpu.moe.pallas.sparse_core.row_gather import row_gather_ragged

        key = jax.random.PRNGKey(0)
        for rows, width, n, end in [
            (8192, 1536, 65536, 16378),
            (8192, 128, 65536, 4130),
            (8192, 1536, 65536, 0),
            (8192, 1536, 65536, 65536),
            (1000, 384, 3000, 1234),
        ]:
            with self.subTest(rows=rows, width=width, n=n, end=end):
                k1, k2, key = jax.random.split(key, 3)
                x = jax.random.bits(k1, (rows, width), jnp.uint32)
                idx = jax.random.randint(k2, (n,), 0, rows, jnp.int32)
                got = jax.jit(row_gather_ragged)(x, idx, jnp.asarray([end], jnp.int32))
                self.assertEqual(got.shape, (n, width))
                self.assertTrue(_bits_equal(got[:end], x[idx[:end]]))


@unittest.skipUnless(_has_tpu_via_jax(), _SKIP_REASON)
class TestFusedMoeEpRoute(unittest.TestCase):
    N_GLOB, N_LOC, OFFSET, H, TWO_N, TOPK = 64, 16, 32, 1024, 512, 8

    def _run(self, min_rows, owned, x, w1, s1, w2, s2, wts, ids):
        from sglang_tpu.envs import envs
        from sglang_tpu.moe.pallas.fused_moe_op import _fused_moe_jax

        body = functools.partial(
            _fused_moe_jax,
            topk=self.TOPK,
            activation_name="silu",
            global_num_experts=self.N_GLOB,
            expert_group_offset=self.OFFSET,
            use_sc_gather=1,
            permute_dense_threshold=0,
        )

        def moe(x_, w1_, w2_, wt_, id_, s1_, s2_):
            return body(x_, w1_, w2_, wt_, id_, s1_, s2_, None, None)

        # Flags are read while tracing: one function per flag pair, kept alive.
        moe.__name__ = f"moe_ep_{min_rows}_{owned}".replace(".", "_")
        fn = jax.jit(moe)
        self._keep_alive.append(fn)
        with (
            envs.SGLANG_TPU_ENABLE_MOE_PREQUANT_DISPATCH.override(True),
            envs.SGLANG_TPU_FUSED_MOE_EP_PREQUANT_MIN_ROWS_PER_TOKEN.override(min_rows),
            envs.SGLANG_TPU_FUSED_MOE_EP_OWNED_COMBINE_MIN_ROWS_PER_TOKEN.override(
                0.0 if owned else 1e9
            ),
        ):
            hlo = fn.lower(x, w1, w2, wts, ids, s1, s2).as_text()
            out = fn(x, w1, w2, wts, ids, s1, s2)
        return out, hlo

    def setUp(self):
        self._keep_alive = []

    def test_flags_equal_pr_route(self):
        key = jax.random.PRNGKey(7)
        k1, k2, k3, k4, kr = jax.random.split(key, 5)
        f8 = jnp.float8_e4m3fn
        w1 = (jax.random.normal(k1, (self.N_LOC, self.H, self.TWO_N)) * 0.5).astype(f8)
        s1 = jax.random.uniform(
            k2, (self.N_LOC, 1, 1, self.TWO_N), minval=1e-3, maxval=1e-2
        )
        w2 = (
            jax.random.normal(k3, (self.N_LOC, self.TWO_N // 2, self.H)) * 0.5
        ).astype(f8)
        s2 = jax.random.uniform(
            k4, (self.N_LOC, 1, 1, self.H), minval=1e-3, maxval=1e-2
        )
        for m in (2048, 1000):  # 1000: off the 64-token block (and in v2's TC fallback)
            with self.subTest(m=m):
                kx, ki, kt, kr = jax.random.split(kr, 4)
                x = (jax.random.normal(kx, (m, self.H)) * 3).astype(jnp.bfloat16)
                g = jax.random.gumbel(ki, (m, self.N_GLOB))
                ids = jax.lax.top_k(g, self.TOPK)[1].astype(jnp.int32)
                ids = ids.at[::13].set(-1)
                wts = jax.nn.softmax(jax.random.normal(kt, (m, self.TOPK)), -1)
                wts = wts.at[::5, 3].set(0.0).astype(jnp.bfloat16)
                base, hlo_base = self._run(1e9, False, x, w1, s1, w2, s2, wts, ids)
                comb, hlo_comb = self._run(1e9, True, x, w1, s1, w2, s2, wts, ids)
                pq, hlo_pq = self._run(0.0, False, x, w1, s1, w2, s2, wts, ids)
                both, _ = self._run(0.0, True, x, w1, s1, w2, s2, wts, ids)
                self.assertNotIn("prequantize_lhs_fp8", hlo_base)
                if m % 64 == 0:
                    self.assertIn("sc_ragged_gather_reduce_v2", hlo_base)
                    self.assertIn("sc_owned_gather_reduce", hlo_comb)
                    self.assertNotIn("sc_ragged_gather_reduce_v2", hlo_comb)
                else:
                    # Small enough for ragged_gather_reduce's TensorCore fallback,
                    # and off the 64-token block: neither SC combine runs.
                    self.assertNotIn("sc_owned_gather_reduce", hlo_comb)
                self.assertIn("sc_row_gather_ragged", hlo_pq)
                for name, out in (("comb", comb), ("pq", pq), ("both", both)):
                    self.assertTrue(_bits_equal(out, base), name)


if __name__ == "__main__":
    unittest.main()
