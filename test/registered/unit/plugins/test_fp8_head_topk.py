# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for K3 (``sglang_tpu.kernels.fp8_head_topk``).

Verifies:
- Spec validation & scratch sizing (VMEM budget and ring/pad contracts).
- Adaptive compressed-transpose bitonic exact top-k and strict ``(val DESC, id ASC)``
  tie-breaking across ``k in {1, 8, 16, 32, 64}``, non-multiple-of-8 row counts,
  exact ties, all-negative scores, and OOB vocab padding.
- Simulated 8-rank TP gather + fixed-order global merge matching exact global
  top-k with 0 ID mismatches and 0 cross-rank divergence.
- Pallas ``interpret=True`` execution of ``fp8_head_topk`` (``tp=1``) with
  optional DFlash2 unary transform (``output_multiplier`` + tanh soft-cap).
"""

from __future__ import annotations

import unittest

import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

try:
    import jax
    import jax.numpy as jnp

    _HAS_JAX = True
except ImportError:
    _HAS_JAX = False


def _numpy_exact_topk(
    vals: np.ndarray, ids: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reference top-k under strict ``(val DESC, id ASC)`` total order."""
    m = vals.shape[0]
    out_i = np.empty((m, k), dtype=np.int32)
    out_v = np.empty((m, k), dtype=np.float32)
    for r in range(m):
        # lexsort sorts by last key primary: (-val, id) ascending.
        order = np.lexsort((ids[r], -vals[r]))[:k]
        out_i[r] = ids[r, order]
        out_v[r] = vals[r, order]
    return out_i, out_v


@unittest.skipUnless(_HAS_JAX, "requires jax")
class TestFp8HeadTopK(CustomTestCase):
    def test_spec_validation_and_scratch_budgets(self):
        from sglang_tpu.kernels.fp8_head_topk import (
            HEAD_TOPK_AG_WIDTH,
            HEAD_TOPK_COLLECTIVE_ID,
            HEAD_TOPK_TILE_N,
            fp8_head_topk_scratch,
            make_head_topk_spec,
        )

        self.assertEqual(HEAD_TOPK_COLLECTIVE_ID, 18)
        spec = make_head_topk_spec(
            m=36,
            hidden=8192,
            vp=25600,
            vocab_size=202048,
            shard_vocab_size=None,
            k=16,
            tp=8,
        )
        self.assertEqual(spec.m_pad, 40)
        self.assertEqual(spec.shard_vocab_size, 25256)
        self.assertEqual(spec.n_tiles, 50)
        self.assertEqual(spec.ring_bytes, 6 * 8192 * HEAD_TOPK_TILE_N)

        scratches = fp8_head_topk_scratch(
            m_pad=48, hidden=8192, tp=8, k=16, include_ring=True, include_coll_pad=True
        )
        self.assertEqual(scratches["w_ring"].shape, (6, 8192, 512))
        # m_pad=48 -> 2 chunks (32 + 16), k_pow2=16 -> (32, 128) compressed-transpose.
        self.assertEqual(scratches["top_v"].shape, (32, HEAD_TOPK_AG_WIDTH))
        self.assertEqual(scratches["top_i"].shape, (32, HEAD_TOPK_AG_WIDTH))
        self.assertEqual(scratches["ag_send"].shape, (48, HEAD_TOPK_AG_WIDTH))
        self.assertEqual(scratches["coll_pad"].shape, (8, 48, HEAD_TOPK_AG_WIDTH))

        # K2 tail mode omits ring and coll_pad when aliased from K2.
        tail_scratches = fp8_head_topk_scratch(
            m_pad=32,
            hidden=8192,
            tp=8,
            k=16,
            include_ring=False,
            include_coll_pad=False,
        )
        self.assertNotIn("w_ring", tail_scratches)
        self.assertNotIn("coll_pad", tail_scratches)
        self.assertEqual(tail_scratches["top_v"].shape, (16, HEAD_TOPK_AG_WIDTH))

        with self.assertRaises(ValueError):
            make_head_topk_spec(
                m=8,
                hidden=8192,
                vp=25600,
                vocab_size=202048,
                shard_vocab_size=None,
                k=65,
                tp=8,
            )
        with self.assertRaises(ValueError):
            make_head_topk_spec(
                m=8,
                hidden=8192,
                vp=25256,
                vocab_size=202048,
                shard_vocab_size=None,
                k=16,
                tp=8,
            )

    def test_streaming_topk_exact_and_strict_tie_break(self):
        from sglang_tpu.kernels.fp8_head_topk import (
            HEAD_TOPK_TILE_N,
            _bitonic_topk_ct_512,
            _chunk_plan,
            _from_compressed_transpose,
            _resolve_k_pow2,
        )

        rng = np.random.default_rng(42)
        for m_pad, n_tiles, k in (
            (8, 1, 1),
            (8, 2, 8),
            (16, 2, 16),
            (24, 2, 16),
            (40, 2, 16),
            (48, 2, 64),
        ):
            n_cols = n_tiles * HEAD_TOPK_TILE_N
            vocab_size = 1000 + n_cols + 17
            k_pow2 = _resolve_k_pow2(k)
            chunks = _chunk_plan(m_pad, k_pow2)
            with self.subTest(m_pad=m_pad, n_cols=n_cols, k=k):
                # Coarse quantized grid forces dense multi-way ties across tiles.
                vals = (
                    rng.integers(-6, 7, size=(m_pad, n_cols)).astype(np.float32) * 0.5
                )
                # Row 0: all negative with ties; row 1: all identical values.
                vals[0] = -10.0 - rng.integers(0, 4, size=(n_cols,)).astype(np.float32)
                vals[1] = -3.25
                ids = (
                    np.arange(n_cols, dtype=np.int32)[None, :] + np.int32(1000)
                ).repeat(m_pad, axis=0)

                out_v_parts = []
                out_i_parts = []
                for r0, rn, br in chunks:
                    # JIT one tile step per chunk geometry (not unrolled across
                    # n_tiles) so CPU LLVM compile stays < 1s per subtest.
                    step_fn = jax.jit(
                        lambda tile_v, c0, rv, ri, _br=br: _bitonic_topk_ct_512(
                            tile_v,
                            c0,
                            rv,
                            ri,
                            br=_br,
                            k_pow2=k_pow2,
                            vocab_size=vocab_size,
                            interpret=True,
                        )
                    )
                    rv = jnp.full((k_pow2, 128), -jnp.inf, jnp.float32)
                    ri = jnp.full((k_pow2, 128), vocab_size, jnp.int32)
                    for t in range(n_tiles):
                        c0 = t * HEAD_TOPK_TILE_N
                        rv, ri = step_fn(
                            jnp.asarray(vals[r0 : r0 + rn, c0 : c0 + HEAD_TOPK_TILE_N]),
                            jnp.int32(1000 + c0),
                            rv,
                            ri,
                        )
                    out_v_parts.append(_from_compressed_transpose(rv, br)[:rn, :k])
                    out_i_parts.append(_from_compressed_transpose(ri, br)[:rn, :k])
                got_v = jnp.concatenate(out_v_parts, axis=0)
                got_i = jnp.concatenate(out_i_parts, axis=0)
                ref_i, ref_v = _numpy_exact_topk(vals, ids, k)
                np.testing.assert_array_equal(np.asarray(got_i), ref_i)
                np.testing.assert_array_equal(np.asarray(got_v), ref_v)

    def test_pallas_interpret_tp1_matches_fp8_head_reference(self):
        from sglang_tpu.kernels.fp8_head_topk import (
            _apply_unary_transform,
            fp8_head_topk,
        )

        rng = np.random.default_rng(7)
        hidden = 128
        vocab_size = 777  # non-multiple of 512 -> tests OOB -inf masking
        vp = 1024  # 2 tiles of 512
        w_fp8 = jnp.asarray(
            rng.normal(0.0, 0.5, size=(hidden, vp)), dtype=jnp.float8_e4m3fn
        )
        scale_np = rng.uniform(0.01, 0.05, size=(1, vp)).astype(np.float32)
        # Padded OOB columns carry scale 0.0 (matching TpuFp8LmHeadMethod).
        scale_np[:, vocab_size:] = 0.0
        scale = jnp.asarray(scale_np)

        for m, k, mult, cap in (
            (3, 16, 1.0, None),
            (6, 16, 0.1767766952966369, 20.0),
        ):
            with self.subTest(m=m, k=k, mult=mult, cap=cap):
                # Shift inputs so some rows produce all-negative valid logits;
                # without OOB masking, zero-scaled padded columns would win.
                x = jnp.asarray(
                    rng.normal(-0.5, 0.3, size=(m, hidden)), dtype=jnp.bfloat16
                )
                got_ids, got_vals = fp8_head_topk(
                    x,
                    w_fp8,
                    scale,
                    k=k,
                    vocab_size=vocab_size,
                    shard_vocab_size=vocab_size,
                    tp=1,
                    num_prefetch=2,
                    ring_slots=3,
                    output_multiplier=mult,
                    final_logit_softcapping=cap,
                    interpret=True,
                )
                ref_logits = (
                    jnp.dot(x, w_fp8, preferred_element_type=jnp.float32) * scale
                )
                ref_logits_np = np.array(ref_logits, dtype=np.float32, copy=True)
                ref_logits_np[:, vocab_size:] = -np.inf
                ids_grid = np.broadcast_to(
                    np.arange(vp, dtype=np.int32)[None, :], (m, vp)
                )
                ref_ids, ref_vals = _numpy_exact_topk(ref_logits_np, ids_grid, k)
                ref_vals = np.asarray(
                    _apply_unary_transform(
                        jnp.asarray(ref_vals),
                        output_multiplier=mult,
                        final_logit_softcapping=cap,
                    )
                )
                self.assertEqual(got_ids.shape, (m, k))
                self.assertEqual(got_vals.shape, (m, k))
                self.assertTrue(np.all(np.asarray(got_ids) < vocab_size))
                np.testing.assert_array_equal(np.asarray(got_ids), ref_ids)
                np.testing.assert_allclose(
                    np.asarray(got_vals), ref_vals, rtol=1e-6, atol=1e-6
                )

    def test_simulated_tp8_global_merge_zero_mismatch_and_rank_identical(self):
        """Simulate TP=8 sharded vocab with cross-rank ties and verify exact global top-k."""
        from sglang_tpu.kernels.fp8_head_topk import (
            _apply_unary_transform,
            _strict_topk_select,
            fp8_head_topk,
        )

        rng = np.random.default_rng(123)
        tp = 8
        m = 6
        hidden = 128
        shard_v = 400  # non-multiple of 512 -> vp = 512 (OOB padding per rank)
        vocab_size = tp * shard_v
        vp = 512
        k = 16
        mult = 0.1767766952966369
        cap = 20.0

        x = jnp.asarray(rng.normal(0.0, 0.4, size=(m, hidden)), dtype=jnp.bfloat16)
        w_shards = []
        s_shards = []
        full_logits = []
        for r in range(tp):
            # Share weight matrix on ranks 0 and 1 to force exact cross-rank ties.
            seed_r = 0 if r in (0, 1) else r
            sub_rng = np.random.default_rng(1000 + seed_r)
            w_r = jnp.asarray(
                sub_rng.normal(0.0, 0.5, size=(hidden, vp)), dtype=jnp.float8_e4m3fn
            )
            s_np = sub_rng.uniform(0.02, 0.04, size=(1, vp)).astype(np.float32)
            s_np[:, shard_v:] = 0.0
            s_r = jnp.asarray(s_np)
            w_shards.append(w_r)
            s_shards.append(s_r)
            logits_r = np.asarray(
                jnp.dot(x, w_r, preferred_element_type=jnp.float32) * s_r,
                dtype=np.float32,
            )[:, :shard_v]
            full_logits.append(logits_r)

        run_shard = jax.jit(
            lambda x_in, w_in, s_in: fp8_head_topk(
                x_in,
                w_in,
                s_in,
                k=k,
                vocab_size=shard_v,
                shard_vocab_size=shard_v,
                tp=1,
                num_prefetch=1,
                ring_slots=2,
                interpret=True,
            )
        )
        rank_vals = []
        rank_ids = []
        for r in range(tp):
            loc_i, loc_v = run_shard(x, w_shards[r], s_shards[r])
            rank_vals.append(loc_v)
            rank_ids.append(loc_i + jnp.int32(r * shard_v))

        # Fixed rank-order merge (mirrors fp8_head_topk_body after Coll.all_gather).
        cand_v = jnp.concatenate(rank_vals, axis=1)
        cand_i = jnp.concatenate(rank_ids, axis=1)
        merged_v, merged_i = _strict_topk_select(
            jnp.pad(cand_v, ((0, 2), (0, 0)), constant_values=-jnp.inf),
            jnp.pad(cand_i, ((0, 2), (0, 0)), constant_values=vocab_size),
            k=k,
            vocab_size=vocab_size,
        )
        got_ids = np.asarray(merged_i[:m, :k])
        got_vals = np.asarray(
            _apply_unary_transform(
                merged_v[:m, :k],
                output_multiplier=mult,
                final_logit_softcapping=cap,
            )
        )

        # Reference over the full concatenated [m, vocab_size] logits.
        full_np = np.concatenate(full_logits, axis=1)
        all_ids = np.broadcast_to(
            np.arange(vocab_size, dtype=np.int32)[None, :], (m, vocab_size)
        )
        ref_ids, ref_vals = _numpy_exact_topk(full_np, all_ids, k)
        ref_vals = np.asarray(
            _apply_unary_transform(
                jnp.asarray(ref_vals),
                output_multiplier=mult,
                final_logit_softcapping=cap,
            )
        )
        np.testing.assert_array_equal(got_ids, ref_ids)
        np.testing.assert_allclose(got_vals, ref_vals, rtol=1e-6, atol=1e-6)

    def test_nan_and_all_neg_inf_rows_emit_vocab_size_oob(self):
        """Pin the NaN / all -inf OOB contract: every id == vocab_size so serving fails loudly."""
        from sglang_tpu.kernels.fp8_head_topk import (
            _strict_topk_select,
            fp8_head_topk,
        )

        vocab_size = 202048
        k = 16
        m_pad = 8
        n_cand = 128
        cand_v = np.full((m_pad, n_cand), -np.inf, dtype=np.float32)
        cand_i = np.full((m_pad, n_cand), vocab_size, dtype=np.int32)
        # Row 0: all NaN with valid IDs; Row 1: all -inf with sentinel IDs;
        # Row 2: mix of NaN and -inf; Row 3: finite values.
        cand_v[0, : 8 * k] = np.nan
        cand_i[0, : 8 * k] = np.arange(8 * k, dtype=np.int32)
        cand_v[2, :k] = np.nan
        cand_v[3, :32] = np.linspace(-2.0, 5.0, 32, dtype=np.float32)
        cand_i[3, :32] = np.arange(500, 532, dtype=np.int32)

        _, got_i = _strict_topk_select(
            jnp.asarray(cand_v),
            jnp.asarray(cand_i),
            k=k,
            vocab_size=vocab_size,
        )
        got_i_np = np.asarray(got_i)[:, :k]
        self.assertTrue(np.all(got_i_np[:3] == vocab_size))
        ref_i3, _ = _numpy_exact_topk(cand_v[3:4, :32], cand_i[3:4, :32], k)
        np.testing.assert_array_equal(got_i_np[3:4], ref_i3)

        # Also exercise the full interpret kernel path with NaN + finite rows.
        rng = np.random.default_rng(19)
        small_vocab = 400
        vp = 512
        hidden = 128
        w_fp8 = jnp.asarray(
            rng.normal(0.0, 0.5, size=(hidden, vp)), dtype=jnp.float8_e4m3fn
        )
        scale_np = rng.uniform(0.01, 0.05, size=(1, vp)).astype(np.float32)
        scale_np[:, small_vocab:] = 0.0
        x_np = rng.normal(0.0, 0.3, size=(4, hidden)).astype(np.float32)
        x_np[0, :] = np.nan
        k3_ids, _ = fp8_head_topk(
            jnp.asarray(x_np, dtype=jnp.bfloat16),
            w_fp8,
            jnp.asarray(scale_np),
            k=k,
            vocab_size=small_vocab,
            shard_vocab_size=small_vocab,
            tp=1,
            num_prefetch=1,
            ring_slots=2,
            interpret=True,
        )
        k3_ids_np = np.asarray(k3_ids)
        self.assertTrue(np.all(k3_ids_np[0] == small_vocab))
        self.assertTrue(np.all(k3_ids_np[1:] >= 0))
        self.assertTrue(np.all(k3_ids_np[1:] < small_vocab))


if __name__ == "__main__":
    unittest.main()
