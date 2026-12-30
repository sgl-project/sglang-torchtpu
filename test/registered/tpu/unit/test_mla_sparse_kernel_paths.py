# SPDX-License-Identifier: Apache-2.0
"""Sparse MLA kernel paths and options added for long-context GLM LoopLM serving.

* Per-query kernel options. SGLANG_TPU_DSA_FP8_QK_PV quantizes each query row to
  FP8 in VMEM and P to the FP8 range; it is not bit-exact: its relative L2 error
  against float64 stays under FP8_REL_L2 at 64 heads (the token split's window)
  with ragged top-k rows, requests across chunk boundaries and padding (2.7-3.1%
  on Gaussian caches in interpret mode; the BF16 path 0.23%). Fewer heads keep
  BF16. Gather-ahead (chunk i + 1's gather ordered before chunk i's attention)
  must not change a single bit.
* ``sparse_mla_prefill_qblock_tokens(return_lse=True)``: lse as the per-query
  kernel's.
* ``sparse_mla_prefill_fused_tokens(live_pages=...)`` on a context-wide page
  table (720 pages, context 92160): a batch within the live bound takes the
  query-blocked kernel, a longer one the per-query kernel (bit for bit).
* ``sparse_mla_loop_dual_bank_prefill`` (q-block prefix bank) and
  ``sparse_mla_loop_dual_bank_window`` (attention token split, every simulated
  rank's window) vs ``sparse_mla_loop_dual_bank``.
* SGLANG_TPU_DSA_WINDOW_BAND (the window bank as band attention), alone and with
  SGLANG_TPU_DSA_WINDOW_BAND_MERGE (the band kernel merges the prefix bank in), vs
  the per-query window bank in ``sparse_mla_loop_dual_bank``: within REL_TOL, same caches.

* ``absorbed_padded_key_query`` (SGLANG_TPU_DSA_QUERY_PREP_KEY_ROPE) vs the XLA q
  prep and key rope: bit for bit.
* ``absorbed_padded_query`` (SGLANG_TPU_DSA_TOKEN_SPLIT_FUSED_QUERY) vs the XLA q
  prep it replaces (W_UK bmm, rope, concat): bit for bit, zero pad lanes; and
  ``unpack_window_queries`` vs XLA's transpose of the all-to-all's blocks.

* The same kernel with every head on the rank, and the unsharded ops reading its
  padded query (SGLANG_TPU_DSA_PREFILL_FUSED_QUERY_MIN_TOKENS): bit for bit.

* The block-union path (SGLANG_TPU_DSA_PREFILL_BLOCK_UNION_MIN_TOKENS,
  mla_sparse/block_union.py): its SparseCore union lists against numpy, and the
  unsharded plain and dual-bank ops against the per-query path within 2 bf16 ulp
  (same keys per query, another accumulation order); a batch whose blocks span
  two requests falls back and is bit-equal. SGLANG_TPU_DSA_BLOCK_UNION_FP8
  (FP8 QK and PV in its scoring) stays within bounds of float64 and reaches
  both ops; head counts without whole FP8 tiles keep BF16, bit for bit.

* SGLANG_TPU_DSA_HEAD_MAJOR_ATTN: the head-major query kernel, the ops on a
  head-major query (union, band, fallbacks) and mla_vc_quant's head-major latent
  vs the token-major path: bit for bit.

The query-blocked kernel is not bit-exact (summation order, bf16 softmax
weights): outputs within REL_TOL of max|ref|, lse within LSE_TOL. The window
variant runs the same kernels per (token, head): bit for bit.
"""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=280, suite="stage-a-test-tpu-unit", chips=1)

assert "jax" not in sys.modules
os.environ.setdefault("JAX_PLATFORMS", "tpu")

import contextlib
import unittest

from sglang.test.test_utils import CustomTestCase

try:
    import jax
    import jax.numpy as jnp
    import ml_dtypes
    import numpy as np

    _HAS_TPU = any(d.platform == "tpu" for d in jax.devices())
except Exception:  # pragma: no cover - non-TPU host
    _HAS_TPU = False

PAGE = 128
TOPK = 2048
HEADS = 4  # per rank at TP16 (64 heads)
WORLD = 16
WINDOW = 128  # later-cycle own-window rows
SM_SCALE = 192**-0.5
K_SCALE = 0.75
# Observed max_abs / max|ref| <= 5e-3 for the q-block kernel (test_mla_sparse_qblock_tokens).
REL_TOL = 1e-2
LSE_TOL = 2e-2
NUM_SEQS = 4


def _rows_for(rng, positions: int, topk: int) -> np.ndarray:
    """Up to ``topk`` distinct positions below ``positions``, -1 padded."""
    out = np.full(topk, -1, np.int32)
    if positions <= topk:
        out[:positions] = rng.permutation(positions)
        return out
    picked = np.unique(rng.integers(0, positions, size=3 * topk))
    rng.shuffle(picked)
    picked = picked[:topk]
    out[: picked.size] = picked
    return out


def _window_rows(positions: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    """glm_loop_attention.loop_window_rows in numpy: pos, pos-1, .., -1 tail."""
    rows = positions[:, None] - np.arange(window)[None, :]
    return np.where((rows >= 0) & valid[:, None], rows, -1).astype(np.int32)


def _case(requests, num_tokens, *, pages_per_seq, seed, heads=None):
    """One prefill step; ``requests`` = [(prefix, new tokens)]."""
    rng = np.random.default_rng(seed)
    heads, topk = heads or HEADS, TOPK
    num_pages = 1 + sum(-(-(p + q) // PAGE) for p, q in requests) + 4
    cu = np.zeros(NUM_SEQS + 1, np.int32)
    for s, (_, q) in enumerate(requests):
        cu[s + 1] = cu[s] + q
    cu[len(requests) + 1 :] = cu[len(requests)]
    assert cu[-1] <= num_tokens
    kv_lens = np.zeros(NUM_SEQS, np.int32)
    pages = np.zeros((NUM_SEQS, pages_per_seq), np.int32)
    pool, used = 1 + rng.permutation(num_pages - 1), 0
    rows = np.full((num_tokens, topk), -1, np.int32)
    positions = np.zeros(num_tokens, np.int64)
    valid = np.zeros(num_tokens, bool)
    token = 0
    for s, (p, q) in enumerate(requests):
        kv_lens[s] = p + q
        n = -(-(p + q) // PAGE)
        assert n <= pages_per_seq
        pages[s, :n] = pool[used : used + n]
        used += n
        for i in range(q):
            rows[token] = _rows_for(rng, p + i + 1, topk)
            positions[token], valid[token] = p + i, True
            token += 1

    def fp8(*shape):
        return jnp.asarray(rng.normal(size=shape).astype(ml_dtypes.float8_e4m3fn))

    def finite_bytes(*shape):
        # Every slot holds finite FP8 (bytes below 0x70), as freed pages do.
        return jnp.asarray(rng.integers(0, 0x70, shape), jnp.uint8)

    def bf16(*shape):
        return jnp.asarray(rng.normal(size=shape), jnp.bfloat16)

    return dict(
        ql_nope=bf16(num_tokens, heads, 512),
        q_pe=bf16(num_tokens, heads, 64),
        new=(fp8(num_tokens, 512), fp8(num_tokens, 64)),
        cache=(
            finite_bytes(num_pages, PAGE, 4, 128),
            finite_bytes(num_pages, PAGE // 4, 4, 128),
        ),
        prefix_cache=(
            finite_bytes(num_pages, PAGE, 4, 128),
            finite_bytes(num_pages, PAGE // 4, 4, 128),
        ),
        metadata=(
            jnp.asarray(kv_lens),
            jnp.asarray(pages.reshape(-1)),
            jnp.asarray(cu),
        ),
        distribution=jnp.asarray([0, 0, len(requests)], jnp.int32),
        rows=rows,
        window_rows=_window_rows(positions, valid, WINDOW),
        real=int(cu[len(requests)]),
    )


def _f32(x):
    return np.asarray(jnp.asarray(x).astype(jnp.float32))


@unittest.skipUnless(_HAS_TPU, "requires a TPU backend")
class TestLoopPrefill(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang_tpu.attention.pallas import mla_sparse_fused as msf
        from sglang_tpu.attention.pallas import mla_sparse_qblock_tokens as qbt
        from sglang_tpu.attention.pallas.mla_sparse import kernel

        cls.msf, cls.kernel, cls.qbt = msf, kernel, qbt

    def _close(self, out, ref, real, tol=REL_TOL):
        o, r = _f32(out)[:real], _f32(ref)[:real]
        self.assertTrue(np.isfinite(o).all())
        self.assertLessEqual(np.abs(o - r).max() / np.abs(r).max(), tol)

    def test_qblock_lse_matches_per_query(self):
        c = _case([(7000, 900), (0, 100)], 1024, pages_per_seq=72, seed=0)
        kv_lens, pages, cu = c["metadata"]
        rows = jnp.asarray(c["rows"])
        kw = dict(sm_scale=SM_SCALE, k_scale=K_SCALE)
        out, lse = jax.jit(
            lambda *a: self.qbt.sparse_mla_prefill_qblock_tokens(
                *a, return_lse=True, **kw
            )
        )(
            c["ql_nope"].transpose(1, 0, 2),
            c["q_pe"].transpose(1, 0, 2),
            *c["cache"],
            rows,
            kv_lens,
            pages,
            cu,
            c["distribution"],
        )
        ref, ref_lse = jax.jit(
            lambda *a: self.kernel.sparse_ragged_paged_attention(
                *a, return_lse=True, **kw
            )
        )(
            jnp.concatenate([c["ql_nope"], c["q_pe"]], -1),
            *c["cache"],
            rows,
            pages,
            cu,
            c["distribution"],
        )
        real = c["real"]
        self._close(out.transpose(1, 0, 2), ref[..., :512], real)
        dl = np.abs(_f32(lse.T)[:real] - _f32(ref_lse)[:real]).max()
        self.assertLessEqual(dl, LSE_TOL)
        # Padding tokens: the per-query kernel's no-key floor.
        self.assertTrue((_f32(lse)[:, real:] == np.finfo(np.float32).min).all())

    def _fused_tokens(self, c, live_pages):
        kw = dict(sm_scale=SM_SCALE, k_scale=K_SCALE)
        args = (*c["new"], *c["cache"], *c["metadata"], c["distribution"])
        rows = jnp.asarray(c["rows"])
        ref, ref_n, ref_r = jax.jit(
            lambda *a: self.msf.sparse_mla_attention_fused(*a, **kw)
        )(c["ql_nope"], c["q_pe"], *args, rows)
        out, out_n, out_r = jax.jit(
            lambda *a: self.msf.sparse_mla_prefill_fused_tokens(
                *a, live_pages=live_pages, **kw
            )
        )(c["ql_nope"].transpose(1, 0, 2), c["q_pe"].transpose(1, 0, 2), *args, rows)
        self.assertTrue(bool(jnp.all(ref_n == out_n)) and bool(jnp.all(ref_r == out_r)))
        return out.transpose(1, 0, 2), ref

    def test_live_bound_past_32k(self):
        # Context 92160: 720 pages per request, past the static 256-page cut.
        within = _case([(20000, 1000), (0, 24)], 1024, pages_per_seq=720, seed=1)
        out, ref = self._fused_tokens(within, live_pages=256)
        self._close(out, ref, within["real"])
        self.assertFalse(
            np.array_equal(_f32(out)[: within["real"]], _f32(ref)[: within["real"]])
        )  # took the q-block kernel
        beyond = _case([(60000, 1024)], 1024, pages_per_seq=720, seed=2)
        out, ref = self._fused_tokens(beyond, live_pages=256)
        np.testing.assert_array_equal(
            _f32(out)[: beyond["real"]], _f32(ref)[: beyond["real"]]
        )

    def _dual_bank(self, c, fn, **extra):
        kv_lens, pages, cu = c["metadata"]
        kw = dict(sm_scale=SM_SCALE, k_scale=K_SCALE, **extra)
        return jax.jit(lambda *a: fn(*a, **kw))(
            c["ql_nope"],
            c["q_pe"],
            *c["new"],
            *c["cache"],
            *c["prefix_cache"],
            kv_lens,
            pages,
            cu,
            c["distribution"],
            jnp.asarray(c["rows"]),
            jnp.asarray(c["window_rows"]),
        )

    def test_dual_bank_prefill(self):
        msf = self.msf
        for requests, pps, live, seed in (
            ([(5000, 900), (77, 1), (0, 120)], 72, 0, 3),  # static q-block
            ([(20000, 1000), (0, 24)], 720, 256, 4),  # live bound
        ):
            c = _case(requests, 1024, pages_per_seq=pps, seed=seed)
            ref, ref_n, ref_r = self._dual_bank(c, msf.sparse_mla_loop_dual_bank)
            out, out_n, out_r = self._dual_bank(
                c, msf.sparse_mla_loop_dual_bank_prefill, live_pages=live
            )
            with self.subTest(pages_per_seq=pps):
                self.assertTrue(
                    bool(jnp.all(ref_n == out_n)) and bool(jnp.all(ref_r == out_r))
                )
                self._close(out, ref, c["real"])

    def test_window_band(self):
        from sglang_tpu.envs import envs

        msf = self.msf
        for requests, heads, seed in (
            ([(5000, 900), (77, 1), (0, 120)], HEADS, 3),
            ([(300, 1000), (0, 24)], 64, 5),
        ):
            c = _case(requests, 1024, pages_per_seq=72, seed=seed, heads=heads)
            ref, ref_n, ref_r = self._dual_bank(c, msf.sparse_mla_loop_dual_bank)
            for merge in (False, True):
                with (
                    envs.SGLANG_TPU_DSA_WINDOW_BAND.override(True),
                    envs.SGLANG_TPU_DSA_WINDOW_BAND_MERGE.override(merge),
                ):
                    out, out_n, out_r = self._dual_bank(
                        c, msf.sparse_mla_loop_dual_bank
                    )
                with self.subTest(heads=heads, merge=merge):
                    self.assertTrue(
                        bool(jnp.all(ref_n == out_n)) and bool(jnp.all(ref_r == out_r))
                    )
                    self._close(out, ref, c["real"])

    def test_dual_bank_window_split(self):
        msf = self.msf
        num_tokens = 1024
        rows = -(-num_tokens // WORLD)
        rows = -(-rows // 8) * 8
        padded = WORLD * rows
        c = _case(
            [(9000, 700), (0, 300), (40, 3)],
            num_tokens,
            pages_per_seq=80,
            seed=5,
            heads=WORLD * HEADS,
        )
        kv_lens, pages, cu = c["metadata"]
        kw = dict(sm_scale=SM_SCALE, k_scale=K_SCALE)
        real = c["real"]
        unsplit = []
        for r in range(WORLD):  # each rank unsplit: every token, its heads
            heads = slice(r * HEADS, (r + 1) * HEADS)
            out, ref_n, ref_r = jax.jit(
                lambda *a: msf.sparse_mla_loop_dual_bank(*a, **kw)
            )(
                c["ql_nope"][:, heads],
                c["q_pe"][:, heads],
                *c["new"],
                *c["cache"],
                *c["prefix_cache"],
                kv_lens,
                pages,
                cu,
                c["distribution"],
                jnp.asarray(c["rows"]),
                jnp.asarray(c["window_rows"]),
            )
            unsplit.append(_f32(out)[:real])
        pad = ((0, padded - num_tokens), (0, 0))
        prefix_rows = np.pad(c["rows"], pad, constant_values=-1)
        window_rows = np.pad(c["window_rows"], pad, constant_values=-1)
        q_pad = ((0, padded - num_tokens), (0, 0), (0, 0))
        ql, qpe = jnp.pad(c["ql_nope"], q_pad), jnp.pad(c["q_pe"], q_pad)
        split = []
        for w in range(WORLD):  # the token split: one window, every head
            win = slice(w * rows, (w + 1) * rows)
            out, out_n, out_r = jax.jit(
                lambda *a: msf.sparse_mla_loop_dual_bank_window(*a, **kw)
            )(
                ql[win],
                qpe[win],
                *c["new"],
                *c["cache"],
                *c["prefix_cache"],
                kv_lens,
                pages,
                cu,
                jnp.clip(cu - w * rows, 0, rows),
                c["distribution"],
                jnp.asarray(prefix_rows[win]),
                jnp.asarray(window_rows[win]),
            )
            self.assertTrue(
                bool(jnp.all(ref_n == out_n)) and bool(jnp.all(ref_r == out_r))
            )
            split.append(_f32(out))
        split = np.concatenate(split)[:real]
        for r in range(WORLD):
            with self.subTest(rank=r):
                self.assertTrue(np.isfinite(unsplit[r]).all())
                np.testing.assert_array_equal(
                    split[:, r * HEADS : (r + 1) * HEADS], unsplit[r]
                )


# Per-query kernel option cases: 64 heads, the token split's window.
OPT_HEADS = 64
OPT_SM_SCALE = 256**-0.5
OPT_K_SCALE = 0.6
# Relative L2 error bound of the FP8 path: FP8's 3 mantissa bits on P alone give ~3%.
FP8_REL_L2 = 0.04


def make_case(requests, num_tokens, seed, heads=OPT_HEADS):
    """One prefill step: ``requests`` = [(prefix, new tokens)]; caches hold finite FP8."""
    rng = np.random.default_rng(seed)
    num_seqs = 4
    pages_per_seq = max(-(-(p + q) // PAGE) for p, q in requests) + 1
    num_pages = 1 + sum(-(-(p + q) // PAGE) for p, q in requests) + 4
    cu = np.zeros(num_seqs + 1, np.int32)
    for s, (_, q) in enumerate(requests):
        cu[s + 1] = cu[s] + q
    cu[len(requests) + 1 :] = cu[len(requests)]
    pages = np.zeros((num_seqs, pages_per_seq), np.int32)
    pool, used = 1 + rng.permutation(num_pages - 1), 0
    rows = np.full((num_tokens, TOPK), -1, np.int32)
    token = 0
    for s, (p, q) in enumerate(requests):
        n = -(-(p + q) // PAGE)
        pages[s, :n] = pool[used : used + n]
        used += n
        for i in range(q):
            m = min(TOPK, p + i + 1)
            rows[token, :m] = rng.choice(p + i + 1, size=m, replace=False)
            token += 1
    nope = rng.normal(size=(num_pages, PAGE, 512)).astype(ml_dtypes.float8_e4m3fn)
    rope = np.zeros((num_pages, PAGE, 128), ml_dtypes.float8_e4m3fn)
    rope[..., :64] = rng.normal(size=(num_pages, PAGE, 64))
    q = rng.normal(size=(num_tokens, heads, 576)).astype(ml_dtypes.bfloat16)
    return dict(
        q=q,
        nope=nope,
        rope=rope,
        page_indices=pages.reshape(-1),
        cu_q_lens=cu,
        distribution=np.asarray([0, 0, len(requests)], np.int32),
        rows=rows,
        real=int(cu[len(requests)]),
    )


def kernel_out(c, fp8_qkpv, gather_ahead=False, chunk=64):
    from sglang_tpu.attention.pallas.mla_sparse.kernel import (
        TENSORCORE_CACHE_LAYOUT,
        sparse_ragged_paged_attention,
    )

    num_pages = c["nope"].shape[0]
    nope = c["nope"].view(np.uint8).reshape(num_pages, PAGE, 4, 128)
    rope = c["rope"].view(np.uint8).reshape(num_pages, PAGE // 4, 4, 128)
    out = sparse_ragged_paged_attention(
        jnp.asarray(c["q"]),
        jnp.asarray(nope),
        jnp.asarray(rope),
        jnp.asarray(c["rows"]),
        jnp.asarray(c["page_indices"]),
        jnp.asarray(c["cu_q_lens"]),
        jnp.asarray(c["distribution"]),
        sm_scale=OPT_SM_SCALE,
        k_scale=OPT_K_SCALE,
        cache_layout=TENSORCORE_CACHE_LAYOUT,
        fp8_qkpv=fp8_qkpv,
        gather_ahead=gather_ahead,
        gather_and_attention_chunk_size=chunk,
    )
    return np.asarray(out[: c["real"], :, :512].astype(jnp.float32))


def reference(c):
    """float64 softmax(q k^T) v over each token's rows."""
    pps = c["page_indices"].shape[0] // (c["cu_q_lens"].shape[0] - 1)
    seq = np.searchsorted(c["cu_q_lens"], np.arange(c["real"]), side="right") - 1
    keys = np.concatenate(
        [c["nope"].astype(np.float64), c["rope"][..., :64].astype(np.float64)], -1
    )
    out = np.zeros((c["real"], c["q"].shape[1], 512))
    for t in range(c["real"]):
        pos = c["rows"][t][c["rows"][t] >= 0]
        page = c["page_indices"][seq[t] * pps + pos // PAGE]
        k = keys[page, pos % PAGE] * OPT_K_SCALE
        s = c["q"][t].astype(np.float64) @ k.T * OPT_SM_SCALE
        p = np.exp(s - s.max(-1, keepdims=True))
        out[t] = (p / p.sum(-1, keepdims=True)) @ k[:, :512]
    return out


def rel_l2(a, e):
    return float(np.linalg.norm(a - e) / max(np.linalg.norm(e), 1e-10))


class TestFp8QkPv(CustomTestCase):
    def test_within_bound_of_float64(self):
        # A long prefix (full top-k rows), short rows, chunk-crossing requests, padding.
        c = make_case([(3000, 128), (40, 32), (0, 40), (5, 30)], 256, seed=0)
        ref = reference(c)
        bf16 = kernel_out(c, False)
        fp8 = kernel_out(c, True)
        err16, err8 = rel_l2(bf16, ref), rel_l2(fp8, ref)
        print(f"rel_l2 bf16={err16:.5f} fp8={err8:.5f}")
        self.assertTrue(np.isfinite(fp8).all())
        self.assertLess(err8, FP8_REL_L2)
        self.assertGreater(err8, 0.0)  # the FP8 path actually ran

    def test_fewer_heads_keep_bf16(self):
        c = make_case([(500, 64)], 64, seed=2, heads=4)
        np.testing.assert_array_equal(kernel_out(c, True), kernel_out(c, False))


class TestGatherAhead(CustomTestCase):
    def test_same_bits(self):
        # 4 chunks of 64 with padding in the last: every buffer must meet its own chunk.
        c = make_case([(2500, 150), (60, 80)], 256, seed=3)
        np.testing.assert_array_equal(
            kernel_out(c, False, gather_ahead=True), kernel_out(c, False)
        )


def _xla_query(qb, w_kc, cos_sin, rot):
    """The XLA ops build_padded_query replaces, with the serving program's fusion
    boundaries: W_UK a bf16 batched dot over heads; the rope's +-1 rotation dot on
    the 2-D [T * heads, rope] view materialized, then bf16 mul / add."""
    heads, nope, _ = w_kc.shape
    rope = rot.shape[0]
    t = qb.shape[0]
    q = qb.reshape(t, heads, nope + rope)
    q_nope, q_pe = q[..., :nope], q[..., nope:]
    absorbed = jax.lax.dot_general(
        q_nope.transpose(1, 0, 2), w_kc, (((2,), (1,)), ((0,), (0,)))
    ).transpose(1, 0, 2)
    rotated = (qb.reshape(t * heads, nope + rope)[:, nope:] @ rot).reshape(
        t, heads, rope
    )
    rotated = jax.lax.optimization_barrier(rotated)
    roped = q_pe * cos_sin[:, None, :rope] + rotated * cos_sin[:, None, rope:]
    return jnp.concatenate([absorbed, roped], axis=-1)


@unittest.skipUnless(_HAS_TPU, "needs a TPU")
class TestAbsorbedPaddedQuery(CustomTestCase):
    def test_same_bits_as_xla(self):
        """SGLANG_TPU_DSA_TOKEN_SPLIT_FUSED_QUERY's kernel equals the XLA q prep bit
        for bit, with zero pad lanes: the 8192 bucket, 1024, and 200 (a partial
        last block); GLM per-rank shapes at TP16 (4 heads, 192 + 64 -> 512 + 64)."""
        from sglang_tpu.attention.pallas.mla_sparse.query_prep import (
            absorbed_padded_query,
        )

        rot = np.zeros((64, 64), np.float32)
        i = np.arange(64)
        rot[i[1::2], i[0::2]], rot[i[0::2], i[1::2]] = -1.0, 1.0
        rot = jnp.asarray(rot, jnp.bfloat16)
        for t in (8192, 1024, 200):
            k = jax.random.split(jax.random.PRNGKey(t), 3)
            qb = jax.random.normal(k[0], (t, HEADS * 256)).astype(jnp.bfloat16)
            w_kc = (jax.random.normal(k[1], (HEADS, 192, 512)) * 0.07).astype(
                jnp.bfloat16
            )
            ang = jax.random.uniform(k[2], (t, 32), maxval=6.3)
            cos_sin = jnp.concatenate(
                [jnp.repeat(jnp.cos(ang), 2, -1), jnp.repeat(jnp.sin(ang), 2, -1)], -1
            ).astype(jnp.bfloat16)
            want = jax.jit(_xla_query)(qb, w_kc, cos_sin, rot)
            for head_major in (False, True):
                got = absorbed_padded_query(
                    qb, w_kc, cos_sin, rot, head_major=head_major
                )
                with self.subTest(tokens=t, head_major=head_major):
                    self.assertEqual(got.shape, (t, HEADS, 640))
                    np.testing.assert_array_equal(_f32(got[..., :576]), _f32(want))
                    self.assertFalse(bool(jnp.any(got[..., 576:] != 0)))

    def test_all_heads_same_bits_as_xla(self):
        """SGLANG_TPU_DSA_PREFILL_FUSED_QUERY_MIN_TOKENS: every head on the rank (64,
        attention DP) takes 64-token grid steps; 2048 tokens and 200 (partial block).
        SGLANG_TPU_DSA_QUERY_PREP_HEAD_MAJOR: 4 heads x 2048 tokens a step; 2100
        tokens is a partial token block."""
        from sglang_tpu.attention.pallas.mla_sparse.query_prep import (
            absorbed_padded_query,
        )

        heads = 64
        rot = np.zeros((64, 64), np.float32)
        i = np.arange(64)
        rot[i[1::2], i[0::2]], rot[i[0::2], i[1::2]] = -1.0, 1.0
        rot = jnp.asarray(rot, jnp.bfloat16)
        for t in (2048, 200, 2100):
            k = jax.random.split(jax.random.PRNGKey(t), 3)
            qb = jax.random.normal(k[0], (t, heads * 256)).astype(jnp.bfloat16)
            w_kc = (jax.random.normal(k[1], (heads, 192, 512)) * 0.07).astype(
                jnp.bfloat16
            )
            ang = jax.random.uniform(k[2], (t, 32), maxval=6.3)
            cos_sin = jnp.concatenate(
                [jnp.repeat(jnp.cos(ang), 2, -1), jnp.repeat(jnp.sin(ang), 2, -1)], -1
            ).astype(jnp.bfloat16)
            want = jax.jit(_xla_query)(qb, w_kc, cos_sin, rot)
            for head_major in (False, True):
                got = absorbed_padded_query(
                    qb, w_kc, cos_sin, rot, head_major=head_major
                )
                with self.subTest(tokens=t, head_major=head_major):
                    self.assertEqual(got.shape, (t, heads, 640))
                    np.testing.assert_array_equal(_f32(got[..., :576]), _f32(want))
                    self.assertFalse(bool(jnp.any(got[..., 576:] != 0)))

    def test_key_rope_same_bits_as_xla(self):
        """SGLANG_TPU_DSA_QUERY_PREP_KEY_ROPE: the head-major token-major kernel's
        query and its roped k_pe equal the XLA q prep and the model's key rope
        (``k * cos + (k @ rot) * sin`` in bf16) bit for bit."""
        from sglang_tpu.attention.pallas.mla_sparse.query_prep import (
            absorbed_padded_key_query,
        )

        heads = 64
        rot = np.zeros((64, 64), np.float32)
        i = np.arange(64)
        rot[i[1::2], i[0::2]], rot[i[0::2], i[1::2]] = -1.0, 1.0
        rot = jnp.asarray(rot, jnp.bfloat16)
        for t in (2048, 512):
            k = jax.random.split(jax.random.PRNGKey(t), 4)
            qb = jax.random.normal(k[0], (t, heads * 256)).astype(jnp.bfloat16)
            w_kc = (jax.random.normal(k[1], (heads, 192, 512)) * 0.07).astype(
                jnp.bfloat16
            )
            ang = jax.random.uniform(k[2], (t, 32), maxval=6.3)
            cos_sin = jnp.concatenate(
                [jnp.repeat(jnp.cos(ang), 2, -1), jnp.repeat(jnp.sin(ang), 2, -1)], -1
            ).astype(jnp.bfloat16)
            k_pe = jax.random.normal(k[3], (t, 64)).astype(jnp.bfloat16)
            want = jax.jit(_xla_query)(qb, w_kc, cos_sin, rot)
            k_rot = jax.lax.optimization_barrier(k_pe @ rot)
            want_k = jax.jit(lambda a, b: a * cos_sin[:, :64] + b * cos_sin[:, 64:])(
                k_pe, k_rot
            )
            got, got_k = absorbed_padded_key_query(
                qb, w_kc, cos_sin, rot, k_pe, head_major=True, token_major_out=True
            )
            with self.subTest(tokens=t):
                np.testing.assert_array_equal(_f32(got[..., :576]), _f32(want))
                self.assertFalse(bool(jnp.any(got[..., 576:] != 0)))
                np.testing.assert_array_equal(_f32(got_k), _f32(want_k))

    def test_ops_take_the_padded_query(self):
        """The unsharded ops read a 640-wide ``ql_nope`` as the whole query (``q_pe``
        unread): same output and caches as the two halves, bit for bit."""
        from sglang_tpu.attention.pallas import mla_sparse_fused as msf

        c = _case([(5000, 900), (77, 1), (0, 120)], 1024, pages_per_seq=72, seed=3)
        kv_lens, pages, cu = c["metadata"]
        kw = dict(sm_scale=SM_SCALE, k_scale=K_SCALE)
        padded = jnp.pad(
            jnp.concatenate([c["ql_nope"], c["q_pe"]], -1), ((0, 0), (0, 0), (0, 64))
        )
        rows, window = jnp.asarray(c["rows"]), jnp.asarray(c["window_rows"])
        tail = (kv_lens, pages, cu, c["distribution"], rows)
        # Caches are arguments: the SparseCore gather needs them as HBM buffers.
        dual = jax.jit(lambda *a: msf.sparse_mla_loop_dual_bank(*a, **kw))
        plain = jax.jit(lambda *a: msf.sparse_mla_attention_fused(*a, **kw))
        calls = (
            ("dual_bank", dual, (*c["new"], *c["cache"], *c["prefix_cache"], *tail, window)),
            ("plain", plain, (*c["new"], *c["cache"], *tail)),
        )  # fmt: skip
        for name, fn, rest in calls:
            want = fn(c["ql_nope"], c["q_pe"], *rest)
            got = fn(padded, jnp.zeros_like(c["q_pe"]), *rest)
            with self.subTest(op=name):
                self.assertEqual(got[0].shape, want[0].shape)
                for g, w in zip(got, want):
                    np.testing.assert_array_equal(_f32(g), _f32(w))

    def test_unpack_is_the_head_transpose(self):
        """unpack_window_queries puts source s's heads at s * heads: XLA's transpose
        of the all-to-all's blocks, bit for bit; 16 x 512 rows (TP16, 8192 tokens)
        and 4 sources x 56 rows (8-row blocks)."""
        from sglang_tpu.attention.pallas.mla_sparse.query_prep import (
            unpack_window_queries,
        )

        for world, rows in ((WORLD, 512), (4, 56)):
            x = jax.random.normal(jax.random.PRNGKey(rows), (world, rows, HEADS, 640))
            x = x.astype(jnp.bfloat16)
            want = x.transpose(1, 0, 2, 3).reshape(rows, world * HEADS, 640)
            with self.subTest(world=world, rows=rows):
                np.testing.assert_array_equal(
                    _f32(unpack_window_queries(x)), _f32(want)
                )


@unittest.skipUnless(_HAS_TPU, "needs a TPU")
class TestBlockUnion(CustomTestCase):
    def test_union_lists(self):
        from sglang_tpu.attention.pallas.mla_sparse import block_union as union

        rng = np.random.default_rng(0)
        tokens, topk, positions = 64, 256, 9000
        rows = np.full((tokens, topk), -1, np.int32)
        for t in range(tokens):
            n = int(rng.integers(0, topk + 1))
            rows[t, :n] = rng.choice(positions, n, replace=False)
        rows[16:32] = -1  # a block without picks
        # tile_rows: the rows read in TensorCore tile order.
        for tile_rows in (False, True):
            raw, mem, cnt = union.block_union(
                jnp.asarray(rows), positions=positions, tile_rows=tile_rows
            )
            raw, mem, cnt = np.asarray(raw), np.asarray(mem), np.asarray(cnt)
            for b in range(tokens // union.BLOCK):
                self._check_block(rows, b, raw, mem, cnt, positions, tile_rows)

    def _check_block(self, rows, b, raw, mem, cnt, positions, tile_rows):
        from sglang_tpu.attention.pallas.mla_sparse import block_union as union

        cap = union.UNION_CAP + union.LANES
        blk = rows[b * union.BLOCK : (b + 1) * union.BLOCK]
        picked = np.unique(blk[blk >= 0])
        want = np.zeros(picked.size, np.int64)
        for q in range(union.BLOCK):
            want |= np.isin(picked, blk[q]).astype(np.int64) << q
        with self.subTest(tile_rows=tile_rows, block=b):
            self.assertEqual(int(cnt[b]), picked.size)
            got = raw[b * cap : b * cap + picked.size]
            np.testing.assert_array_equal(got, picked)
            np.testing.assert_array_equal(
                mem[b, : picked.size].astype(np.int64) & 0xFFFF, want
            )
            pad = raw[b * cap + picked.size : b * cap + picked.size + union.PIECE]
            self.assertTrue(np.all((pad >= 0) & (pad < positions)))
            self.assertEqual(np.unique(pad).size, pad.size)

    def test_range_tables_cover_the_blocks(self):
        """_range_tables (SGLANG_TPU_DSA_BLOCK_UNION_SPLIT's scalar-core kernel): ranges
        of consecutive blocks cover every block once, each within its cap and its
        gather slice inside the packed rows, its live steps _pair_tables' over its
        blocks (global block ids, pieces from its slice); an empty range points at
        the next range's first block. Uneven loads, blocks without picks, a full
        budget and an empty middle range."""
        from sglang_tpu.attention.pallas.mla_sparse import block_union as union

        piece, cap_cnt = union.PIECE, union.UNION_CAP
        rng = np.random.default_rng(3)
        uneven = np.concatenate(
            [rng.integers(20000, cap_cnt, 20), rng.integers(0, 3000, 44)]
        )
        cases = {
            "uneven": uneven,
            "full": np.full(64, cap_cnt),
            "empty middle": np.array([cap_cnt, cap_cnt, 0, 0]),
        }  # fmt: skip
        for label, cnt in cases.items():
            steps = np.maximum(-(-cnt // piece), 1)
            off = np.concatenate([[0], np.cumsum(steps)])
            total = max(cnt.size * 12, int(off[-1]))
            cuts, caps = union._split_caps((0.08, 0.31), total)
            run = jax.jit(lambda c: union._range_tables(c, cuts, caps, total))
            nxt = 0
            for k, (cap, (tables, live, start, valid)) in enumerate(
                zip(caps, run(jnp.asarray(cnt, jnp.int32)))
            ):
                tables = [np.asarray(t) for t in tables]
                n_live = int((tables[1][: int(live[0])] >= 0).sum())
                with self.subTest(case=label, range=k):
                    if not n_live:
                        self.assertEqual(int(tables[0][0]), nxt)
                        continue
                    b0, b1 = nxt, int(tables[0][n_live - 1]) + 1
                    self.assertEqual(int(tables[0][0]), b0)
                    first = int(start[0]) // piece
                    self.assertLessEqual(first, off[b0])
                    self.assertLessEqual(first + cap, total)
                    self.assertEqual(int(valid[0]) // piece, off[b1] - first)
                    want = union._pair_tables(jnp.asarray(cnt[b0:b1], jnp.int32), cap)
                    s = off[b0] - first  # pieces before the range in its slice
                    for g, w, d in zip(tables, want, (b0, 0, 0, s, s, 0, 0)):
                        np.testing.assert_array_equal(
                            g[:n_live], np.asarray(w)[:n_live] + d
                        )
                    nxt = b1
            self.assertEqual(nxt, cnt.size, label)

    def _ops(self, c):
        from sglang_tpu.attention.pallas import mla_sparse_fused as msf

        kv_lens, pages, cu = c["metadata"]
        kw = dict(sm_scale=SM_SCALE, k_scale=K_SCALE)
        rows, window = jnp.asarray(c["rows"]), jnp.asarray(c["window_rows"])
        tail = (kv_lens, pages, cu, c["distribution"], rows)
        head = (c["ql_nope"], c["q_pe"], *c["new"], *c["cache"])
        return (
            ("dual_bank", msf.sparse_mla_loop_dual_bank, (*head, *c["prefix_cache"], *tail, window)),
            ("plain", msf.sparse_mla_attention_fused, (*head, *tail)),
        ), kw  # fmt: skip

    def _run(self, c, min_tokens):
        from sglang_tpu.envs import envs

        ops, kw = self._ops(c)
        with envs.SGLANG_TPU_DSA_PREFILL_BLOCK_UNION_MIN_TOKENS.override(min_tokens):
            # A fresh jit per flag value: the flag is read at trace time.
            return {
                name: jax.jit(lambda *a, fn=fn: fn(*a, **kw))(*args)
                for name, fn, args in ops
            }

    def test_ops_within_two_ulp(self):
        """One request, and two requests meeting on a block boundary."""
        for requests, seed in (([(5000, 1024)], 5), ([(5000, 512), (300, 400)], 6)):
            c = _case(requests, 1024, pages_per_seq=72, seed=seed)
            ref, got = self._run(c, 0), self._run(c, 512)
            for name in ref:
                with self.subTest(requests=requests, op=name):
                    for g, w in zip(got[name][1:], ref[name][1:]):
                        self.assertTrue(bool(jnp.all(g == w)))  # caches
                    # Real tokens only: padding rows are unspecified on both paths.
                    real = c["real"]
                    a, r = _f32(got[name][0])[:real], _f32(ref[name][0])[:real]
                    self.assertFalse(np.isnan(a).any())
                    ulp = np.maximum(np.abs(r), 2.0**-10) * 2.0**-7
                    self.assertLessEqual(float((np.abs(a - r) / ulp).max()), 2.0)
                    self.assertGreater(float(np.mean(a == r)), 0.9)

    def test_paired_pieces_same_bits(self):
        """SGLANG_TPU_DSA_BLOCK_UNION_PAIRED_PIECES (two pieces per grid step,
        each piece's softmax update in order), ..._ROW_HALVES (rows in two
        halves, exp without the mask select), ..._LIVE_GRID (no dead steps) and
        ..._SPLIT (block ranges, one gather each), with ..._PLAN_RANGES (ranges
        built from the plan outside the cond) give the same bits, also for a
        query whose picks start in a later piece and for a query with no picks."""
        from sglang_tpu.envs import envs

        halves = (envs.SGLANG_TPU_DSA_BLOCK_UNION_ROW_HALVES, True)
        live = (envs.SGLANG_TPU_DSA_BLOCK_UNION_LIVE_GRID, True)
        split = (envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT, "0.3,0.6")
        # Ranges of a block or none at all.
        tiny = (envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT, "0.01,0.02")
        hoist = (envs.SGLANG_TPU_DSA_BLOCK_UNION_PLAN_RANGES, True)
        flags = (
            ("paired", ((envs.SGLANG_TPU_DSA_BLOCK_UNION_PAIRED_PIECES, True),)),
            ("row_halves", (halves,)),
            ("row_halves_live_grid", (halves, live)),
            ("row_halves_split", (halves, split)),
            ("row_halves_live_grid_split", (halves, live, split)),
            ("row_halves_live_grid_tiny_split", (halves, live, tiny)),
            ("row_halves_split_plan_ranges", (halves, split, hoist)),
            (
                "row_halves_live_grid_tiny_split_plan_ranges",
                (halves, live, tiny, hoist),
            ),
        )
        for requests, seed in (([(5000, 1024)], 5), ([(5000, 512), (300, 400)], 6)):
            c = _case(requests, 1024, pages_per_seq=72, seed=seed)
            late = c["rows"][3][c["rows"][3] >= 4000]
            c["rows"][3] = -1
            c["rows"][3, : late.size] = late
            c["rows"][20] = -1
            ref = self._run(c, 512)
            for label, flags_on in flags:
                with contextlib.ExitStack() as stack:
                    for flag, value in flags_on:
                        stack.enter_context(flag.override(value))
                    got = self._run(c, 512)
                for name in ref:
                    with self.subTest(requests=requests, flag=label, op=name):
                        for g, w in zip(got[name], ref[name]):
                            np.testing.assert_array_equal(_f32(g), _f32(w))

    def test_union_layouts_same_bits(self):
        """SGLANG_TPU_DSA_BLOCK_UNION_LSE_DENSE (lse written f32[T, heads]),
        ..._MEM_STRIDED (the plan's strided 1D membership words) and ..._TILE_ROWS
        (the plan reading the rows in tile order) give both ops the bits of the
        default layouts: row halves unsplit and split (64 heads), the FP8
        BF16-softmax kernel with quad pieces and split (16 heads), and 4 heads (lse
        stays [T, heads, 1])."""
        from sglang_tpu.envs import envs

        halves = (envs.SGLANG_TPU_DSA_BLOCK_UNION_ROW_HALVES, True)
        split = (envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT, "0.3,0.6")
        fp8 = (envs.SGLANG_TPU_DSA_BLOCK_UNION_FP8, 3)
        quad = (envs.SGLANG_TPU_DSA_BLOCK_UNION_QUAD_PIECES, True)
        layouts = (
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_LSE_DENSE, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_MEM_STRIDED, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_TILE_ROWS, True),
        )
        cases = (
            ("row_halves", 64, (halves,)),
            ("row_halves_split", 64, (halves, split)),
            ("fp8_quad_split", 16, (halves, fp8, quad, split)),
            ("row_halves_split_4_heads", HEADS, (halves, split)),
        )
        for label, heads, flags in cases:
            c = _case(
                [(5000, 512), (300, 400)], 1024, pages_per_seq=72, seed=6, heads=heads
            )
            runs = []
            for extra in ((), layouts):
                with contextlib.ExitStack() as stack:
                    for flag, value in flags + extra:
                        stack.enter_context(flag.override(value))
                    runs.append(self._run(c, 512))
            ref, got = runs
            for name in ref:
                with self.subTest(case=label, op=name):
                    for g, w in zip(got[name], ref[name]):
                        np.testing.assert_array_equal(_f32(g), _f32(w))

    def test_merged_fetch_same_bits(self):
        """SGLANG_TPU_DSA_BLOCK_UNION_MERGED_FETCH (one fetch per key operand per step
        over its adjacent pieces, from rows with dead pieces after them) keeps the FP8
        mode 3 bits: quad pieces split with early gathers, ranges of a block or none
        (steps at their rows' end), two pieces unsplit, and head-major."""
        from sglang_tpu.attention.pallas import mla_sparse_fused as msf
        from sglang_tpu.envs import envs

        base = (
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_FP8, 3),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_MEM_STRIDED, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_LSE_DENSE, True),
        )
        quad = (envs.SGLANG_TPU_DSA_BLOCK_UNION_QUAD_PIECES, True)
        split = (
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT, "0.3,0.6"),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_EARLY, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_KEY_TRANSPOSE, True),
        )
        tiny = (
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT, "0.01,0.02"),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_LIVE_GRID, True),
        )
        cases = (
            ("quad_split", False, (quad, *split)),
            ("quad_tiny_split", False, (quad, *tiny)),
            ("pairs_unsplit", False, ()),
            ("quad_split_head_major", True, (quad, *split)),
        )
        c = _case([(5000, 512), (300, 400)], 1024, pages_per_seq=72, seed=6, heads=16)
        padded = jnp.pad(
            jnp.concatenate([c["ql_nope"], c["q_pe"]], -1), ((0, 0), (0, 0), (0, 64))
        )
        kv_lens, pages, cu = c["metadata"]
        rest = (*c["new"], *c["cache"], kv_lens, pages, cu, c["distribution"])
        rows, zeros = jnp.asarray(c["rows"]), jnp.zeros_like(c["q_pe"])
        kw = dict(sm_scale=SM_SCALE, k_scale=K_SCALE)
        for label, head_major, flags in cases:
            q = jnp.swapaxes(padded, 0, 1) if head_major else padded
            runs = []
            for merged in (False, True):
                with contextlib.ExitStack() as stack:
                    for flag, value in (
                        (envs.SGLANG_TPU_DSA_PREFILL_BLOCK_UNION_MIN_TOKENS, 512),
                        (envs.SGLANG_TPU_DSA_BLOCK_UNION_MERGED_FETCH, merged),
                        *base,
                        *flags,
                    ):
                        stack.enter_context(flag.override(value))
                    fn = jax.jit(
                        lambda *a: msf.sparse_mla_attention_fused(
                            *a, head_major=head_major, **kw
                        )
                    )
                    runs.append(fn(q, zeros, *rest, rows))
            ref, got = runs
            with self.subTest(case=label):
                for g, w in zip(got, ref):
                    np.testing.assert_array_equal(_f32(g), _f32(w))

    def test_overflowing_plan_leaves_other_buffers_alone(self):
        """Unions needing more pieces than the packed buffer holds send the batch to
        the per-query kernel, but union_plan still runs the pack kernel: it must not
        write past its output into other device buffers (canaries allocated just
        before it)."""
        from sglang_tpu.attention.pallas.mla_sparse import block_union as union

        tokens, prefix, page = 256, 24576, 128
        rng = np.random.default_rng(0)
        pages_per_seq = -(-(prefix + tokens) // page) + 1
        pages = np.zeros((NUM_SEQS, pages_per_seq), np.int32)
        pages[0] = 1 + rng.permutation(pages_per_seq)
        cu = np.zeros(NUM_SEQS + 1, np.int32)
        cu[1:] = tokens
        # Picks spread over the context: ~19K-key unions, far past 8 pieces a block.
        rows = np.stack(
            [
                np.sort(rng.choice(prefix + t + 1, TOPK, replace=False))
                for t in range(tokens)
            ]
        ).astype(np.int32)
        canaries = [jnp.full((1 << 17,), 0x5A5A0000 + i, jnp.int32) for i in range(32)]
        jax.block_until_ready(canaries)
        plan = jax.jit(
            lambda r: union.union_plan(
                r, jnp.asarray(pages.reshape(-1)), jnp.asarray(cu),
                jnp.asarray([0, 0, 1], jnp.int32), page_size=page,
            )
        )  # fmt: skip
        ok, *_ = jax.block_until_ready(plan(jnp.asarray(rows)))
        self.assertFalse(bool(ok))
        for i, c in enumerate(canaries):
            with self.subTest(canary=i):
                self.assertTrue(bool(jnp.all(c == 0x5A5A0000 + i)))

    def test_block_across_requests_falls_back(self):
        c = _case([(5000, 500), (300, 400)], 1024, pages_per_seq=72, seed=7)
        ref, got = self._run(c, 0), self._run(c, 512)
        for name in ref:
            with self.subTest(op=name):
                np.testing.assert_array_equal(
                    _f32(got[name][0])[: c["real"]], _f32(ref[name][0])[: c["real"]]
                )

    def test_fallback_counter_mirrors_the_plan(self):
        """SGLANG_TPU_DEBUG_DSA_UNION_FALLBACK's predicate is union_plan's ok:
        blocks inside requests (union path), a block across two requests, and
        unions past UNION_CAP and the piece budget (60K-token prefix)."""
        from sglang_tpu.attention.pallas.mla_sparse import block_union as union
        from sglang_tpu.dsa_union_fallback_debug import fallback_stats_jax

        cases = (
            ([(5000, 512), (300, 400)], 72, True),
            ([(5000, 500), (300, 400)], 72, False),
            ([(60000, 1024)], 480, False),
        )
        for requests, pages_per_seq, want in cases:
            c = _case(requests, 1024, pages_per_seq=pages_per_seq, seed=8)
            _, pages, cu = c["metadata"]
            positions = pages_per_seq * PAGE
            rows = jnp.asarray(c["rows"])
            plan_ok = jax.jit(
                lambda r, p, q, d: union.union_plan(r, p, q, d, page_size=PAGE)[0]
            )(rows, pages, cu, c["distribution"])
            counts, maxima = jax.jit(
                lambda r, q, d: fallback_stats_jax(r, q, d, positions)
            )(rows, cu, c["distribution"])
            with self.subTest(requests=requests):
                self.assertEqual(bool(plan_ok), want)
                self.assertEqual(int(counts[1]), int(want))  # union
                self.assertEqual(int(counts[2]), int(not want))  # fallback

    def test_fp8_flag_reaches_the_ops(self):
        """SGLANG_TPU_DSA_BLOCK_UNION_FP8 (1: QK and PV, 2: PV only, 3: QK and PV
        with the BF16 softmax, 16 heads: whole BF16 tiles) changes both ops' union
        scoring (4 heads: row halves of one FP8 tile) within UNION_FP8_OPS_REL_L2
        of BF16, caches bit-equal; 2 heads keep BF16, bit for bit."""
        from sglang_tpu.envs import envs

        for heads, seed, mode in ((4, 5, 1), (4, 5, 2), (16, 5, 3), (2, 6, 1)):
            requests = [(5000, 512), (300, 400)]
            c = _case(requests, 1024, pages_per_seq=72, seed=seed, heads=heads)
            with envs.SGLANG_TPU_DSA_BLOCK_UNION_ROW_HALVES.override(True):
                ref = self._run(c, 512)
            with envs.SGLANG_TPU_DSA_BLOCK_UNION_FP8.override(mode):
                got = self._run(c, 512)
            real = c["real"]
            for name in ref:
                with self.subTest(heads=heads, mode=mode, op=name):
                    for g, w in zip(got[name][1:], ref[name][1:]):
                        self.assertTrue(bool(jnp.all(g == w)))  # caches
                    a, r = _f32(got[name][0])[:real], _f32(ref[name][0])[:real]
                    if heads == 2:
                        np.testing.assert_array_equal(a, r)
                        continue
                    self.assertTrue(np.isfinite(a).all())
                    err = rel_l2(a, r)
                    print(f"fp8 mode {mode} {name}: rel_l2 vs bf16 {err:.5f}")
                    self.assertLess(err, UNION_FP8_OPS_REL_L2)
                    self.assertGreater(err, 0.0)

    def test_split_slot_nan_pads(self):
        """Pad slots of split pieces point at arbitrary cache rows: NaN there must not reach the output."""
        from sglang_tpu.attention.pallas.mla_sparse import block_union as union
        from sglang_tpu.attention.pallas.mla_sparse.kernel import prepare_q_inputs
        from sglang_tpu.envs import envs

        rng = np.random.default_rng(0)
        tokens, heads, pps, num_pages = 64, 16, 128, 132
        half, live = union.BLOCK // 2, 3 * union.BLOCK
        rows = np.full((tokens, TOPK), -1, np.int32)
        # Shared partial tail (live%4==1), single partial piece (live%4==2),
        # split pairs (shared %4==0, halves %4==3), and an empty block (0).
        for b, (fh, sh, m) in enumerate(
            (
                ((0, 5700), (0, 5700), TOPK),
                ((0, 902), (0, 902), 902),
                ((0, 3200), (2000, 5200), TOPK),
            )
        ):
            for r in range(union.BLOCK):
                lo, hi = fh if r < half else sh
                rows[b * union.BLOCK + r, :m] = lo + rng.permutation(hi - lo)[:m]
        pages = np.zeros((NUM_SEQS, pps), np.int32)
        pages[0] = 1 + rng.permutation(num_pages - 1)[:pps]
        cu = np.array([0, tokens, tokens, tokens, tokens], np.int32)
        dist = np.array([0, 0, 1], np.int32)
        nope = rng.normal(size=(num_pages, PAGE, 512)).astype(ml_dtypes.float8_e4m3fn)
        rope = np.zeros((num_pages, PAGE, 128), ml_dtypes.float8_e4m3fn)
        rope[..., :64] = rng.normal(size=(num_pages, PAGE, 64))
        q = rng.normal(size=(tokens, heads, 576)).astype(ml_dtypes.bfloat16)
        ref_case = dict(
            q=q, nope=nope, rope=rope, page_indices=pages.reshape(-1),
            cu_q_lens=cu, rows=rows, real=live,
        )  # fmt: skip
        ref_out, ref_lse = reference(ref_case), reference_lse(ref_case)
        used = np.zeros((num_pages, PAGE), bool)
        pos_live = rows[rows >= 0]
        used[pages[0, pos_live // PAGE], pos_live % PAGE] = True
        caches = {}
        for fill in (0x00, 0xFF):
            n_u8 = np.full((num_pages, PAGE, 512), fill, np.uint8)
            r_u8 = np.full((num_pages, PAGE, 128), fill, np.uint8)
            n_u8[used], r_u8[used] = (
                nope.view(np.uint8)[used],
                rope.view(np.uint8)[used],
            )
            caches[fill] = (
                jnp.asarray(n_u8.reshape(num_pages, PAGE, 4, 128)),
                jnp.asarray(r_u8.reshape(num_pages, PAGE // 4, 4, 128)),
            )
        q_pad = prepare_q_inputs(jnp.asarray(q))
        q_hm = jnp.swapaxes(q_pad, 0, 1)
        plan_args = tuple(map(jnp.asarray, (rows, pages.reshape(-1), cu, dist)))
        # The served combination, and one with every option off.
        for per, hm, kt in ((4, True, True), (2, False, False)):
            with (
                envs.SGLANG_TPU_DSA_BLOCK_UNION_QUAD_PIECES.override(per == 4),
                envs.SGLANG_TPU_DSA_BLOCK_UNION_MERGED_FETCH.override(True),
            ):
                ok, *plan = jax.jit(
                    lambda *a: union.union_plan(
                        *a, page_size=PAGE, mean_pieces=7, mem_strided=True,
                        split_slot=True,
                    )
                )(*plan_args)  # fmt: skip
                self.assertTrue(bool(ok))
                self.assertGreater(int(plan[-1].sum()), 0)
                with envs.SGLANG_TPU_DSA_BLOCK_UNION_KEY_TRANSPOSE.override(kt):
                    run = jax.jit(
                        lambda q_, cn, cr, *pl_: union.union_attention(
                            q_, cn, cr, pl_, sm_scale=OPT_SM_SCALE,
                            k_scale=OPT_K_SCALE, return_lse=True,
                            paired=True, row_halves=True, fp8=3,
                            live_grid=True, lse_dense=True, head_major=hm,
                        )
                    )  # fmt: skip
                    q_in = q_hm if hm else q_pad
                    o0, l0 = run(q_in, *caches[0x00], *plan)
                    of, lf = run(q_in, *caches[0xFF], *plan)
                o0, of = _f32(o0), _f32(of)
                if hm:
                    o0, of = o0.transpose(1, 0, 2), of.transpose(1, 0, 2)
                l0, lf = np.asarray(l0), np.asarray(lf)
                with self.subTest(per=per, head_major=hm, key_transpose=kt):
                    self.assertTrue(np.isfinite(o0).all())
                    self.assertTrue(np.isfinite(l0[:live]).all())
                    np.testing.assert_array_equal(of, o0)
                    np.testing.assert_array_equal(lf, l0)
                    self.assertLess(rel_l2(o0[:live], ref_out), UNION_FP8_REL_L2)
                    self.assertLess(
                        float(np.abs(l0[:live] - ref_lse).max()),
                        UNION_FP8_LSE_ABS,
                    )
                    self.assertFalse(np.any(o0[live:] != 0.0))


# Block-union FP8 scoring against float64 on Gaussian caches (64 heads, as the
# per-query FP8 bounds above). Measured on tpu7x, mode 1 / mode 2 / mode 3: rel L2
# 0.032 / 0.021 / 0.036, worst row 0.069 / 0.034 / 0.079, lse 0.015 / 0.0 / 0.021
# (BF16: 0.0021).
UNION_FP8_REL_L2 = 0.04
UNION_FP8_ROW_REL_L2_MAX = 0.12
UNION_FP8_LSE_ABS = 0.03
# The ops cases' random-byte caches spread scores over ~30 logits, so FP8 query
# error moves the output far more: measured mode 1 0.135-0.148, mode 2 0.0034.
UNION_FP8_OPS_REL_L2 = 0.25


def union_out(c, fp8):
    """The block-union path on a make_case case: (out f32[real, H, 512], lse)."""
    from sglang_tpu.attention.pallas.mla_sparse import block_union as union
    from sglang_tpu.attention.pallas.mla_sparse.kernel import prepare_q_inputs

    num_pages = c["nope"].shape[0]
    nope = c["nope"].view(np.uint8).reshape(num_pages, PAGE, 4, 128)
    rope = c["rope"].view(np.uint8).reshape(num_pages, PAGE // 4, 4, 128)

    def run(q, nope, rope, rows, pages, cu, dist):
        ok, *plan = union.union_plan(rows, pages, cu, dist, page_size=PAGE)
        out = union.union_attention(
            prepare_q_inputs(q), nope, rope, tuple(plan), sm_scale=OPT_SM_SCALE,
            k_scale=OPT_K_SCALE, return_lse=True, row_halves=True, fp8=fp8,
        )  # fmt: skip
        return ok, out

    args = (c["q"], nope, rope, c["rows"], c["page_indices"], c["cu_q_lens"])
    ok, (out, lse) = jax.jit(run)(
        *map(jnp.asarray, args), jnp.asarray(c["distribution"])
    )
    assert bool(ok), "the case must take the union path"
    real = c["real"]
    return np.asarray(out[:real].astype(jnp.float32)), np.asarray(lse[:real])


def reference_lse(c):
    """float64 log-sum-exp of each token's scores (reference()'s softmax)."""
    pps = c["page_indices"].shape[0] // (c["cu_q_lens"].shape[0] - 1)
    seq = np.searchsorted(c["cu_q_lens"], np.arange(c["real"]), side="right") - 1
    keys = np.concatenate(
        [c["nope"].astype(np.float64), c["rope"][..., :64].astype(np.float64)], -1
    )
    lse = np.zeros((c["real"], c["q"].shape[1]))
    for t in range(c["real"]):
        pos = c["rows"][t][c["rows"][t] >= 0]
        page = c["page_indices"][seq[t] * pps + pos // PAGE]
        s = c["q"][t].astype(np.float64) @ (keys[page, pos % PAGE] * OPT_K_SCALE).T
        s *= OPT_SM_SCALE
        m = s.max(-1, keepdims=True)
        lse[t] = (m + np.log(np.exp(s - m).sum(-1, keepdims=True)))[:, 0]
    return lse


@unittest.skipUnless(_HAS_TPU, "needs a TPU")
class TestBlockUnionFp8(CustomTestCase):
    def test_within_bound_of_float64(self):
        """SGLANG_TPU_DSA_BLOCK_UNION_FP8 modes 1 (QK and PV), 2 (PV only) and 3
        (QK and PV, BF16 softmax) on 64 heads (two requests, full and short top-k
        rows, a padded tail): output within UNION_FP8_REL_L2 of float64 (each
        (token, head) row within UNION_FP8_ROW_REL_L2_MAX), lse within
        UNION_FP8_LSE_ABS; BF16 row halves for scale."""
        c = make_case([(3000, 256), (100, 96)], 384, seed=11)
        ref, ref_lse = reference(c), reference_lse(c)
        out16, lse16 = union_out(c, 0)
        err16 = rel_l2(out16, ref)
        for mode in (1, 2, 3):
            with self.subTest(mode=mode):
                out8, lse8 = union_out(c, mode)
                rows8 = np.linalg.norm(out8 - ref, axis=-1)
                rows8 /= np.linalg.norm(ref, axis=-1)
                err8 = rel_l2(out8, ref)
                lse_err = float(np.abs(lse8 - ref_lse).max())
                print(
                    f"union mode {mode}: rel_l2 bf16={err16:.5f} fp8={err8:.5f} "
                    f"rows mean={rows8.mean():.5f} max={rows8.max():.5f} "
                    f"lse max abs bf16={np.abs(lse16 - ref_lse).max():.5f} "
                    f"fp8={lse_err:.5f}"
                )
                self.assertTrue(np.isfinite(out8).all())
                self.assertLess(err8, UNION_FP8_REL_L2)
                self.assertLess(float(rows8.max()), UNION_FP8_ROW_REL_L2_MAX)
                self.assertLess(lse_err, UNION_FP8_LSE_ABS)
                self.assertGreater(err8, err16)  # the FP8 path actually ran


@unittest.skipUnless(_HAS_TPU, "needs a TPU")
class TestHeadMajorAttn(CustomTestCase):
    def test_query_same_bits(self):
        """absorbed_padded_query_heads, with and without the key rope: the
        token-major kernels' query and key bit for bit, as [heads, T, 640];
        2100 tokens is a partial token block."""
        from sglang_tpu.attention.pallas.mla_sparse.query_prep import (
            absorbed_padded_key_query,
            absorbed_padded_query,
            absorbed_padded_query_heads,
        )

        heads = 64
        rot = np.zeros((64, 64), np.float32)
        i = np.arange(64)
        rot[i[1::2], i[0::2]], rot[i[0::2], i[1::2]] = -1.0, 1.0
        rot = jnp.asarray(rot, jnp.bfloat16)
        for t, with_key in ((2048, True), (2048, False), (2100, False)):
            k = jax.random.split(jax.random.PRNGKey(t), 4)
            qb = jax.random.normal(k[0], (t, heads * 256)).astype(jnp.bfloat16)
            w_kc = (jax.random.normal(k[1], (heads, 192, 512)) * 0.07).astype(
                jnp.bfloat16
            )
            ang = jax.random.uniform(k[2], (t, 32), maxval=6.3)
            cos_sin = jnp.concatenate(
                [jnp.repeat(jnp.cos(ang), 2, -1), jnp.repeat(jnp.sin(ang), 2, -1)], -1
            ).astype(jnp.bfloat16)
            k_pe = jax.random.normal(k[3], (t, 64)).astype(jnp.bfloat16)
            if with_key:
                want, want_k = absorbed_padded_key_query(
                    qb, w_kc, cos_sin, rot, k_pe, head_major=True, token_major_out=True
                )
            else:
                want = absorbed_padded_query(qb, w_kc, cos_sin, rot, head_major=True)
                want_k = k_pe
            got, got_k = absorbed_padded_query_heads(
                qb, w_kc, cos_sin, rot, k_pe, with_key=with_key
            )
            with self.subTest(tokens=t, with_key=with_key):
                self.assertEqual(got.shape, (heads, t, 640))
                np.testing.assert_array_equal(_f32(got).transpose(1, 0, 2), _f32(want))
                np.testing.assert_array_equal(_f32(got_k), _f32(want_k))

    def test_ops_same_bits(self):
        """SGLANG_TPU_DSA_HEAD_MAJOR_ATTN's ops (head_major=True on a [heads, T, 640]
        padded query) under the serving union and band flags: the token-major
        outputs, transposed, and caches bit for bit; 16 heads run the head-major
        kernels, 4 heads the transposing fallbacks. Two requests and padding."""
        from sglang_tpu.attention.pallas import mla_sparse_fused as msf
        from sglang_tpu.envs import envs

        flags = (
            (envs.SGLANG_TPU_DSA_PREFILL_BLOCK_UNION_MIN_TOKENS, 512),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_PAIRED_PIECES, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_ROW_HALVES, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_FP8, 3),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_LIVE_GRID, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_QUAD_PIECES, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT, "0.3,0.6"),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_EARLY, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_TRIM, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_KEY_TRANSPOSE, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_PLAN_RANGES, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_LSE_DENSE, True),
            (envs.SGLANG_TPU_DSA_BLOCK_UNION_MEM_STRIDED, True),
            (envs.SGLANG_TPU_DSA_MERGE_BANKS_LANE_DENSE, True),
            (envs.SGLANG_TPU_DSA_WINDOW_BAND, True),
            (envs.SGLANG_TPU_DSA_WINDOW_BAND_MERGE, True),
        )
        kw = dict(sm_scale=SM_SCALE, k_scale=K_SCALE)
        for heads in (16, HEADS):
            c = _case(
                [(5000, 512), (300, 400)], 1024, pages_per_seq=72, seed=6, heads=heads
            )
            padded = jnp.pad(
                jnp.concatenate([c["ql_nope"], c["q_pe"]], -1),
                ((0, 0), (0, 0), (0, 64)),
            )
            kv_lens, pages, cu = c["metadata"]
            rows, window = jnp.asarray(c["rows"]), jnp.asarray(c["window_rows"])
            tail = (kv_lens, pages, cu, c["distribution"], rows)
            zeros = jnp.zeros_like(c["q_pe"])
            calls = (
                ("dual_bank", msf.sparse_mla_loop_dual_bank, (*c["new"], *c["cache"], *c["prefix_cache"], *tail, window)),
                ("plain", msf.sparse_mla_attention_fused, (*c["new"], *c["cache"], *tail)),
            )  # fmt: skip
            with contextlib.ExitStack() as stack:
                for flag, value in flags:
                    stack.enter_context(flag.override(value))
                for name, fn, rest in calls:
                    want = jax.jit(lambda *a, fn=fn: fn(*a, **kw))(padded, zeros, *rest)
                    got = jax.jit(lambda *a, fn=fn: fn(*a, head_major=True, **kw))(
                        jnp.swapaxes(padded, 0, 1), zeros, *rest
                    )
                    with self.subTest(heads=heads, op=name):
                        self.assertEqual(got[0].shape, (heads, 1024, 512))
                        np.testing.assert_array_equal(
                            _f32(got[0]).transpose(1, 0, 2), _f32(want[0])
                        )
                        for g, w in zip(got[1:], want[1:]):
                            np.testing.assert_array_equal(_f32(g), _f32(w))

    def test_vc_quant_same_bits(self):
        """mla_vc_quant(head_major=True) on the [heads, T, 512] latent: the
        token-major quantized output and scales bit for bit."""
        from sglang_tpu.kernels.mla_vc_o_proj import mla_vc_quant

        k = jax.random.split(jax.random.PRNGKey(0), 2)
        latent = jax.random.normal(k[0], (2048, 16, 512)).astype(jnp.bfloat16)
        w_vc = (jax.random.normal(k[1], (16, 512, 256)) * 0.05).astype(jnp.bfloat16)
        want = jax.jit(mla_vc_quant)(latent, w_vc)
        got = jax.jit(lambda a, w: mla_vc_quant(a, w, head_major=True))(
            jnp.swapaxes(latent, 0, 1), w_vc
        )
        for g, w in zip(got, want):
            np.testing.assert_array_equal(_f32(g), _f32(w))


if __name__ == "__main__":
    unittest.main()
