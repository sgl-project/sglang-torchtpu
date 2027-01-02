# SPDX-License-Identifier: Apache-2.0
"""The DCP sparse MLA step, run once per rank on one chip, against the unsharded step.

``sparse_mla_attention_dcp`` stores the step's tokens a rank owns in its page
stripe and attends that rank's share of every token's top-k. Run for every rank
of the group and merged by log-sum-exp, the partial outputs must equal
``sparse_mla_attention_fused`` on the unsharded cache, and each rank's stripe
must hold exactly the unsharded cache's tokens of its pages. An extend from an
empty cache is followed by a decode step that reads what the extend wrote.

GLM-5.3-Flash sizes per DCP group (zero rope, 512 latent), page size 128.

Usage:
    python test/registered/tpu/unit/test_sparse_mla_dcp_kernel.py
"""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

# Standalone raw-JAX kernel test: select the physical backend before JAX loads.
assert "jax" not in sys.modules
os.environ["JAX_PLATFORMS"] = "tpu"

import unittest

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention.pallas.mla_sparse.dcp_topk_compact_tc import (
    dcp_topk_compact_tc,
    dcp_topk_compact_tc_supported,
)
from sglang_tpu.attention.pallas.mla_sparse.kernel import (
    sparse_attention_owned_rows_dcp,
)
from sglang_tpu.attention.pallas.mla_sparse_dcp import (
    compact_left,
    compact_left_sc,
    localize_topk,
    sparse_mla_attention_dcp,
)
from sglang_tpu.attention.pallas.mla_sparse_fused import (
    NOPE_DIM,
    ROPE_DIM,
    _split_specs,
    sparse_mla_attention_fused,
)

_PAGE = 128
_DCP = 4
_HEADS = 16  # the DCP group's heads, as every rank attends them
_TOPK = 256
_SM_SCALE = float(256**-0.5)
_FP8 = ml_dtypes.float8_e4m3fn
# Same kernel on both sides; the merge adds one bf16 rounding of each partial.
# Not measured yet: borrowed from test_mla_sparse_fused's cross-kernel bound.
_MAX_ABS_DIFF = 0.05
_MEAN_ABS_DIFF = 0.003


def _cdiv(a, b):
    return -(-a // b)


def _placeholder_rope():
    return jnp.zeros((1, 1, 4, 128), jnp.uint8)


def _rows(rng, starts, q_lens, kv_lens, bucket):
    """Random top-k rows over each token's causal positions, -1 padded."""
    rows = np.full((bucket, _TOPK), -1, np.int32)
    for start, q_len, kv_len in zip(starts, q_lens, kv_lens):
        for i in range(q_len):
            causal = kv_len - q_len + i + 1
            picks = rng.permutation(causal)[:_TOPK]
            rows[start + i, : len(picks)] = picks
    return rows


class _Layout:
    """One sequence set's unsharded and striped page tables."""

    def __init__(self, max_lens):
        self.num_seqs = len(max_lens)
        pages = [_cdiv(n, _PAGE) for n in max_lens]
        stripes = [_cdiv(n, _PAGE * _DCP) for n in max_lens]
        self.pages_per_seq = max(pages)
        self.stripes_per_seq = max(stripes)
        full = np.zeros((self.num_seqs, self.pages_per_seq), np.int32)
        stripe = np.zeros((self.num_seqs, self.stripes_per_seq), np.int32)
        next_page, next_stripe = 1, 1  # page 0 is the padded-token slot
        for seq in range(self.num_seqs):
            full[seq, : pages[seq]] = np.arange(next_page, next_page + pages[seq])
            next_page += pages[seq]
            stripe[seq, : stripes[seq]] = np.arange(
                next_stripe, next_stripe + stripes[seq]
            )
            next_stripe += stripes[seq]
        self.full, self.stripe = full, stripe
        self.full_pages, self.stripe_pages = next_page, next_stripe

    def stripe_slot(self, seq, pos):
        """(rank, page, slot) of position ``pos`` of sequence ``seq``."""
        widened, offset = divmod(pos, _PAGE * _DCP)
        rank, slot = divmod(offset, _PAGE)
        return rank, int(self.stripe[seq, widened]), slot


def _merge(outs, lses):
    lse = np.stack(lses)  # [R, T, H]
    m = np.max(lse, axis=0)
    m = np.where(np.isfinite(m), m, 0.0)
    w = np.where(np.isfinite(lse), np.exp(lse - m), 0.0)
    num = sum(w[r][..., None] * np.nan_to_num(outs[r]) for r in range(len(outs)))
    return num / np.maximum(w.sum(axis=0), 1e-30)[..., None]


@unittest.skipUnless(
    any(d.platform == "tpu" for d in jax.devices()), "needs a TPU device"
)
class TestSparseMlaDcpKernel(CustomTestCase):
    def _make_caches(self, layout, *, zero_rope: bool):
        full_nope_spec, full_rope_spec = _split_specs(layout.full_pages, _PAGE)
        stripe_nope_spec, stripe_rope_spec = _split_specs(layout.stripe_pages, _PAGE)

        def _rope_buf(spec):
            if zero_rope:
                return _placeholder_rope()
            return jnp.zeros(spec.shape, spec.jax_dtype)

        return {
            "full": (
                jnp.zeros(full_nope_spec.shape, full_nope_spec.jax_dtype),
                _rope_buf(full_rope_spec),
            ),
            **{
                r: (
                    jnp.zeros(stripe_nope_spec.shape, stripe_nope_spec.jax_dtype),
                    _rope_buf(stripe_rope_spec),
                )
                for r in range(_DCP)
            },
        }

    def _step(
        self,
        layout,
        caches,
        q_lens,
        kv_lens,
        *,
        is_decode,
        seed,
        zero_rope=True,
        owned_width=0,
    ):
        rng = np.random.default_rng(seed)
        bucket = sum(q_lens)
        ql_nope = jnp.asarray(
            rng.normal(size=(bucket, _HEADS, NOPE_DIM)).astype(ml_dtypes.bfloat16)
        )
        new_kv_c = jnp.asarray(rng.normal(size=(bucket, NOPE_DIM)).astype(_FP8))
        if zero_rope:
            q_pe = jnp.zeros((bucket, _HEADS, ROPE_DIM), jnp.bfloat16)
            new_k_pe = jnp.zeros((bucket, ROPE_DIM), jnp.float8_e4m3fn)
        else:
            q_pe = jnp.asarray(
                rng.normal(size=(bucket, _HEADS, ROPE_DIM)).astype(ml_dtypes.bfloat16)
            )
            new_k_pe = jnp.asarray(rng.normal(size=(bucket, ROPE_DIM)).astype(_FP8))
        cu_q_lens = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
        rows = jnp.asarray(_rows(rng, cu_q_lens[:-1], q_lens, kv_lens, bucket))
        n = layout.num_seqs
        dist = jnp.asarray([n] * 3 if is_decode else [0, 0, n], jnp.int32)
        common = dict(
            kv_lens=jnp.asarray(kv_lens, jnp.int32),
            cu_q_lens=jnp.asarray(cu_q_lens),
            distribution=dist,
        )

        full_nope_in, full_rope_in = caches["full"]
        want, full_nope, full_rope = sparse_mla_attention_fused(
            ql_nope,
            q_pe,
            new_kv_c,
            new_k_pe,
            full_nope_in,
            full_rope_in,
            common["kv_lens"],
            jnp.asarray(layout.full.reshape(-1)),
            common["cu_q_lens"],
            dist,
            rows,
            sm_scale=_SM_SCALE,
            k_scale=1.0,
            zero_rope=zero_rope,
        )
        caches["full"] = (full_nope, full_rope)
        outs, lses = [], []
        for rank in range(_DCP):
            nope_in, rope_in = caches[rank]
            out, lse, nope, rope = sparse_mla_attention_dcp(
                ql_nope,
                q_pe,
                new_kv_c,
                new_k_pe,
                nope_in,
                rope_in,
                common["kv_lens"],
                jnp.asarray(layout.stripe.reshape(-1)),
                common["cu_q_lens"],
                dist,
                rows,
                jnp.asarray([rank], jnp.int32),
                sm_scale=_SM_SCALE,
                k_scale=1.0,
                dcp_size=_DCP,
                zero_rope=zero_rope,
                owned_width=owned_width,
            )
            caches[rank] = (nope, rope)
            outs.append(np.asarray(out, np.float32))
            lses.append(np.asarray(lse, np.float32))
        got = _merge(outs, lses)
        want = np.asarray(want, np.float32)
        diff = np.abs(got - want)
        self.assertLess(diff.max(), _MAX_ABS_DIFF)
        self.assertLess(diff.mean(), _MEAN_ABS_DIFF)
        self._assert_stripes(layout, caches, kv_lens, zero_rope=zero_rope)

    def _assert_stripes(self, layout, caches, kv_lens, *, zero_rope=True):
        buf_indices = (0,) if zero_rope else (0, 1)
        for idx in buf_indices:
            full = np.asarray(caches["full"][idx]).reshape(layout.full_pages, _PAGE, -1)
            stripes = [
                np.asarray(caches[r][idx]).reshape(layout.stripe_pages, _PAGE, -1)
                for r in range(_DCP)
            ]
            for seq, kv_len in enumerate(kv_lens):
                for pos in range(kv_len):
                    rank, page, slot = layout.stripe_slot(seq, pos)
                    full_page = int(layout.full[seq, pos // _PAGE])
                    np.testing.assert_array_equal(
                        stripes[rank][page, slot], full[full_page, pos % _PAGE]
                    )

    def _run_sequence(self, *, zero_rope: bool, owned_width: int = 0):
        # First extend fills 2+ widened pages for seq 0 and <1 widened page for
        # seq 1 (so ranks 1-3 own none of seq 1's first keys). A second extend
        # over the cached prefix exercises reading history across stripes,
        # followed by a decode step.
        ext1_q = [_PAGE * _DCP * 2 + 70, 200]
        ext2_q = [190, _PAGE * _DCP + 45]
        ext2_kv = [a + b for a, b in zip(ext1_q, ext2_q)]
        dec_kv = [n + 1 for n in ext2_kv]
        layout = _Layout(dec_kv)
        caches = self._make_caches(layout, zero_rope=zero_rope)
        self._step(
            layout,
            caches,
            ext1_q,
            ext1_q,
            is_decode=False,
            seed=0,
            zero_rope=zero_rope,
            owned_width=owned_width,
        )
        self._step(
            layout,
            caches,
            ext2_q,
            ext2_kv,
            is_decode=False,
            seed=1,
            zero_rope=zero_rope,
            owned_width=owned_width,
        )
        self._step(
            layout,
            caches,
            [1] * len(ext1_q),
            dec_kv,
            is_decode=True,
            seed=2,
            zero_rope=zero_rope,
            owned_width=owned_width,
        )

    def test_extend_then_decode(self):
        self._run_sequence(zero_rope=True)

    def test_extend_then_decode_with_rope(self):
        self._run_sequence(zero_rope=False)

    def test_localize_topk_compact_left_matches_reference(self):
        rng = np.random.default_rng(123)
        for dcp_size, interleave_size, width in (
            (4, 128, 1),
            (4, 128, 17),
            (8, 128, 256),
            (8, 4, 256),
            (8, 128, 512),
            (8, 128, 2176),
            (3, 6, 31),
        ):
            with self.subTest(
                dcp_size=dcp_size, interleave_size=interleave_size, width=width
            ):
                rows = rng.integers(-1, 4096, size=(12, width), dtype=np.int32)
                # Force an all-padding row and an all-rank-0 row.
                rows[0, :] = -1
                rows[1, :] = np.arange(width, dtype=np.int32) % interleave_size
                for rank in range(dcp_size):
                    got, owns = localize_topk(
                        jnp.asarray(rows),
                        jnp.asarray(rank, jnp.int32),
                        dcp_size=dcp_size,
                        interleave_size=interleave_size,
                    )
                    got_np = np.asarray(got)
                    owns_np = np.asarray(owns)
                    for r in range(rows.shape[0]):
                        expected = [
                            (int(p) // (interleave_size * dcp_size)) * interleave_size
                            + int(p) % interleave_size
                            for p in rows[r]
                            if p >= 0 and (int(p) // interleave_size) % dcp_size == rank
                        ]
                        self.assertEqual(bool(owns_np[r]), len(expected) > 0)
                        padded = expected + [-1] * (width - len(expected))
                        np.testing.assert_array_equal(got_np[r], padded)

        # Direct compact_left edge check: width=1 with keep=False must yield -1.
        out = np.asarray(
            compact_left(
                jnp.asarray([[42], [7]], jnp.int32), jnp.asarray([[False], [True]])
            )
        )
        np.testing.assert_array_equal(out, np.array([[-1], [7]], dtype=np.int32))

        from jax.experimental.pallas import tpu as pltpu

        if pltpu.get_tpu_info().sparse_core is not None:
            # Verify compact_left_sc matches compact_left on edge, multi-wave,
            # and W=4096 (where dcp_topk_compact_tc falls back to localize_topk).
            for rows, width in ((2, 1), (12, 31), (70, 512), (16, 4096)):
                vals = jnp.asarray(
                    rng.integers(0, 4096, size=(rows, width), dtype=np.int32)
                )
                keep = jnp.asarray(rng.random((rows, width)) < 0.25)
                np.testing.assert_array_equal(
                    np.asarray(compact_left_sc(vals, keep)),
                    np.asarray(compact_left(vals, keep)),
                )

    def test_extend_then_decode_owned_width(self):
        # 64-aligned extend bucket so sparse_attention_owned_rows_dcp triggers.
        ext1_q = [128, 64]
        ext2_q = [64, 64]
        ext2_kv = [a + b for a, b in zip(ext1_q, ext2_q)]
        layout = _Layout(ext2_kv)
        caches = self._make_caches(layout, zero_rope=True)
        self._step(
            layout,
            caches,
            ext1_q,
            ext1_q,
            is_decode=False,
            seed=10,
            zero_rope=True,
            owned_width=128,
        )
        self._step(
            layout,
            caches,
            ext2_q,
            ext2_kv,
            is_decode=False,
            seed=11,
            zero_rope=True,
            owned_width=128,
        )

    def test_extend_owned_width_in_256_token_chunks(self):
        # A 512-token bucket runs the owned-rows pass in 256-token chunks; the
        # second chunk mixes both requests' tokens, whose owned counts differ,
        # and owned_width 128 sends most rows through overflow passes.
        ext_q = [384, 128]
        layout = _Layout(ext_q)
        caches = self._make_caches(layout, zero_rope=True)
        self._step(
            layout,
            caches,
            ext_q,
            ext_q,
            is_decode=False,
            seed=12,
            zero_rope=True,
            owned_width=128,
        )

    def test_owned_rows_512_lane_queries_match_zero_rope_lane(self):
        # gather_rope=False attends 512-lane queries against the nope latent
        # alone; with a zero rope lane on both sides the 640-lane path
        # (gather_rope=True over a zeroed rope cache) computes the same sums.
        rng = np.random.default_rng(13)
        # 40 padded tail rows: the 512-lane output leaves them undefined.
        tokens, real, width, passes, kv_len = 512, 472, 128, 2, 1024
        pages = kv_len // _PAGE
        nope_spec, rope_spec = _split_specs(pages + 1, _PAGE)  # page 0 unused
        nope = rng.integers(0, 256, size=nope_spec.shape, dtype=np.uint8)
        nope[(nope & 0x7F) == 0x7F] = 0  # no fp8 NaN bytes
        rope = jnp.zeros(rope_spec.shape, rope_spec.jax_dtype)
        rows = np.full((tokens, passes * width), -1, np.int32)
        for t in range(real):
            causal = kv_len - real + t + 1
            count = rng.integers(1, passes * width + 1)
            rows[t, :count] = np.sort(rng.permutation(causal)[:count])
        ql_nope = jnp.asarray(
            rng.normal(size=(tokens, _HEADS, NOPE_DIM)).astype(ml_dtypes.bfloat16)
        )
        q_pe = jnp.zeros((tokens, _HEADS, ROPE_DIM), jnp.bfloat16)
        args = (
            ql_nope,
            q_pe,
            jnp.asarray(nope.view(nope_spec.jax_dtype)),
            rope,
            jnp.asarray(rows),
            jnp.arange(1, pages + 1, dtype=jnp.int32),
            jnp.asarray([0, real], jnp.int32),
            jnp.asarray([0, 0, 1], jnp.int32),
        )
        kwargs = dict(sm_scale=_SM_SCALE, k_scale=1.0, width=width, chunk=256)
        out_640, lse_640 = sparse_attention_owned_rows_dcp(
            *args, gather_rope=True, **kwargs
        )
        out_512, lse_512 = sparse_attention_owned_rows_dcp(
            *args, gather_rope=False, **kwargs
        )
        self.assertEqual(out_512.shape[-1], NOPE_DIM)
        np.testing.assert_array_equal(
            np.asarray(out_512[:real], np.float32),
            np.asarray(out_640[:real, :, :NOPE_DIM], np.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(lse_512[:real]), np.asarray(lse_640[:real])
        )

    def test_dcp_topk_compact_tc_matches_localize_topk(self):
        self.assertTrue(
            dcp_topk_compact_tc_supported(
                (16, 2176), page_size=_PAGE, dcp_size=8, group=4
            )
        )
        self.assertFalse(
            dcp_topk_compact_tc_supported(
                (16, 4096), page_size=_PAGE, dcp_size=8, group=4
            )
        )
        rng = np.random.default_rng(77)
        num_tokens, width, kpool, dcp_size = 16, 256, 4, 4
        # Build realistic kpool=4 rows: full 4-token pools + open-pool tail (0..3).
        rows = np.full((num_tokens, width), -1, dtype=np.int32)
        for t in range(num_tokens):
            if t == 0:
                continue  # all-padding row
            n_pools = int(rng.integers(1, width // kpool - 1))
            pools = rng.choice(256, size=n_pools, replace=False)
            for j, p in enumerate(pools):
                rows[t, j * kpool : (j + 1) * kpool] = p * kpool + np.arange(kpool)
            tail_len = t % kpool
            if tail_len:
                base = 300 * kpool
                rows[t, n_pools * kpool : n_pools * kpool + tail_len] = (
                    base + np.arange(tail_len)
                )
        for rank in range(dcp_size):
            want, want_owns = localize_topk(
                jnp.asarray(rows),
                jnp.asarray(rank, jnp.int32),
                dcp_size=dcp_size,
                interleave_size=_PAGE,
            )
            got, got_owns = dcp_topk_compact_tc(
                jnp.asarray(rows),
                jnp.asarray([rank], jnp.int32),
                page_size=_PAGE,
                dcp_size=dcp_size,
                group=kpool,
                out_width=width,
            )
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
            np.testing.assert_array_equal(np.asarray(got_owns), np.asarray(want_owns))


if __name__ == "__main__":
    unittest.main()
