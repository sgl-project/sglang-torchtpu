# SPDX-License-Identifier: Apache-2.0
"""The pooled (kpool) DSA indexer step must select what a from-scratch reference selects.

The reference keeps each request's raw keys and gates as plain arrays and, at
every step, recompresses all closed pools, scores them and expands the choice;
the step under test pages its caches and closes pools incrementally across
prefill, decode and speculative-verify steps. Scoring runs on the StreamIndex
Pallas kernel, so this needs a TPU.
"""

import itertools
import os
import sys
import unittest
from functools import partial
from unittest import mock

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=120, suite="stage-a-test-tpu-unit", chips=1)

assert "jax" not in sys.modules
os.environ["JAX_PLATFORMS"] = "tpu"

import jax
import jax.numpy as jnp
import numpy as np

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention.pallas import dsa_kpool_topk as kp
from sglang_tpu.attention.pallas.kpool_compress import compress_and_store

# The kernel needs whole 128-token pages; TOPK keeps 16 of up to 128 pools.
D, HEADS, KPOOL, PAGE, PAGES_PER_SEQ, TOPK = 128, 8, 4, 128, 4, 64
NUM_PAGES = 2 * PAGES_PER_SEQ + 1
# Pools may swap only when their scores are within this fraction of the largest
# sum of |head terms|: the step compresses pools inside its graph, so a pool's
# FP8 record can round differently from the reference's (~1e-2), and the kernel
# weights heads in bf16 (~5e-3); signed head weights cancel in the sum.
SCORE_RTOL = 4e-2  # measured: p99 1.0%, max 2.5% over 381 prefill rows


def _ref_scores(keys, gates, ape, q, w, pos, weight_scale):
    """Reference (score, sum of |head terms|) of every closed pool for one query
    at sequence position pos."""
    pool_len = (pos + 1) // KPOOL
    pooled = []
    for p in range(pool_len):
        sl = slice(p * KPOOL, (p + 1) * KPOOL)
        c = kp.compress_pools(jnp.asarray(keys[sl]), jnp.asarray(gates[sl]), ape)
        k8, ks, _ = kp.quantize_ue8m0(c[None])
        pooled.append((np.asarray(k8[0].astype(jnp.float32)), float(ks[0, 0])))
    q_rot = kp.hadamard_rotate(jnp.asarray(q, jnp.bfloat16)).astype(jnp.bfloat16)
    q8, qs, _ = kp.quantize_ue8m0(q_rot)
    q8 = np.asarray(q8.astype(jnp.float32))
    ww = np.asarray(w) * np.asarray(qs)[:, 0] * weight_scale
    terms = [ww * np.maximum(q8 @ k, 0.0) * s for k, s in pooled]
    return (
        np.array([t.sum() for t in terms], np.float32),
        np.array([np.abs(t).sum() for t in terms], np.float32),
    )


class TestKpoolIndexerStep(CustomTestCase):
    def _check_row(self, row, ref, pos):
        scores, mags = ref
        pool_len = (pos + 1) // KPOOL
        n_pick = min(TOPK // KPOOL, pool_len)
        n = int((row >= 0).sum())
        # Selected positions form a prefix of the row.
        self.assertTrue((row[:n] >= 0).all() and (row[n:] == -1).all())
        hist, tail = row[: n_pick * KPOOL], row[n_pick * KPOOL : n]
        # The open pool's tokens follow the history.
        want_tail = [pool_len * KPOOL + j for j in range((pos + 1) % KPOOL)]
        self.assertEqual(sorted(tail.tolist()), want_tail, f"pos {pos} tail")
        groups = hist.reshape(n_pick, KPOOL)
        self.assertTrue(
            (groups == groups[:, :1] + np.arange(KPOOL)).all(), f"pos {pos}"
        )
        picked = groups[:, 0] // KPOOL
        self.assertEqual(len(set(picked.tolist())), n_pick, f"pos {pos} dup")
        self.assertTrue((picked < pool_len).all(), f"pos {pos} future pool")
        if n_pick < pool_len:
            kth = np.sort(scores)[::-1][n_pick - 1]
            tol = SCORE_RTOL * max(mags.max(), 1e-6)
            self.assertGreaterEqual(scores[picked].min(), kth - tol, f"pos {pos}")

    def test_matches_reference_over_prefill_decode_verify(self):
        rng = np.random.default_rng(0)
        ape = jnp.asarray(rng.normal(size=(KPOOL, D)).astype(np.float32))
        weight_scale = HEADS**-0.5 * D**-0.5
        step = jax.jit(
            lambda *a: kp.kpool_indexer_step(
                *a, weight_scale=weight_scale, topk=TOPK, kpool=KPOOL
            )
        )
        raw = jnp.zeros((NUM_PAGES, PAGE, 2 * D), jnp.bfloat16)
        pooled = jnp.zeros(
            (NUM_PAGES, PAGE // 16, 4, kp.pooled_record_bytes(D)), jnp.uint8
        )
        # Request r owns pages 1 + r * PAGES_PER_SEQ ...
        page_indices = jnp.asarray(
            [1 + r * PAGES_PER_SEQ + i for r in range(2) for i in range(PAGES_PER_SEQ)],
            jnp.int32,
        )
        hist = {r: ([], []) for r in range(2)}  # committed raw keys / gates
        lens = [0, 0]
        # (tokens per request, committed per request) for each forward. The
        # first is a chunked prefill (4096 rows > the kernel's 2048-row chunk).
        plan = [((301, 214), (301, 214)), ((1, 1), (1, 1)), ((1, 1), (1, 1))]
        plan += [((8, 8), (3, 8)), ((1, 1), (1, 1)), ((8, 8), (8, 2)), ((1, 1), (1, 1))]
        plan += [((1, 1), (1, 1))] * 6
        for new, keep in plan:
            n_tok = sum(new)
            pad = 4096 if n_tok > 32 else 32
            keys = rng.normal(size=(pad, D)).astype(np.float32)
            gates = rng.normal(size=(pad, D)).astype(np.float32)
            query = rng.normal(size=(pad, HEADS, D)).astype(np.float32)
            weights = rng.normal(size=(pad, HEADS)).astype(np.float32)
            kb = np.asarray(jnp.asarray(keys, jnp.bfloat16).astype(jnp.float32))
            gb = np.asarray(jnp.asarray(gates, jnp.bfloat16).astype(jnp.float32))
            kv_lens = jnp.asarray([lens[0] + new[0], lens[1] + new[1]], jnp.int32)
            cu = jnp.asarray([0, new[0], n_tok], jnp.int32)
            out, raw, pooled = step(
                jnp.asarray(query, jnp.bfloat16),
                jnp.asarray(keys, jnp.bfloat16),
                jnp.asarray(gates, jnp.bfloat16),
                jnp.asarray(weights),
                ape,
                raw,
                pooled,
                kv_lens,
                page_indices,
                cu,
                jnp.asarray([0, 0, 2], jnp.int32),
            )
            out = np.asarray(out)
            t = 0
            for r in range(2):
                ks, gs = hist[r]
                win_k = ks + list(kb[t : t + new[r]])
                win_g = gs + list(gb[t : t + new[r]])
                for i in range(new[r]):
                    pos = lens[r] + i
                    ref = _ref_scores(
                        np.stack(win_k[: pos + 1]),
                        np.stack(win_g[: pos + 1]),
                        ape,
                        query[t + i],
                        weights[t + i],
                        pos,
                        weight_scale,
                    )
                    self._check_row(out[t + i], ref, pos)
                # Keep only the accepted tokens, as a verify step would.
                hist[r] = (win_k[: lens[r] + keep[r]], win_g[: lens[r] + keep[r]])
                lens[r] += keep[r]
                t += new[r]
            self.assertTrue((out[n_tok:] == -1).all())

    def test_row_chunked_prefill_matches_one_pass(self):
        # A long prefill row-chunks the scores (here forced at a small context);
        # chunking must not change the selection.
        tokens, context, topk = 2 * kp._CHUNK_TOKENS, 8192, 2048
        pages = context // PAGE
        rng = np.random.default_rng(1)

        def f(*shape, dtype=jnp.bfloat16):
            return jnp.asarray(rng.standard_normal(shape), jnp.float32).astype(dtype)

        args = (
            f(tokens, HEADS, D),
            f(tokens, D),
            f(tokens, D),
            f(tokens, HEADS, dtype=jnp.float32),
            f(KPOOL, D, dtype=jnp.float32),
            jnp.zeros((pages + 1, PAGE, 2 * D), jnp.bfloat16),
            jnp.zeros((pages + 1, PAGE // 16, 4, kp.pooled_record_bytes(D)), jnp.uint8),
            jnp.asarray([context], jnp.int32),
            jnp.asarray(1 + np.arange(pages), jnp.int32),
            jnp.asarray([0, tokens], jnp.int32),
            jnp.asarray([0, 0, 1], jnp.int32),
        )
        outs = []
        default = kp._MAX_UNCHUNKED_SCORE_BYTES
        for threshold in (1 << 62, 0):
            kp._MAX_UNCHUNKED_SCORE_BYTES = threshold
            try:
                step = jax.jit(
                    lambda *a: kp.kpool_indexer_step(
                        *a, weight_scale=1.0, topk=topk, kpool=KPOOL
                    )[0]
                )
                outs.append(np.asarray(step(*args)))
            finally:
                kp._MAX_UNCHUNKED_SCORE_BYTES = default
        np.testing.assert_array_equal(outs[1], outs[0])

    def test_token_split_matches_unsplit(self):
        # The DSA indexer token split on one device: every rank's window
        # (R = ceil(T / tp) rounded up to 8 rows, as the backend splits) picks
        # pools; put together in rank order and expanded, they must be the
        # unsplit rows bit for bit. Two 4096-token prefill chunks (the second
        # scores against the first's pools), one and two requests, with
        # padding rows in the bucket.
        tokens, topk, width = 4096, 2048, 2176
        rng = np.random.default_rng(2)

        def f(*shape, dtype=jnp.bfloat16):
            return jnp.asarray(rng.standard_normal(shape), jnp.float32).astype(dtype)

        def run(args, **kw):
            return jax.jit(
                lambda *a: kp.kpool_indexer_step(
                    *a,
                    weight_scale=1.0,
                    topk=topk,
                    kpool=KPOOL,
                    out_width=width,
                    **kw,
                )
            )(*args)

        for new in ((tokens,), (2500, 1000)):
            num_seqs = len(new)
            pages_per_seq = 2 * tokens // PAGE
            pages = jnp.asarray(1 + np.arange(num_seqs * pages_per_seq), jnp.int32)
            raw = jnp.zeros((num_seqs * pages_per_seq + 1, PAGE, 2 * D), jnp.bfloat16)
            pooled = jnp.zeros(
                (
                    num_seqs * pages_per_seq + 1,
                    PAGE // 16,
                    4,
                    kp.pooled_record_bytes(D),
                ),
                jnp.uint8,
            )
            cu = jnp.asarray(np.concatenate([[0], np.cumsum(new)]), jnp.int32)
            dist = jnp.asarray([0, 0, num_seqs], jnp.int32)
            for chunk in range(2):
                kv_lens = jnp.asarray([(chunk + 1) * n for n in new], jnp.int32)
                args = [
                    f(tokens, HEADS, D),
                    f(tokens, D),
                    f(tokens, D),
                    f(tokens, HEADS, dtype=jnp.float32),
                    f(KPOOL, D, dtype=jnp.float32),
                    raw,
                    pooled,
                    kv_lens,
                    pages,
                    cu,
                    dist,
                ]
                full, raw_next, pooled_next = run(args)
                full = np.asarray(full)
                for tp in (8, 4):
                    rows = -(-tokens // tp)
                    rows = -(-rows // 8) * 8
                    with self.subTest(new=new, chunk=chunk, tp=tp):
                        slices = []
                        for rank in range(tp):
                            picked, raw_r, pooled_r = run(
                                args,
                                row_start=jnp.asarray([rank * rows], jnp.int32),
                                row_count=rows,
                            )
                            self.assertEqual(picked.shape, (rows, topk // KPOOL))
                            # Every rank stores the same caches as unsplit.
                            np.testing.assert_array_equal(
                                np.asarray(pooled_r), np.asarray(pooled_next)
                            )
                            # The attention token split expands its own slice.
                            window = kp.kpool_expand_rows(
                                picked,
                                kv_lens,
                                cu,
                                dist,
                                topk=topk,
                                kpool=KPOOL,
                                out_width=width,
                                row_start=jnp.asarray([rank * rows], jnp.int32),
                            )
                            want = full[rank * rows : (rank + 1) * rows]
                            np.testing.assert_array_equal(
                                np.asarray(window)[: len(want)], want
                            )
                            np.testing.assert_array_equal(
                                np.asarray(window)[len(want) :], -1
                            )
                            slices.append(np.asarray(picked))
                        picked = np.concatenate(slices)
                        np.testing.assert_array_equal(picked[tokens:], -1)
                        split = kp.kpool_expand_rows(
                            jnp.asarray(picked[:tokens]),
                            kv_lens,
                            cu,
                            dist,
                            topk=topk,
                            kpool=KPOOL,
                            out_width=width,
                        )
                        np.testing.assert_array_equal(np.asarray(split), full)
                # Padding rows of the bucket select nothing.
                self.assertTrue((full[sum(new) :] == -1).all())
                raw, pooled = raw_next, pooled_next

    def _verify_batch(self, lens, dqs, topk, width, pages_per_seq=16, dead=0):
        """Prefill requests of ``lens`` tokens, then one verify step of ``dqs``
        rows each, in a bucket with ``dead`` more request slots (length 3, no
        rows). Returns (run, verify args, unsplit rows, pooled cache after)."""
        live = len(lens)
        num_seqs = live + dead
        rng = np.random.default_rng(3)

        def f(*shape, dtype=jnp.bfloat16):
            return jnp.asarray(rng.standard_normal(shape), jnp.float32).astype(dtype)

        def run(args, step=kp.kpool_indexer_step, **kw):
            return jax.jit(
                lambda *a: step(*a, weight_scale=1.0, topk=topk, kpool=KPOOL, **kw)
            )(*args)

        pages = jnp.asarray(1 + np.arange(num_seqs * pages_per_seq), jnp.int32)
        raw = jnp.zeros((num_seqs * pages_per_seq + 1, PAGE, 2 * D), jnp.bfloat16)
        pooled = jnp.zeros(
            (num_seqs * pages_per_seq + 1, PAGE // 16, 4, kp.pooled_record_bytes(D)),
            jnp.uint8,
        )
        # Prefill every request's prompt in one 16384-token bucket.
        tokens = 16384
        cu = np.concatenate([[0], np.cumsum(lens)])
        cu = jnp.asarray(np.pad(cu, (0, dead), mode="edge"), jnp.int32)
        prefill = [
            f(tokens, HEADS, D),
            f(tokens, D),
            f(tokens, D),
            f(tokens, HEADS, dtype=jnp.float32),
            f(KPOOL, D, dtype=jnp.float32),
            raw,
            pooled,
            jnp.asarray(np.pad(lens, (0, dead)), jnp.int32),
            pages,
            cu,
            jnp.asarray([0, 0, live], jnp.int32),
        ]
        _, raw, pooled = run(prefill, out_width=width)
        # Verify: dqs rows per request, every request in the decode range; the
        # dead slots' rows pad the bucket.
        tokens = dqs * num_seqs
        args = [
            f(tokens, HEADS, D),
            f(tokens, D),
            f(tokens, D),
            f(tokens, HEADS, dtype=jnp.float32),
            prefill[4],
            raw,
            pooled,
            jnp.asarray(
                np.pad(np.asarray(lens) + dqs, (0, dead), constant_values=3),
                jnp.int32,
            ),
            pages,
            jnp.asarray(dqs * np.minimum(np.arange(num_seqs + 1), live), jnp.int32),
            jnp.asarray([live] * 3, jnp.int32),
        ]
        full, _, pooled_next = run(args, out_width=width, decode_query_size=dqs)
        return run, args, np.asarray(full), pooled_next

    def test_verify_token_split_matches_unsplit(self):
        # The token split of a speculative-verify batch (4 rows per request) on
        # one device: every rank's window of whole requests, at least 9 rows,
        # put together in rank order and expanded, must be the unsplit rows bit
        # for bit. Eight requests prefill to different lengths, then each
        # verifies 4 tokens.
        dqs, topk, width = 4, 256, 256 + KPOOL - 1
        lens = [300, 2000, 77, 1500, 900, 1024, 640, 1800]
        run, args, full, pooled_next = self._verify_batch(lens, dqs, topk, width)
        tokens = dqs * len(lens)
        kv_lens, cu, dist = args[7], args[9], args[10]
        rows = 12  # _verify_split_rows: 32 verify rows at TP8 and TP4
        for tp in (8, 4):
            with self.subTest(tp=tp):
                slices = []
                for rank in range(tp):
                    picked, _, pooled_r = run(
                        args,
                        decode_query_size=dqs,
                        row_start=jnp.asarray([rank * rows], jnp.int32),
                        row_count=rows,
                    )
                    np.testing.assert_array_equal(
                        np.asarray(pooled_r), np.asarray(pooled_next)
                    )
                    slices.append(np.asarray(picked))
                picked = np.concatenate(slices)
                np.testing.assert_array_equal(picked[tokens:], -1)
                split = kp.kpool_expand_rows(
                    jnp.asarray(picked[:tokens]),
                    kv_lens,
                    cu,
                    dist,
                    topk=topk,
                    kpool=KPOOL,
                    out_width=width,
                )
                np.testing.assert_array_equal(np.asarray(split), full)
                # Without the verify layout the split scores other rows.
                if tp == 8:
                    wrong, _, _ = run(
                        args,
                        row_start=jnp.asarray([0], jnp.int32),
                        row_count=rows,
                    )
                    self.assertFalse(np.array_equal(np.asarray(wrong), slices[0]))

    def test_verify_context_split_matches_unsplit(self):
        # The context split of a verify batch on one device: every rank scores
        # its page slices of the requests; the sum of the ranks' packed slices
        # (the all-reduce), merged, must be the unsplit rows bit for bit. With
        # cuts at blocks of 8 pages less a 1-page margin, at blocks of 4 pages,
        # then at any page: those lengths put a cut right before a request's
        # last page holding fewer than dqs - 1 tokens, where the rows see fewer
        # of the slice's pools than it has, at each dqs and tp. 7 rows per
        # request see one pool past a slice's end.
        topk, width = 256, 256 + KPOOL - 1
        # (lens, block pages, margin pages, dead request slots of the bucket)
        cases = (
            ([300, 2000, 77, 1500, 900, 128, 640, 1800], 8, 1, 0),
            ([300, 2000, 77, 1500, 900, 128, 640, 1800], 4, 0, 0),
            ([1213, 125, 725, 1260, 1527, 637, 1, 1405], 1, 0, 0),
            ([300, 2000, 77, 1500, 900, 128], 8, 1, 2),
        )
        for (lens, block, margin, dead), dqs in itertools.product(cases, (4, 7)):
            run, args, full, pooled_next = self._verify_batch(
                lens, dqs, topk, width, dead=dead
            )
            kv_lens, cu, dist = args[7], args[9], args[10]
            for tp in (8, 4):
                with self.subTest(
                    block=block, margin=margin, dead=dead, dqs=dqs, tp=tp
                ):
                    bounds = kp.context_split_bounds(
                        kv_lens,
                        dist,
                        num_ranks=tp,
                        page_size=PAGE,
                        block_pages=block,
                        margin_pages=margin,
                    )
                    slices = []
                    for rank in range(tp):
                        packed, _, pooled_r = run(
                            [*args[:11], bounds, jnp.asarray([rank], jnp.int32)],
                            step=kp.kpool_indexer_context_slice,
                            decode_query_size=dqs,
                        )
                        np.testing.assert_array_equal(
                            np.asarray(pooled_r), np.asarray(pooled_next)
                        )
                        slices.append(packed)
                    merged = partial(
                        kp.kpool_merge_context_slices,
                        bounds=bounds,
                        kv_lens=kv_lens,
                        cu_q_lens=cu,
                        distribution=dist,
                        topk=topk,
                        kpool=KPOOL,
                        out_width=width,
                    )
                    np.testing.assert_array_equal(np.asarray(merged(sum(slices))), full)
                    # A rank's slices missing from the sum change the rows.
                    self.assertFalse(
                        np.array_equal(np.asarray(merged(sum(slices[1:]))), full)
                    )
                    # The one-shot slot gather: each rank's slot range from
                    # it, the slots outside every range left as garbage, merges
                    # to the same rows.
                    start, count = np.asarray(kp.context_split_slot_ranges(bounds))
                    gathered = np.full(slices[0].shape, 0x7F7F7F7F, np.int32)
                    owned = np.zeros(len(gathered), np.int32)
                    for rank in range(tp):
                        mine = slice(start[rank], start[rank] + count[rank])
                        gathered[mine] = np.asarray(slices[rank])[mine]
                        owned[mine] += 1
                        rest = np.ones(len(gathered), bool)
                        rest[mine] = False
                        np.testing.assert_array_equal(np.asarray(slices[rank])[rest], 0)
                    self.assertLessEqual(owned.max(), 1)  # ranges do not overlap
                    np.testing.assert_array_equal(
                        np.asarray(merged(jnp.asarray(gathered))), full
                    )

    def test_context_split_balances_blocks(self):
        # Every rank's slices cost it one decode block per started block: at
        # the c32 capture (j-b2cbc085: 6 live requests of 3k-258k tokens, any
        # slot order) no rank scores more than ceil(blocks / ranks) of them,
        # and at c4 (one 518k-token request, 7 rows) the rows' pools past a
        # slice stay inside its last block. Cuts at equal page counts gave 8
        # and 5.
        def max_blocks(lens, dqs, slots):
            kv = np.zeros(slots, np.int64)
            kv[: len(lens)] = lens
            block, margin = kp.context_split_granularity(PAGE, KPOOL, dqs, 8)
            self.assertEqual((block, margin), (128, int(dqs > 4)))
            bounds = np.asarray(
                kp.context_split_bounds(
                    jnp.asarray(kv, jnp.int32),
                    jnp.asarray([0, 0, len(lens)], jnp.int32),
                    num_ranks=8,
                    page_size=PAGE,
                    block_pages=block,
                    margin_pages=margin,
                )
            )
            pages = -(-kv // PAGE)
            np.testing.assert_array_equal(bounds[0], 0)
            np.testing.assert_array_equal(bounds[-1], pages)
            self.assertTrue((np.diff(bounds, axis=0) >= 0).all())
            lo, hi = bounds[:-1], bounds[1:]
            # Rows see the slice plus dqs - 1 tokens unless it ends the request.
            tokens = np.minimum(kv - lo * PAGE, (hi - lo) * PAGE + dqs - 1)
            steps = np.where(
                hi > lo, -(-(tokens // KPOOL) // (block * PAGE // KPOOL)), 0
            )
            return int(steps.sum(axis=1).max())

        with mock.patch.dict(os.environ, {"SGLANG_TPU_GLM_FLASH_PAGE_TABLE_HBM": "1"}):
            c32 = [3077, 57106, 68615, 116670, 138428, 258174]
            for order in list(itertools.permutations(c32))[::12]:
                with self.subTest(order=order):
                    self.assertLessEqual(max_blocks(list(order), 4, 8), 6)
            self.assertEqual(max_blocks([518272], 7, 1), 4)

    def test_prefill_raw_cache_matches_the_row_scatter(self):
        # Three requests (mid-page, whole-page, and empty prefix) plus bucket
        # padding on a large cache so the page-wise write runs.
        tokens, pages_per_seq, num_pages = 4096, 16, 1280
        prefix, new = (77, 2 * PAGE, 0), (1500, 700, 1203)
        self.assertTrue(
            kp._should_use_page_write(tokens, len(new), num_pages, PAGE, 2 * D)
        )
        rng = np.random.default_rng(3)

        def f(*shape, dtype=jnp.bfloat16):
            return jnp.asarray(rng.standard_normal(shape), jnp.float32).astype(dtype)

        key, gate, raw = f(tokens, D), f(tokens, D), f(num_pages, PAGE, 2 * D)
        pooled = jnp.zeros(
            (num_pages, PAGE // 16, 4, kp.pooled_record_bytes(D)), jnp.uint8
        )
        kv_lens = jnp.asarray(np.add(prefix, new), jnp.int32)
        pages = 1 + rng.permutation(num_pages - 1)[: len(new) * pages_per_seq]
        pages = jnp.asarray(pages, jnp.int32)
        cu = jnp.asarray(np.concatenate([[0], np.cumsum(new)]), jnp.int32)
        dist = jnp.asarray([0, 0, len(new)], jnp.int32)
        _, got, _ = jax.jit(
            lambda *a: kp.kpool_indexer_step(
                *a, weight_scale=1.0, topk=TOPK, kpool=KPOOL
            )
        )(
            f(tokens, HEADS, D),
            key,
            gate,
            f(tokens, HEADS, dtype=jnp.float32),
            f(KPOOL, D, dtype=jnp.float32),
            raw,
            pooled,
            kv_lens,
            pages,
            cu,
            dist,
        )
        req, pos, valid = kp._token_rows(kv_lens, cu, dist, tokens)
        page, slot = kp._page_slot(
            req,
            pos,
            page_indices=pages,
            num_seqs=len(new),
            page_size=PAGE,
            num_pages=num_pages,
            valid=valid,
        )
        want = raw.at[page, slot].set(jnp.concatenate([key, gate], -1), mode="drop")
        np.testing.assert_array_equal(
            np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
        )

    def test_page_write_cost_model_gate(self):
        dim = 2 * D
        self.assertTrue(kp._should_use_page_write(8192, 64, 5121, PAGE, dim))
        self.assertTrue(kp._should_use_page_write(1024, 64, 1056, PAGE, dim))
        self.assertTrue(kp._should_use_page_write(512, 64, 5121, PAGE, dim))
        self.assertTrue(kp._should_use_page_write(256, 16, 5121, PAGE, dim))
        self.assertTrue(kp._should_use_page_write(1024, 8, 528, PAGE, dim))
        self.assertFalse(kp._should_use_page_write(0, 1, 5121, PAGE, dim))
        self.assertFalse(kp._should_use_page_write(16, 1, 5121, PAGE, dim))
        self.assertFalse(kp._should_use_page_write(64, 64, 5121, PAGE, dim))
        self.assertFalse(kp._should_use_page_write(256, 64, 5121, PAGE, dim))
        self.assertFalse(kp._should_use_page_write(4096, 64, 512, PAGE, dim))
        self.assertFalse(kp._should_use_page_write(8192, 128, 1024, PAGE, dim))
        self.assertFalse(kp._should_use_page_write(8192, 2, 240, PAGE, dim))
        self.assertFalse(kp._should_use_page_write(1024, 256, 5121, PAGE, dim))
        self.assertFalse(kp._should_use_page_write(16384, 2, 260, PAGE, dim))


def _scatter_pools(raw, old, ape, lens, pages, cu, distribution, tokens):
    """The generic gather/compress/scatter pooling that the fused writer replaces."""
    req, pos, valid = kp._token_rows(lens, cu, distribution, tokens)
    closing = valid & (pos % KPOOL == KPOOL - 1)
    member = jnp.maximum(pos[:, None] - 3 + jnp.arange(KPOOL)[None, :], 0)
    loc = {
        "page_indices": pages,
        "num_seqs": lens.shape[0],
        "page_size": raw.shape[1],
        "num_pages": raw.shape[0],
    }
    page, slot = kp._page_slot(
        jnp.broadcast_to(req[:, None], member.shape),
        member,
        valid=jnp.broadcast_to(closing[:, None], member.shape),
        **loc,
    )
    rows = raw[jnp.minimum(page, raw.shape[0] - 1), slot]
    pooled = kp.compress_pools(rows[..., :D], rows[..., D:], ape)
    records = kp._pool_records(pooled, kp.pooled_record_bytes(D))
    page, slot = kp._page_slot(req, member[:, 0], valid=closing, **loc)
    record = slot // KPOOL
    return old.at[page, record // 4, record % 4].set(records, mode="drop")


class TestFusedPooling(CustomTestCase):
    def test_writes_the_same_cache_bytes_as_the_generic_scatter(self):
        # (name, start, new tokens per request, token bucket, mode); page edges
        # sit at p-1/p and 4p-1/4p for page size p.
        def cases(p):
            return [
                # 128 new tokens per request: the streaming schedule.
                ("full_pages", [0, 0], [p, p], 2 * p, "random"),
                ("raw_page_boundary", [p - 4, 4 * p - 4], [12, 8], 32, "random"),
                (
                    "fourth_page_boundary",
                    [4 * p - 8, 4 * p - 4],
                    [20, 12],
                    32,
                    "random",
                ),
                ("decode_close", [3, p + 3], [1, 1], 32, "random"),
                ("partial_quad", [4, p + 4], [8, 8], 32, "random"),
                ("inactive_request", [3, 0], [1, 0], 32, "random"),
                ("nonfinite", [0, 0], [16, 16], 32, "nonfinite"),
                # Two requests write distinct records of one physical quad.
                ("shared_quad", [0, 4], [4, 4], 32, "shared"),
                ("decode_shared_quad", [3, 7], [1, 1], 32, "shared"),
                ("verify_page_boundary", [p - 1, 4 * p - 1], [6, 6], 32, "random"),
                ("verify_mixed_q", [p - 3, 4 * p - 1], [3, 9], 32, "random"),
            ]

        ref = jax.jit(_scatter_pools, static_argnums=(7,))
        for page_size in (64, 128, 256):
            for i, (name, start, new, tokens, mode) in enumerate(cases(page_size)):
                with self.subTest(name=name, page_size=page_size):
                    rng = np.random.default_rng(1024 + i)
                    raw = rng.normal(size=(17, page_size, 2 * D)).astype(np.float32)
                    old = rng.integers(
                        0, 256, (17, page_size // 16, 4, 2 * D), dtype=np.uint8
                    )
                    pages = rng.permutation(np.arange(1, 17)).astype(np.int32)
                    if mode == "shared":
                        pages[8] = pages[0]
                    elif mode == "nonfinite":
                        raw[pages[0], 0, 0] = np.nan
                        raw[pages[0], 4, 0] = np.inf
                        raw[pages[0], 8, 0] = -np.inf
                    active = 1 if new[1] == 0 else 2
                    args = (
                        jnp.asarray(raw, jnp.bfloat16),
                        jnp.asarray(old),
                        jnp.asarray(rng.normal(size=(KPOOL, D)), jnp.float32),
                        jnp.asarray(np.array(start) + np.array(new), jnp.int32),
                        jnp.asarray(pages),
                        jnp.asarray([0, new[0], sum(new)], jnp.int32),
                        jnp.asarray([0, 0, active], jnp.int32),
                        tokens,
                    )
                    expected = np.asarray(ref(*args))
                    # The token-bucket bound and the exact per-request bound can
                    # pick different schedules; both must write the same bytes,
                    # including untouched records and record padding.
                    for bound in (None, max(new)):
                        fused = jax.jit(
                            partial(compress_and_store, max_query_length=bound),
                            static_argnums=(7,),
                        )
                        np.testing.assert_array_equal(
                            np.asarray(fused(*args)), expected
                        )

    def test_extending_a_shared_prefix_leaves_its_pages_untouched(self):
        """A request that extends a radix-cached prefix must not write the pooled
        records of the prefix's pages: other requests read them on later hits."""
        page_size, shared = 128, 4
        start = shared * page_size
        # 48 new tokens take the short schedule, 512 the streaming one.
        for new in (48, 512):
            rng = np.random.default_rng(new)
            raw = rng.normal(size=(17, page_size, 2 * D)).astype(np.float32)
            old = rng.integers(0, 256, (17, page_size // 16, 4, 2 * D), dtype=np.uint8)
            # The request's first `shared` pages hold the cached prefix.
            pages = rng.permutation(np.arange(1, 17)).astype(np.int32)
            args = (
                jnp.asarray(raw, jnp.bfloat16),
                jnp.asarray(old),
                jnp.asarray(rng.normal(size=(KPOOL, D)), jnp.float32),
                jnp.asarray([start + new, 0], jnp.int32),
                jnp.asarray(pages),
                jnp.asarray([0, new, new], jnp.int32),
                jnp.asarray([0, 0, 1], jnp.int32),
                new,
            )
            for name, writer in (
                ("generic", _scatter_pools),
                ("fused", compress_and_store),
            ):
                with self.subTest(new=new, writer=name):
                    out = np.asarray(jax.jit(writer, static_argnums=(7,))(*args))
                    prefix, own = pages[:shared], pages[shared]
                    np.testing.assert_array_equal(out[prefix], old[prefix])
                    self.assertFalse(np.array_equal(out[own], old[own]))

    def test_raw_ring_matches_paged_raw(self):
        """With raw rows in a per-request ring that wraps, every step must select
        and pool exactly what the paged raw layout does: an open pool that spans
        steps (and a rejected verify tail) is read back from the ring."""
        ring, slots = 3, (2, 5)  # 3 pages >= ceil((130 + 3) / 128) + 1
        rng = np.random.default_rng(7)
        ape = jnp.asarray(rng.normal(size=(KPOOL, D)).astype(np.float32))
        common = dict(weight_scale=0.01, topk=TOPK, kpool=KPOOL)
        steps = {
            "paged": jax.jit(lambda *a: kp.kpool_indexer_step(*a, **common)),
            "ring": jax.jit(
                lambda *a, base: kp.kpool_indexer_step(
                    *a, **common, raw_page_base=base, raw_ring_pages_cnt=ring
                )
            ),
        }
        pages = 6  # a request reaches 5 pages, so a 3-page ring wraps
        page_indices = jnp.asarray(
            [1 + r * pages + i for r in range(2) for i in range(pages)], jnp.int32
        )
        num_pages = 2 * pages + 1
        pooled0 = jnp.zeros(
            (num_pages, PAGE // 16, 4, kp.pooled_record_bytes(D)), jnp.uint8
        )
        layouts = {
            "paged": {},
            "ring": {"base": jnp.asarray([s * ring for s in slots], jnp.int32)},
        }
        state = {
            "paged": [jnp.zeros((num_pages, PAGE, 2 * D), jnp.bfloat16), pooled0],
            "ring": [jnp.zeros((6 * ring, PAGE, 2 * D), jnp.bfloat16), pooled0],
        }
        lens = [0, 0]
        # (tokens per request, committed per request): ragged prefill chunks that
        # end mid-pool, decode, and verify steps whose rejected tail is rewritten.
        plan = [((130, 101), (130, 101)), ((126, 130), (126, 130))]
        plan += [((1, 1), (1, 1)), ((8, 8), (3, 8)), ((1, 1), (1, 1))]
        plan += [((130, 127), (130, 127)), ((8, 8), (8, 2)), ((1, 1), (1, 1))]
        plan += [((129, 130), (129, 130)), ((1, 1), (1, 1))]
        for new, keep in plan:
            n_tok = sum(new)
            pad = 512 if n_tok > 32 else 32
            args = (
                jnp.asarray(rng.normal(size=(pad, HEADS, D)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(pad, D)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(pad, D)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(pad, HEADS)), jnp.float32),
                ape,
            )
            meta = (
                jnp.asarray([lens[0] + new[0], lens[1] + new[1]], jnp.int32),
                page_indices,
                jnp.asarray([0, new[0], n_tok], jnp.int32),
                jnp.asarray([0, 0, 2], jnp.int32),
            )
            outs = {}
            for name, layout in layouts.items():
                raw, pooled = state[name]
                out, raw, pooled = steps[name](*args, raw, pooled, *meta, **layout)
                state[name] = [raw, pooled]
                outs[name] = np.asarray(out)
            with self.subTest(lens=tuple(lens), new=new):
                np.testing.assert_array_equal(outs["ring"], outs["paged"])
                np.testing.assert_array_equal(
                    np.asarray(state["ring"][1]), np.asarray(state["paged"][1])
                )
            lens = [lens[r] + keep[r] for r in range(2)]


if __name__ == "__main__":
    unittest.main()
