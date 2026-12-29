# SPDX-License-Identifier: Apache-2.0
"""A latent cache sharded by page: the ranks' partial sparse-MLA steps, merged,
must match the unsharded step, and each rank's cache must hold its pages only.
The same holds for the GLM LoopLM later-cycle dual bank (cycle 0's top-k bank
plus the layer's own window).

One TPU plays every rank of a group: each attends the group's heads over its
own candidates from its own cache, as serving does after the query all-gather.
The role is a device value, so every rank runs one compiled program.
"""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=150, suite="stage-a-test-tpu-unit", chips=1)

assert "jax" not in sys.modules
os.environ["JAX_PLATFORMS"] = "tpu"

import unittest

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention.pallas.mla_sparse import kv_shard
from sglang_tpu.attention.pallas.mla_sparse_fused import (
    _store_step,
    sparse_mla_attention_fused,
    sparse_mla_attention_kv_shard,
    sparse_mla_loop_dual_bank,
    sparse_mla_loop_dual_bank_kv_shard,
)

PAGE, PPS = 128, 4
NUM_PAGES = 1 + 3 * PPS
SM_SCALE = float(256**-0.5)
WINDOW = 128
# Merging bf16-rounded partials adds about one bf16 step (the measured gap
# between the sparse and dense kernels in test_mla_sparse_fused is 0.016).
MAX_ABS, MEAN_ABS = 0.05, 0.003


def _caches(pages):
    return (
        jnp.zeros((pages, PAGE, 4, 128), jnp.uint8),
        jnp.zeros((pages, PAGE // 4, 4, 128), jnp.uint8),
    )


def _shard_caches(full, shards, role):
    """This rank's cache cut from a whole one: page id g at g // shards."""
    owned = np.arange(role, NUM_PAGES, shards)
    pages = kv_shard.mla_shard_pages(NUM_PAGES, shards)
    out = []
    for buf in full:
        local = np.zeros((pages,) + buf.shape[1:], np.uint8)
        local[owned // shards] = np.asarray(buf)[owned]
        out.append(jnp.asarray(local))
    return tuple(out)


def _role(role):
    return jnp.asarray([role], jnp.int32)


def _assert_holds_own_pages(local, full, shards, role):
    for g in range(1, NUM_PAGES):
        if g % shards == role:
            np.testing.assert_array_equal(
                np.asarray(local[g // shards]), np.asarray(full[g])
            )


def _assert_close(test, got, want):
    diff = np.abs(np.asarray(got, np.float32) - np.asarray(want, np.float32))
    test.assertLess(float(diff.max()), MAX_ABS)
    test.assertLess(float(diff.mean()), MEAN_ABS)


def _pooled_rows(rng, lens, cu, width, kpool, topk):
    """Pooled-indexer rows: up to topk // kpool closed pools, then the open pool."""
    rows = np.full((cu[-1], width), -1, np.int32)
    for r, n in enumerate(lens):
        for i in range(n):
            pos, t = i, cu[r] + i
            closed = (pos + 1) // kpool
            pick = rng.choice(closed, size=min(closed, topk // kpool), replace=False)
            toks = [p * kpool + j for p in sorted(pick) for j in range(kpool)]
            toks += list(range(closed * kpool, pos + 1))
            rows[t, : len(toks)] = toks
    return rows


class TestMlaKvShardKernel(CustomTestCase):
    def _check_attention(self, *, heads, kpool, topk, shards):
        rng = np.random.default_rng(0)
        lens = [300, 213]
        cu = np.array([0, lens[0], sum(lens)], np.int32)
        tokens = int(cu[-1])
        # Page ids interleave owners irregularly, as the allocator's do.
        page_indices = jnp.asarray(
            rng.permutation(np.arange(1, NUM_PAGES))[: 2 * PPS], jnp.int32
        )
        args = (
            jnp.asarray(rng.normal(size=(tokens, heads, 512)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(tokens, heads, 64)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(tokens, 512)).astype(ml_dtypes.float8_e4m3fn)),
            jnp.asarray(rng.normal(size=(tokens, 64)).astype(ml_dtypes.float8_e4m3fn)),
        )
        meta = (jnp.asarray(lens, jnp.int32), page_indices, jnp.asarray(cu))
        dist = jnp.asarray([0, 0, 2], jnp.int32)
        rows = jnp.asarray(_pooled_rows(rng, lens, cu, topk + kpool - 1, kpool, topk))

        want, full_nope, _ = jax.jit(
            lambda *a: sparse_mla_attention_fused(*a, sm_scale=SM_SCALE, k_scale=1.0)
        )(*args, *_caches(NUM_PAGES), *meta, dist, rows)

        step = jax.jit(
            lambda *a: sparse_mla_attention_kv_shard(
                *a, sm_scale=SM_SCALE, k_scale=1.0, shards=shards, kpool=kpool
            )
        )
        outs, lses = [], []
        for role in range(shards):
            local = _caches(kv_shard.mla_shard_pages(NUM_PAGES, shards))
            out, lse, nope, _ = step(*args, *local, *meta, dist, rows, _role(role))
            outs.append(out.astype(jnp.float32))
            lses.append(lse)
            _assert_holds_own_pages(nope, full_nope, shards, role)
        got = kv_shard.merge_partials(jnp.stack(outs), jnp.stack(lses))
        _assert_close(self, got, want)

    def test_pooled_rows_merged_shards_match_unsharded(self):
        self._check_attention(heads=16, kpool=4, topk=64, shards=2)

    def test_plain_rows_all_heads_merged_shards_match_unsharded(self):
        # The serving shape: 64 heads per call after the query all-gather.
        self._check_attention(heads=64, kpool=1, topk=256, shards=4)

    def test_dual_bank_merged_shards_match_unsharded(self):
        heads, topk = 64, 2048
        rng = np.random.default_rng(1)
        # seq 0 extends 5 tokens after 300 cached; seq 1 decodes at 40; then padding.
        rows_of = [(0, 300 + i) for i in range(5)] + [(1, 40)]
        kv_lens = jnp.asarray([305, 41, 1], jnp.int32)
        cu_q_lens = jnp.asarray([0, 5, 6, 7], jnp.int32)
        dist = jnp.asarray([0, 0, 2], jnp.int32)
        tokens = 8
        page_indices = jnp.asarray(
            rng.permutation(np.arange(1, NUM_PAGES))[: 3 * PPS], jnp.int32
        )
        f8 = ml_dtypes.float8_e4m3fn

        def history(cache, n0, n1):
            """Store positions [0, n0) of seq 0 and [0, n1) of seq 1."""
            n = n0 + n1
            return jax.jit(_store_step)(
                *cache,
                jnp.asarray(rng.normal(size=(n, 512)).astype(f8)),
                jnp.asarray(rng.normal(size=(n, 64)).astype(f8)),
                jnp.asarray([n0, n1, 0], jnp.int32),
                page_indices,
                jnp.asarray([0, n0, n, n], jnp.int32),
                jnp.asarray([0, 0, 2], jnp.int32),
            )

        prefix = history(_caches(NUM_PAGES), 305, 41)
        current = history(_caches(NUM_PAGES), 300, 40)
        prefix_topk = np.full((tokens, topk), -1, np.int32)
        window_topk = np.full((tokens, WINDOW), -1, np.int32)
        for t, (_, pos) in enumerate(rows_of):
            chosen = rng.permutation(pos + 1)[: min(topk, pos + 1)]
            prefix_topk[t, : chosen.size] = chosen
            w = np.arange(pos, max(-1, pos - WINDOW), -1)
            window_topk[t, : w.size] = w
        step = (
            jnp.asarray(rng.normal(size=(tokens, heads, 512)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(tokens, heads, 64)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(tokens, 512)).astype(f8)),
            jnp.asarray(rng.normal(size=(tokens, 64)).astype(f8)),
        )
        meta = (kv_lens, page_indices, cu_q_lens, dist)
        banks = (jnp.asarray(prefix_topk), jnp.asarray(window_topk))

        want, full_nope, full_rope = jax.jit(
            lambda *a: sparse_mla_loop_dual_bank(*a, sm_scale=SM_SCALE, k_scale=1.0)
        )(*step, *current, *prefix, *meta, *banks)

        shards = 4
        run = jax.jit(
            lambda *a: sparse_mla_loop_dual_bank_kv_shard(
                *a, sm_scale=SM_SCALE, k_scale=1.0, shards=shards
            )
        )
        outs, lses = [], []
        for role in range(shards):
            out, lse, nope, rope = run(
                *step,
                *_shard_caches(current, shards, role),
                *_shard_caches(prefix, shards, role),
                *meta,
                *banks,
                _role(role),
            )
            outs.append(out.astype(jnp.float32))
            lses.append(lse)
            self.assertTrue(np.isfinite(np.asarray(lse)).all())
            _assert_holds_own_pages(nope, full_nope, shards, role)
            _assert_holds_own_pages(rope, full_rope, shards, role)
        got = kv_shard.merge_partials(jnp.stack(outs), jnp.stack(lses))
        real = len(rows_of)
        _assert_close(self, got[:real], np.asarray(want[:real], np.float32))
        self.assertTrue(np.isfinite(np.asarray(got)).all())


# One softmax over both later-cycle banks vs two per-query kernels + an LSE merge is
# not bit-exact: within this many bf16 ulps of each row's largest element (measured
# on TPU: about one).
RAGGED_MAX_ULP = 2
RAGGED_MAX_LSE = 1e-4


def _bf16_ulps(got, want):
    """max |got - want| per row (leading axis), in bf16 ulps of that row's max |want|."""
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    rows = want.reshape(want.shape[0], -1)
    diff = np.abs(got.reshape(rows.shape) - rows).max(axis=1)
    mag = np.abs(rows).max(axis=1)
    ulp = np.where(
        mag > 0, 2.0 ** (np.floor(np.log2(np.maximum(mag, 1e-30))) - 7), 1e-30
    )
    return diff / ulp


class TestMlaKvShardRagged(CustomTestCase):
    """``ragged_block``: each rank gathers and attends only its own candidates of a
    decode batch, in blocks. One bank's partials must be the per-query kernel's bit
    for bit (rows of one and of several blocks); empty rows give out 0 and the floor
    lse. Two banks stay within RAGGED_MAX_ULP bf16 ulps."""

    def _decode_case(self, rng, sizes, *, pages_per_seq, width, heads, owner=None):
        """``owner=(shards, role)``: every page of the batch lives on that role."""
        n = len(sizes)
        num_pages = 1 + n * pages_per_seq
        kv_lens = np.full(n, pages_per_seq * PAGE - 3, np.int32)
        ids = rng.permutation(np.arange(1, num_pages))
        if owner is not None:
            shards, role = owner
            ids = role + shards * ids
            num_pages = int(ids.max()) + 1
        page_indices = jnp.asarray(ids, jnp.int32)
        f8 = ml_dtypes.float8_e4m3fn
        hist = kv_lens - 1
        cache = jax.jit(_store_step)(
            jnp.zeros((num_pages, PAGE, 4, 128), jnp.uint8),
            jnp.zeros((num_pages, PAGE // 4, 4, 128), jnp.uint8),
            jnp.asarray(rng.normal(size=(int(hist.sum()), 512)).astype(f8)),
            jnp.asarray(rng.normal(size=(int(hist.sum()), 64)).astype(f8)),
            jnp.asarray(hist),
            page_indices,
            jnp.asarray(np.concatenate([[0], np.cumsum(hist)]), jnp.int32),
            jnp.asarray([0, 0, n], jnp.int32),
        )
        rows = np.full((n, width), -1, np.int32)
        for t, size in enumerate(sizes):
            rows[t, :size] = rng.choice(kv_lens[t], size, replace=False)
        step = (
            jnp.asarray(rng.normal(size=(n, heads, 512)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(n, heads, 64)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(n, 512)).astype(f8)),
            jnp.asarray(rng.normal(size=(n, 64)).astype(f8)),
        )
        meta = (
            jnp.asarray(kv_lens),
            page_indices,
            jnp.arange(n + 1, dtype=jnp.int32),
            jnp.asarray([n, n, n], jnp.int32),
        )
        return step, cache, meta, jnp.asarray(rows), num_pages

    def _own_counts(self, rows, page_indices, shards, role):
        rows, pages = (
            np.asarray(rows),
            np.asarray(page_indices).reshape(rows.shape[0], -1),
        )
        owner = pages[np.arange(rows.shape[0])[:, None], np.maximum(rows, 0) // PAGE]
        return ((rows >= 0) & (owner % shards == role)).sum(axis=1)

    def test_rows_match_per_query_kernel_bit_for_bit(self):
        heads, shards, width, block = 64, 4, 512, 128
        rng = np.random.default_rng(3)
        sizes = [0, 1, 200, 512, 300, 129, 64, 450]
        step, (nope, rope), meta, rows, num_pages = self._decode_case(
            rng, sizes, pages_per_seq=8, width=width, heads=heads
        )

        def run(block_):
            return jax.jit(
                lambda *a: sparse_mla_attention_kv_shard(
                    *a,
                    sm_scale=SM_SCALE,
                    k_scale=0.75,
                    shards=shards,
                    ragged_block=block_,
                )  # fmt: skip
            )

        seen_multi = False
        for role in range(shards):
            local = _shard_caches_n((nope, rope), shards, role, num_pages)
            base = run(0)(*step, *local, *meta, rows, _role(role))
            got = run(block)(*step, *local, *meta, rows, _role(role))
            counts = self._own_counts(rows, meta[1], shards, role)
            seen_multi |= bool((counts > block).any())
            for want, have in zip(base[:2], got[:2]):
                np.testing.assert_array_equal(np.asarray(have), np.asarray(want))
            empty = counts == 0
            np.testing.assert_array_equal(np.asarray(got[0])[empty], 0)
            np.testing.assert_array_equal(np.asarray(got[2]), np.asarray(base[2]))
        self.assertTrue(seen_multi)

    def test_ragged_dual_bank_matches_per_query_kernel(self):
        heads, shards, width, block = 64, 4, 1024, 128
        rng = np.random.default_rng(4)
        sizes = [700, 0, 128, 1000, 40]
        step, current, meta, rows, num_pages = self._decode_case(
            rng, sizes, pages_per_seq=8, width=width, heads=heads
        )
        prefix = tuple(
            jnp.asarray(rng.integers(0, 120, c.shape, dtype=np.uint8)) for c in current
        )
        kv_lens = np.asarray(meta[0])
        window = jnp.asarray(
            np.maximum(kv_lens[:, None] - 1 - np.arange(WINDOW)[None, :], -1), jnp.int32
        )

        def run(block_):
            return jax.jit(
                lambda *a: sparse_mla_loop_dual_bank_kv_shard(
                    *a,
                    sm_scale=SM_SCALE,
                    k_scale=1.0,
                    shards=shards,
                    ragged_block=block_,
                )  # fmt: skip
            )

        for role in range(shards):
            caches = (
                *_shard_caches_n(current, shards, role, num_pages),
                *_shard_caches_n(prefix, shards, role, num_pages),
            )
            args = (*step, *caches, *meta, rows, window, _role(role))
            (o0, l0, *_), (o1, l1, *_) = run(0)(*args), run(block)(*args)
            self.assertLessEqual(float(_bf16_ulps(o1, o0).max()), RAGGED_MAX_ULP)
            self.assertLess(
                float(np.abs(np.asarray(l1) - np.asarray(l0)).max()), RAGGED_MAX_LSE
            )

    def test_widest_buckets_every_page_owned(self):
        """Every page on the tested role and 1024 candidates per row: one bank
        fills all 8 blocks (bit for bit), two banks 9, the kernel's widest tiles."""
        heads, shards, width, block, role = 64, 4, 1024, 128, 1
        rng = np.random.default_rng(5)
        step, current, meta, rows, num_pages = self._decode_case(
            rng, [width, width], pages_per_seq=9, width=width, heads=heads,
            owner=(shards, role),
        )  # fmt: skip
        np.testing.assert_array_equal(
            self._own_counts(rows, meta[1], shards, role), [width, width]
        )
        local = _shard_caches_n(current, shards, role, num_pages)

        def single(block_):
            return jax.jit(
                lambda *a: sparse_mla_attention_kv_shard(
                    *a,
                    sm_scale=SM_SCALE,
                    k_scale=0.75,
                    shards=shards,
                    ragged_block=block_,
                )  # fmt: skip
            )

        base = single(0)(*step, *local, *meta, rows, _role(role))
        got = single(block)(*step, *local, *meta, rows, _role(role))
        for want, have in zip(base[:2], got[:2]):
            np.testing.assert_array_equal(np.asarray(have), np.asarray(want))

        prefix = tuple(
            jnp.asarray(rng.integers(0, 120, c.shape, dtype=np.uint8)) for c in current
        )
        kv_lens = np.asarray(meta[0])
        window = jnp.asarray(
            np.maximum(kv_lens[:, None] - 1 - np.arange(WINDOW)[None, :], -1), jnp.int32
        )

        def dual(block_):
            return jax.jit(
                lambda *a: sparse_mla_loop_dual_bank_kv_shard(
                    *a,
                    sm_scale=SM_SCALE,
                    k_scale=1.0,
                    shards=shards,
                    ragged_block=block_,
                )  # fmt: skip
            )

        args = (
            *local,
            *_shard_caches_n(prefix, shards, role, num_pages),
        )
        args = (*step, *args, *meta, rows, window, _role(role))
        (o0, l0, *_), (o1, l1, *_) = dual(0)(*args), dual(block)(*args)
        self.assertLessEqual(float(_bf16_ulps(o1, o0).max()), RAGGED_MAX_ULP)
        self.assertLess(
            float(np.abs(np.asarray(l1) - np.asarray(l0)).max()), RAGGED_MAX_LSE
        )


def _shard_caches_n(full, shards, role, num_pages):
    """_shard_caches for a cache of ``num_pages`` pages."""
    owned = np.arange(role, num_pages, shards)
    pages = kv_shard.mla_shard_pages(num_pages, shards)
    out = []
    for buf in full:
        local = np.zeros((pages,) + buf.shape[1:], np.uint8)
        local[owned // shards] = np.asarray(buf)[owned]
        out.append(jnp.asarray(local))
    return tuple(out)


if __name__ == "__main__":
    unittest.main()
