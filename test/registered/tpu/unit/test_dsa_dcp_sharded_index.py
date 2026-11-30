# SPDX-License-Identifier: Apache-2.0
"""The DSA indexer over DCP-sharded index keys, against the unsharded indexer.

SGLANG_TPU_DCP_SHARDED_INDEX (sglang_tpu/dsa_index_dcp.py) stripes the index
keys over the DCP group like the latents. Simulates a group of ``_DCP`` ranks
on one chip, each with its own index-key and latent stripes, and checks:

* every index key lands, byte for byte, in its owner's stripe at the slot the
  unsharded cache holds it (prefill, and target verify's one-token rows);
* prefill: the ranks' stripe pages of the whole (serving-sized) page table,
  put together page-major as the group's all-reduce does, run through the
  unsharded indexer give the unsharded top-k, also under the token split, for
  a second chunk over a cached prefix and for a sequence shorter than one
  widened page (ranks 2 and 3 own none of its prefill keys);
* decode and verify: the merge of every rank's shard top-k is the unsharded
  top-k, as one row set on every rank (gathering merge) or as each rank's own
  share of it (threshold merge), and either fed to ``sparse_mla_attention_dcp``
  and merged by log-sum-exp gives the unsharded sparse attention;
* the threshold merge keeps exactly k winners when scores tie at the k-th
  value, and every valid candidate when fewer than k are valid;
* scoring the shards of a multi-row prefill and merging also gives the
  unsharded top-k (the server gathers instead: the merge would move
  rows x dcp x topk candidates);
* the DMA page gather returns ``cache[ids]``.

Usage:
    python test/registered/tpu/unit/test_dsa_dcp_sharded_index.py
"""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=180, suite="stage-a-test-tpu-unit", chips=1)

# Standalone raw-JAX kernel test, not a TorchTPU runtime process: select the
# physical backend before the first JAX import below.
assert "jax" not in sys.modules
os.environ["JAX_PLATFORMS"] = "tpu"

import unittest

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention.pallas.dsa_index_topk import (
    dsa_indexer_step,
    index_key_cache_shape,
)
from sglang_tpu.attention.pallas.dsa_index_topk_dcp import (
    dsa_indexer_step_dcp,
    merge_dcp_topk,
    merge_dcp_topk_threshold,
    store_index_keys_dcp_and_gather,
)
from sglang_tpu.attention.pallas.mla_sparse_dcp import sparse_mla_attention_dcp
from sglang_tpu.attention.pallas.mla_sparse_fused import (
    NOPE_DIM,
    ROPE_DIM,
    sparse_mla_attention_fused,
)
from sglang_tpu.dsv4.sparsecore_topk import BITS_NEG_INF

_DCP = 4
_PAGE = 128
_TOPK = 2048
_INDEX_HEADS = 32
_INDEX_DIM = 128
_WEIGHT_SCALE = float(_INDEX_DIM**-0.5 * _INDEX_HEADS**-0.5)
_HEADS = 16  # the DCP group's query heads
_SM_SCALE = float(256**-0.5)
_FP8 = ml_dtypes.float8_e4m3fn
# Sequences longer than top-k, so the indexer selects, plus shorter ones; the
# last is shorter than one widened page (page_size * dcp): ranks 2 and 3 own
# none of its prefill keys, so their decode / verify rows of it are all -1.
_SEQ_LENS = (2900, 2304, 700, 200)
_TOKENS = 8192  # padded prefill bucket
_CHUNK = 256  # a second prefill chunk per sequence
_WIDTH = 4  # target verify rows per request
_DECODE_BUCKET = 8
# A serving-sized stripe table: far more widened pages per row than any
# sequence here needs, so the gather reads many unused slots (page 0).
_PAGES_PER_SEQ = 40
_SHARD_PAGES = 64
# Merging partials reorders fp32 sums (see test_sparse_mla_dcp_kernel.py).
_MAX_ABS_DIFF = 0.05
_MEAN_ABS_DIFF = 0.003


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


class _Layout:
    """Page tables for the unsharded caches and for the DCP stripes.

    The unsharded table maps each page_size run of a sequence to a page; the
    stripe table maps each page_size * dcp run (a widened page) to one page
    id, the same on every rank, as the backend builds it. Unused stripe slots
    name page 0, as an unfilled request-to-token row does.
    """

    def __init__(self, seq_lens, rng):
        num_seqs = len(seq_lens)
        max_len = max(seq_lens) + _CHUNK + _WIDTH + 1
        self.ref_pages_per_seq = _cdiv(max_len, _PAGE)
        ref_ids = rng.permutation(num_seqs * self.ref_pages_per_seq)
        self.ref_pages = ref_ids.astype(np.int32)
        self.ref_num_pages = len(ref_ids)
        need = [_cdiv(n + _CHUNK + _WIDTH + 1, _PAGE * _DCP) for n in seq_lens]
        ids = rng.permutation(np.arange(1, _SHARD_PAGES))[: sum(need)]
        stripe = np.zeros((num_seqs, _PAGES_PER_SEQ), np.int32)
        offset = 0
        for seq, n in enumerate(need):
            stripe[seq, :n] = ids[offset : offset + n]
            offset += n
        self.stripe = stripe
        self.dcp_pages = stripe.reshape(-1)

    def ref_slot(self, seq: int, pos: int) -> tuple[int, int]:
        page = self.ref_pages[seq * self.ref_pages_per_seq + pos // _PAGE]
        return int(page), pos % _PAGE

    def dcp_slot(self, seq: int, pos: int) -> tuple[int, int, int]:
        widened, offset = divmod(pos, _PAGE * _DCP)
        owner, slot = divmod(offset, _PAGE)
        return owner, int(self.stripe[seq, widened]), slot


def _extend_metadata(seq_lens, q_lens):
    """(seq_lens, cu_q_lens, distribution) of an MLA extend: all mixed."""
    cu = np.zeros(len(q_lens) + 1, np.int32)
    cu[1:] = np.cumsum(q_lens)
    return (
        jnp.asarray(np.asarray(seq_lens, np.int32)),
        jnp.asarray(cu),
        jnp.asarray(np.array([0, 0, len(q_lens)], np.int32)),
    )


def _random_inputs(rng, num_tokens):
    def f(*shape, dtype=jnp.bfloat16):
        return jnp.asarray(rng.standard_normal(shape, np.float32), dtype)

    return dict(
        query=f(num_tokens, _INDEX_HEADS, _INDEX_DIM),
        key=f(num_tokens, _INDEX_DIM),
        head_weights=f(num_tokens, _INDEX_HEADS),
        ql_nope=f(num_tokens, _HEADS, NOPE_DIM),
        q_pe=jnp.zeros((num_tokens, _HEADS, ROPE_DIM), jnp.bfloat16),
        new_kv_c=jnp.asarray(
            rng.standard_normal((num_tokens, NOPE_DIM), np.float32).astype(_FP8)
        ),
        new_k_pe=jnp.zeros((num_tokens, ROPE_DIM), jnp.float8_e4m3fn),
    )


def _index_cache(num_pages):
    return jnp.zeros(index_key_cache_shape(num_pages, _PAGE, _INDEX_DIM), jnp.uint8)


def _nope_cache(num_pages):
    return jnp.zeros((num_pages, _PAGE, 4, 128), jnp.uint8)


def _placeholder_rope():
    return jnp.zeros((1, 1, 4, 128), jnp.uint8)


def _token_rows(cache) -> np.ndarray:
    """``[num_pages, page_size, bytes]``: one row per token slot."""
    cache = np.asarray(cache)
    return cache.reshape(cache.shape[0], _PAGE, -1)


def _dense_index_cache(rank_pages) -> jax.Array:
    """``assemble_dense_index_cache`` for simulated ranks: page-major, dense
    page ``g * dcp + r`` is rank r's ``rank_pages[r][g]`` (the group's
    zero-padded all-reduce gives every rank this; test_sparse_mla_dcp.py
    runs the real one on CPU)."""
    stacked = np.stack([np.asarray(p) for p in rank_pages], axis=1)
    return jnp.asarray(stacked.reshape(-1, *stacked.shape[2:]))


def _dense_pages(num_seqs: int) -> jax.Array:
    """``dense_index_page_indices``: the identity over the gathered pages."""
    return jnp.arange(num_seqs * _PAGES_PER_SEQ * _DCP, dtype=jnp.int32)


def _row_sets(rows, tokens) -> list[set]:
    rows = np.asarray(rows)
    return [set(rows[t][rows[t] >= 0].tolist()) for t in tokens]


def _merge_partials(outs, lses) -> np.ndarray:
    """Log-sum-exp merge of per-rank ``out [T, H, D]``, ``lse [T, H]``."""
    lse = np.stack(lses)
    m = lse.max(axis=0)
    m = np.where(np.isfinite(m), m, 0.0)
    w = np.where(np.isfinite(lse), np.exp(lse - m), 0.0)
    w = w / np.maximum(w.sum(axis=0), 1e-30)
    out = np.stack([np.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0) for o in outs])
    return (out * w[..., None]).sum(axis=0)


def _rank(r: int) -> jax.Array:
    return jnp.asarray([r], jnp.int32)


@unittest.skipUnless(
    any(d.platform == "tpu" for d in jax.devices()), "needs a TPU device"
)
class TestDsaDcpShardedIndex(CustomTestCase):
    """A prefill of ``_SEQ_LENS`` from empty caches, as the server runs it
    under SGLANG_TPU_DCP_SHARDED_INDEX, against the unsharded server."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.layout = _Layout(_SEQ_LENS, rng)
        cls.inputs = _random_inputs(rng, _TOKENS)
        cls.meta = _extend_metadata(_SEQ_LENS, _SEQ_LENS)
        cls._run_reference()
        cls._run_dcp()

    @classmethod
    def _run_reference(cls):
        x, (seq_lens, cu, dist) = cls.inputs, cls.meta
        pages = jnp.asarray(cls.layout.ref_pages)
        cls.ref_topk, cls.ref_cache_k = dsa_indexer_step(
            x["query"], x["key"], x["head_weights"],
            _index_cache(cls.layout.ref_num_pages), seq_lens, pages, cu, dist,
            weight_scale=_WEIGHT_SCALE, topk=_TOPK, segments="mixed",
        )  # fmt: skip
        cls.ref_out, cls.ref_nope, _ = sparse_mla_attention_fused(
            x["ql_nope"], x["q_pe"], x["new_kv_c"], x["new_k_pe"],
            _nope_cache(cls.layout.ref_num_pages), _placeholder_rope(),
            seq_lens, pages, cu, dist, cls.ref_topk,
            sm_scale=_SM_SCALE, k_scale=1.0, zero_rope=True,
        )  # fmt: skip

    @classmethod
    def _run_dcp(cls):
        """_index_topk_dcp_gathered, then _forward_mla_dcp, per rank."""
        x, (seq_lens, cu, dist) = cls.inputs, cls.meta
        stripe = jnp.asarray(cls.layout.dcp_pages)
        cls.shards, rank_pages = [], []
        for r in range(_DCP):
            pages, shard = store_index_keys_dcp_and_gather(
                x["key"], _index_cache(_SHARD_PAGES), seq_lens, stripe, cu, dist,
                _rank(r), stripe, dcp_size=_DCP, interleave_size=_PAGE,
            )  # fmt: skip
            cls.shards.append(shard)
            rank_pages.append(pages)
        dense = _dense_index_cache(rank_pages)
        cls.dcp_topk, _ = dsa_indexer_step(
            x["query"], x["key"], x["head_weights"], dense,
            seq_lens, _dense_pages(len(_SEQ_LENS)), cu, dist,
            weight_scale=_WEIGHT_SCALE, topk=_TOPK, segments="mixed",
        )  # fmt: skip
        cls.nope_stripes, outs, lses = [], [], []
        for r in range(_DCP):
            out, lse, nope, _ = sparse_mla_attention_dcp(
                x["ql_nope"], x["q_pe"], x["new_kv_c"], x["new_k_pe"],
                _nope_cache(_SHARD_PAGES), _placeholder_rope(), seq_lens, stripe,
                cu, dist, cls.dcp_topk, _rank(r),
                sm_scale=_SM_SCALE, k_scale=1.0, dcp_size=_DCP, zero_rope=True,
            )  # fmt: skip
            cls.nope_stripes.append(nope)
            outs.append(np.asarray(out, np.float32))
            lses.append(np.asarray(lse, np.float32))
        cls.dcp_out = _merge_partials(outs, lses)

    @staticmethod
    def _real_tokens(q_lens):
        start = 0
        for seq, n in enumerate(q_lens):
            for i in range(n):
                yield start + i, seq, i
            start += n

    def _assert_owner_striped(self, shards, ref_cache, positions):
        ref = _token_rows(ref_cache)
        rows = [_token_rows(s) for s in shards]
        for seq, pos in positions:
            ref_page, ref_slot = self.layout.ref_slot(seq, pos)
            owner, page, slot = self.layout.dcp_slot(seq, pos)
            np.testing.assert_array_equal(
                rows[owner][page, slot], ref[ref_page, ref_slot], f"{seq=} {pos=}"
            )

    def _assert_rows_equal(self, got, want, tokens, what):
        got_sets, want_sets = _row_sets(got, tokens), _row_sets(want, tokens)
        mismatched = [t for t, g, w in zip(tokens, got_sets, want_sets) if g != w]
        self.assertFalse(
            mismatched,
            f"{what}: {len(mismatched)} rows differ from the unsharded top-k, "
            f"first {mismatched[:8]}",
        )

    def _assert_rows_close(self, got, want, tokens, what, *, max_swaps):
        """Row sets equal up to ``max_swaps`` keys swapped at the k-th score:
        the decode pass a one-token verify row takes accumulates scores in a
        different order from the mixed pass the unsharded verify runs, so keys
        whose scores tie to float rounding can trade places at the boundary."""
        got_sets, want_sets = _row_sets(got, tokens), _row_sets(want, tokens)
        for t, g, w in zip(tokens, got_sets, want_sets):
            self.assertEqual(len(g), len(w), f"{what}: row {t} size")
            self.assertLessEqual(len(g - w), max_swaps, f"{what}: row {t}")

    def test_index_keys_are_owner_striped(self):
        positions = [(s, p) for s, n in enumerate(_SEQ_LENS) for p in range(n)]
        self._assert_owner_striped(self.shards, self.ref_cache_k, positions)

    def test_gathered_prefill_rows_equal_unsharded(self):
        tokens = [t for t, _, _ in self._real_tokens(_SEQ_LENS)]
        self._assert_rows_equal(self.dcp_topk, self.ref_topk, tokens, "prefill")

    def test_prefill_attention_matches_unsharded(self):
        num_real = sum(_SEQ_LENS)
        want = np.asarray(self.ref_out, np.float32)[:num_real]
        diff = np.abs(self.dcp_out[:num_real] - want)
        self.assertLess(float(diff.max()), _MAX_ABS_DIFF)
        self.assertLess(float(diff.mean()), _MEAN_ABS_DIFF)

    def test_second_chunk_over_the_gathered_prefix(self):
        """A second chunk per sequence over the cached prefix, as a chunked
        prefill or a prefix-cache hit runs: the gathered history includes the
        first chunk's keys of every rank; also under the indexer token split
        (on at attention TP > 1), each slice scoring the same dense cache."""
        rng = np.random.default_rng(2)
        num_seqs = len(_SEQ_LENS)
        x = _random_inputs(rng, _CHUNK * num_seqs)
        seq_lens, cu, dist = _extend_metadata(
            [n + _CHUNK for n in _SEQ_LENS], [_CHUNK] * num_seqs
        )
        ref_rows, ref_cache = dsa_indexer_step(
            x["query"], x["key"], x["head_weights"], self.ref_cache_k,
            seq_lens, jnp.asarray(self.layout.ref_pages), cu, dist,
            weight_scale=_WEIGHT_SCALE, topk=_TOPK, segments="mixed",
        )  # fmt: skip
        stripe = jnp.asarray(self.layout.dcp_pages)
        shards, rank_pages = [], []
        for r in range(_DCP):
            pages, shard = store_index_keys_dcp_and_gather(
                x["key"], self.shards[r], seq_lens, stripe, cu, dist, _rank(r),
                stripe, dcp_size=_DCP, interleave_size=_PAGE,
            )  # fmt: skip
            shards.append(shard)
            rank_pages.append(pages)
        dense = _dense_index_cache(rank_pages)
        dense_pages = _dense_pages(num_seqs)
        rows, _ = dsa_indexer_step(
            x["query"], x["key"], x["head_weights"], dense,
            seq_lens, dense_pages, cu, dist,
            weight_scale=_WEIGHT_SCALE, topk=_TOPK, segments="mixed",
        )  # fmt: skip
        slices = 4
        split = _CHUNK * num_seqs // slices
        split_rows = np.concatenate(
            [
                np.asarray(
                    dsa_indexer_step(
                        x["query"],
                        x["key"],
                        x["head_weights"],
                        dense,
                        seq_lens,
                        dense_pages,
                        cu,
                        dist,
                        jnp.asarray([k * split], jnp.int32),
                        weight_scale=_WEIGHT_SCALE,
                        topk=_TOPK,
                        segments="mixed",
                        row_count=split,
                    )[0]
                )  # fmt: skip
                for k in range(slices)
            ]
        )
        tokens = list(range(_CHUNK * num_seqs))
        self._assert_rows_equal(rows, ref_rows, tokens, "second chunk")
        self._assert_rows_equal(split_rows, ref_rows, tokens, "token split")
        positions = [
            (s, p) for s, n in enumerate(_SEQ_LENS) for p in range(n, n + _CHUNK)
        ]
        self._assert_owner_striped(shards, ref_cache, positions)

    def test_decode_step_matches_unsharded(self):
        """One decode step (padded batch): both merges give the unsharded
        top-k, and attention over either matches the unsharded attention."""
        rng = np.random.default_rng(1)
        num_seqs = len(_SEQ_LENS)
        x = _random_inputs(rng, _DECODE_BUCKET)
        seq_lens = jnp.asarray(np.asarray(_SEQ_LENS, np.int32) + 1)
        cu = jnp.asarray(np.arange(num_seqs + 1, dtype=np.int32))
        dist = jnp.asarray(np.array([num_seqs] * 3, np.int32))

        ref_pages = jnp.asarray(self.layout.ref_pages)
        ref_topk, _ = dsa_indexer_step(
            x["query"], x["key"], x["head_weights"], self.ref_cache_k,
            seq_lens, ref_pages, cu, dist,
            weight_scale=_WEIGHT_SCALE, topk=_TOPK, segments="decode",
        )  # fmt: skip
        ref_out, _, _ = sparse_mla_attention_fused(
            x["ql_nope"], x["q_pe"], x["new_kv_c"], x["new_k_pe"],
            self.ref_nope, _placeholder_rope(), seq_lens, ref_pages, cu, dist,
            ref_topk, sm_scale=_SM_SCALE, k_scale=1.0, zero_rope=True,
        )  # fmt: skip

        stripe = jnp.asarray(self.layout.dcp_pages)
        cand_idx, cand_scores = self._shard_candidates(
            x, seq_lens, stripe, cu, dist, "decode"
        )
        tokens = list(range(num_seqs))
        merged = merge_dcp_topk(cand_idx, cand_scores, topk=_TOPK)
        self._assert_rows_equal(merged, ref_topk, tokens, "gathering merge")
        own_rows = self._threshold_rows(cand_idx, cand_scores)
        self._assert_threshold_rows(own_rows, ref_topk, tokens)

        want = np.asarray(ref_out, np.float32)[:num_seqs]
        for name, rows in (("gather", [merged] * _DCP), ("threshold", own_rows)):
            outs, lses = [], []
            for r in range(_DCP):
                out, lse, _, _ = sparse_mla_attention_dcp(
                    x["ql_nope"], x["q_pe"], x["new_kv_c"], x["new_k_pe"],
                    self.nope_stripes[r], _placeholder_rope(), seq_lens, stripe,
                    cu, dist, rows[r], _rank(r),
                    sm_scale=_SM_SCALE, k_scale=1.0, dcp_size=_DCP,
                    zero_rope=True,
                )  # fmt: skip
                outs.append(np.asarray(out, np.float32))
                lses.append(np.asarray(lse, np.float32))
            with self.subTest(merge=name):
                diff = np.abs(_merge_partials(outs, lses)[:num_seqs] - want)
                self.assertLess(float(diff.max()), _MAX_ABS_DIFF)
                self.assertLess(float(diff.mean()), _MEAN_ABS_DIFF)

    def test_verify_rows_match_unsharded(self):
        """Target verify: each request's _WIDTH rows enter the shard-scoring
        op as one-token sequences of length seq_len + i + 1 over its stripe
        pages (dcp_verify_rows), and give the unsharded verify's rows."""
        rng = np.random.default_rng(3)
        num_seqs = len(_SEQ_LENS)
        x = _random_inputs(rng, num_seqs * _WIDTH)
        global_lens = np.asarray(_SEQ_LENS, np.int32) + _WIDTH
        seq_lens, cu, dist = _extend_metadata(global_lens, [_WIDTH] * num_seqs)
        ref_rows, ref_cache = dsa_indexer_step(
            x["query"], x["key"], x["head_weights"], self.ref_cache_k,
            seq_lens, jnp.asarray(self.layout.ref_pages), cu, dist,
            weight_scale=_WEIGHT_SCALE, topk=_TOPK, segments="mixed",
        )  # fmt: skip

        # dcp_verify_rows, in numpy.
        steps = np.arange(1 - _WIDTH, 1, dtype=np.int32)
        row_lens = jnp.asarray((global_lens[:, None] + steps[None, :]).reshape(-1))
        row_pages = jnp.asarray(np.repeat(self.layout.stripe, _WIDTH, axis=0).ravel())
        rows = num_seqs * _WIDTH
        row_cu = jnp.asarray(np.arange(rows + 1, dtype=np.int32))
        row_dist = jnp.asarray(np.array([rows] * 3, np.int32))
        cand_idx, cand_scores, shards = self._shard_candidates(
            x, row_lens, row_pages, row_cu, row_dist, "decode", keep_shards=True
        )
        tokens = list(range(rows))
        merged = merge_dcp_topk(cand_idx, cand_scores, topk=_TOPK)
        self._assert_rows_close(merged, ref_rows, tokens, "verify", max_swaps=4)
        # Both merges read the same candidate scores, so they agree exactly.
        own_rows = self._threshold_rows(cand_idx, cand_scores)
        self._assert_threshold_rows(own_rows, merged, tokens)
        positions = [
            (s, p) for s, n in enumerate(_SEQ_LENS) for p in range(n, n + _WIDTH)
        ]
        self._assert_owner_striped(shards, ref_cache, positions)

    def test_sharded_scoring_of_a_prefill_matches_unsharded(self):
        """The shard-scoring op also takes multi-row extend sequences (the
        mixed pass): scoring fresh shards and merging gives the prefill's
        unsharded rows. The server gathers the index pages instead."""
        x, (seq_lens, cu, dist) = self.inputs, self.meta
        stripe = jnp.asarray(self.layout.dcp_pages)
        cands = []
        for r in range(_DCP):
            idx, scores, _ = dsa_indexer_step_dcp(
                x["query"], x["key"], x["head_weights"], _index_cache(_SHARD_PAGES),
                seq_lens, stripe, cu, dist, _rank(r),
                weight_scale=_WEIGHT_SCALE, topk=_TOPK, dcp_size=_DCP,
                interleave_size=_PAGE, segments="mixed",
            )  # fmt: skip
            cands.append((idx, scores))
        merged = merge_dcp_topk(
            jnp.stack([c[0] for c in cands]),
            jnp.stack([c[1] for c in cands]),
            topk=_TOPK,
        )
        tokens = [t for t, _, _ in self._real_tokens(_SEQ_LENS)]
        self._assert_rows_equal(merged, self.ref_topk, tokens, "sharded prefill")

    def _shard_candidates(
        self, x, seq_lens, pages, cu, dist, segments, keep_shards=False
    ):
        """Every rank's dsa_indexer_step_dcp over its prefill shard."""
        cands, shards = [], []
        for r in range(_DCP):
            idx, scores, shard = dsa_indexer_step_dcp(
                x["query"], x["key"], x["head_weights"], self.shards[r],
                seq_lens, pages, cu, dist, _rank(r),
                weight_scale=_WEIGHT_SCALE, topk=_TOPK, dcp_size=_DCP,
                interleave_size=_PAGE, segments=segments,
            )  # fmt: skip
            # Every candidate a rank returns is a position it owns.
            idx_np = np.asarray(idx)
            owned = idx_np[idx_np >= 0]
            np.testing.assert_array_equal((owned // _PAGE) % _DCP, r)
            cands.append((idx, scores))
            shards.append(shard)
        cand_idx = jnp.stack([c[0] for c in cands])
        cand_scores = jnp.stack([c[1] for c in cands])
        if keep_shards:
            return cand_idx, cand_scores, shards
        return cand_idx, cand_scores

    @staticmethod
    def _threshold_rows(cand_idx, cand_scores):
        """_index_topk_dcp_shards' threshold merge: -inf at invalid candidates
        before the scores cross the group."""
        masked = jnp.where(cand_idx >= 0, cand_scores, BITS_NEG_INF)
        return [
            merge_dcp_topk_threshold(
                masked, cand_idx[r], masked[r], _rank(r), topk=_TOPK
            )
            for r in range(_DCP)
        ]

    def _assert_threshold_rows(self, own_rows, want, tokens):
        """Each rank keeps only positions it owns, left-packed; over the group
        they are the unsharded top-k, each once."""
        union = [[] for _ in tokens]
        for r, rows in enumerate(own_rows):
            rows = np.asarray(rows)
            for i, t in enumerate(tokens):
                n = int((rows[t] >= 0).sum())
                np.testing.assert_array_equal(rows[t][n:], -1, f"row {t} rank {r}")
                np.testing.assert_array_equal((rows[t][:n] // _PAGE) % _DCP, r)
                union[i].extend(rows[t][:n].tolist())
        want_sets = _row_sets(want, tokens)
        for i, t in enumerate(tokens):
            self.assertEqual(len(union[i]), len(set(union[i])), f"row {t}")
            self.assertEqual(set(union[i]), want_sets[i], f"row {t}")


class TestThresholdMergeTies(CustomTestCase):
    """merge_dcp_topk_threshold where scores tie at the k-th value or fewer
    than k candidates are valid. The group must keep exactly k winners: all
    above the k-th score and, from the ties, as many as fill k (none twice).
    Each rank left-packs its own winners as global positions."""

    _ROWS, _K, _IL = 16, 64, 4

    def _merge(self, scores_f32, valid, rng):
        dcp, rows, k = _DCP, self._ROWS, self._K
        idx = np.full((dcp, rows, k), -1, np.int32)
        for r in range(dcp):
            owned = [p for p in range(4096) if (p // self._IL) % dcp == r]
            for t in range(rows):
                idx[r, t] = np.where(
                    valid[r, t], rng.choice(owned, k, replace=False), -1
                )
        bits = np.where(idx >= 0, scores_f32.view(np.int32), np.int32(BITS_NEG_INF))
        outs = [
            np.asarray(
                merge_dcp_topk_threshold(
                    jnp.asarray(bits),
                    jnp.asarray(idx[r]),
                    jnp.asarray(bits[r]),
                    _rank(r),
                    topk=k,
                )
            )
            for r in range(dcp)
        ]
        return idx, outs

    def _check(self, scores_f32, valid):
        rng = np.random.default_rng(1)
        idx, outs = self._merge(scores_f32, valid, rng)
        for t in range(self._ROWS):
            cand = sorted(
                (
                    (float(scores_f32[r, t, j]), r, int(idx[r, t, j]))
                    for r in range(_DCP)
                    for j in range(self._K)
                    if idx[r, t, j] >= 0
                ),
                reverse=True,
            )
            got = set()
            for r, out in enumerate(outs):
                n = int((out[t] >= 0).sum())
                np.testing.assert_array_equal(out[t][n:], -1, f"row {t} rank {r}")
                mine = set(idx[r, t][idx[r, t] >= 0].tolist())
                self.assertTrue(set(out[t][:n].tolist()) <= mine, f"row {t} rank {r}")
                got |= {(r, int(g)) for g in out[t][:n]}
            if len(cand) <= self._K:
                self.assertEqual(got, {(r, g) for _, r, g in cand}, t)
                continue
            kth = cand[self._K - 1][0]
            must = {(r, g) for s, r, g in cand if s > kth}
            ties = {(r, g) for s, r, g in cand if s == kth}
            self.assertEqual(len(got), self._K, f"row {t}")
            self.assertTrue(must <= got <= must | ties, f"row {t}")

    def test_ties_at_kth_score(self):
        rng = np.random.default_rng(0)
        # Rounded to integers: many ties, including negatives and zero.
        scores = np.round(rng.standard_normal((_DCP, self._ROWS, self._K)) * 2)
        self._check(scores.astype(np.float32), np.ones(scores.shape, bool))

    def test_fewer_valid_than_k(self):
        rng = np.random.default_rng(2)
        scores = -np.abs(rng.standard_normal((_DCP, self._ROWS, self._K)))
        valid = rng.random(scores.shape) > 0.9
        self._check(scores.astype(np.float32), valid)


class TestGatherPages(CustomTestCase):
    """The prefill reads its stripe pages with a DMA kernel instead of an XLA
    gather (which laid out the whole cache again); it must return cache[ids]."""

    def test_gather_pages_equals_take(self):
        from sglang_tpu.attention.pallas.page_gather import gather_pages

        rng = np.random.default_rng(3)
        ids = rng.integers(0, 48, size=37).astype(np.int32)
        ids[5] = ids[6]  # repeated pages
        for shape in ((48, _PAGE, 4, 128), (48, _PAGE // 4, 4, 256)):
            cache = rng.integers(0, 256, size=shape, dtype=np.uint8)
            got = np.asarray(gather_pages(jnp.asarray(cache), jnp.asarray(ids)))
            np.testing.assert_array_equal(got, cache[ids])


if __name__ == "__main__":
    unittest.main()
