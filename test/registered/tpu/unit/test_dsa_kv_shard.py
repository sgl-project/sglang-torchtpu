# SPDX-License-Identifier: Apache-2.0
"""DSA caches sharded by page across an attention-TP group.

Each of S ranks holds the pages g with g % S == its role, at local page g // S,
for the index keys (dsa_index_shard.py) and the latent (mla_sparse/kv_shard.py).
What must hold:

* shard_index_tables: each sequence's own pages in order, the own token count,
  and each query row's visible count in that rank's local positions;
* the threshold merge keeps, over all ranks, exactly the k best candidates of
  each row (ties in (rank, slot) order), or every valid one when fewer;
* end to end on the real kernels: each rank stores exactly its own keys, and the
  union of the ranks' merged rows equals the unsharded indexer's top-k when every
  rank sends all its candidates;
* the sharded attention over local rows and the local page table attends the
  same keys as over global rows and the allocator table;
* live_shard_pages lists each role's live pages once, in order, with every
  role's count (pages shared by requests, a window, the padding row);
* shard_page_gather rebuilds, on every device, every live page of the batch bit
  for bit (latent and index-key buffers, scattered page ids, roles owning
  nothing, a window-limited gather, a shared prefix, a cached prefix far from
  the new pages), and attending a window over that scratch equals the
  per-query kernel over the unsharded cache bit for bit;
* the one-shot all-to-all merge of the latent shards' partials equals the
  reference merge.
"""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=300,
    suite="nightly-tpu-4-v7",
    nightly=True,
    chips=4,
    labels=["singlehost", "glm-loop"],
)

assert "jax" not in sys.modules
os.environ.setdefault("JAX_PLATFORMS", "tpu")

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention.pallas.dsa_index_shard import (
    BITS_NEG_INF,
    dsa_indexer_step_shard,
    merge_shard_topk,
    shard_index_tables,
)
from sglang_tpu.attention.pallas.mla_sparse.kv_shard import (
    merge_partials,
    merge_partials_a2a,
)

_SHARDS = 16
_PAGE = 128
_TOPK = 2048
_HEADS = 32
_DIM = 128
_WEIGHT_SCALE = float(_DIM**-0.5 * _HEADS**-0.5)
_META = ("page_indices", "kv_lens", "cu_q_lens", "distribution")


def _on_tpu() -> bool:
    return jax.devices()[0].platform == "tpu"


def _world() -> int:
    """Mesh size for the group tests: a power of two, at most 8 devices."""
    n = min(len(jax.devices()), 8)
    return 1 << (n.bit_length() - 1)


def _on_mesh(fn, *args, world):
    """``fn`` on a ``world``-device mesh, every argument split on its leading axis."""
    mesh = jax.make_mesh((world,), ("model",))
    mapped = jax.jit(
        jax.shard_map(
            fn, mesh=mesh, in_specs=P("model"), out_specs=P("model"), check_vma=False
        )
    )
    sharded = NamedSharding(mesh, P("model"))
    return mapped(*(jax.device_put(a, sharded) for a in args))


def _batch(requests, *, seed, pps_extra=2, pool_pages=None):
    """``requests`` [(q_len, kv_len)] plus one padding row: page table with random
    allocator ids."""
    rng = np.random.default_rng(seed)
    need = [-(-kv // _PAGE) for _, kv in requests]
    pps = max(need) + pps_extra
    num_pages = pool_pages or (1 + sum(need) + 7)
    perm = 1 + rng.permutation(num_pages - 1)
    max_seqs = len(requests) + 1  # one padded row
    pages = np.zeros((max_seqs, pps), np.int32)
    kv_lens = np.zeros(max_seqs, np.int32)
    cu = np.zeros(max_seqs + 1, np.int32)
    used = 0
    for s, (q, kv) in enumerate(requests):
        pages[s, : need[s]] = perm[used : used + need[s]]
        used += need[s]
        kv_lens[s] = kv
        cu[s + 1] = cu[s] + q
    pages[-1] = pages[0]
    kv_lens[-1] = 1
    cu[-1] = cu[-2] + 1
    return dict(
        page_indices=pages.reshape(-1),
        kv_lens=kv_lens,
        cu_q_lens=cu,
        distribution=np.asarray([0, 0, len(requests)], np.int32),
        num_tokens=int(cu[-1]),
        num_pages=num_pages,
        requests=requests,
    )


def _seq_pages(b):
    return b["page_indices"].reshape(len(b["kv_lens"]), -1)


def _tables_bruteforce(b, role):
    """NumPy: own pages per sequence, own token count, visible count per row."""
    pages = _seq_pages(b)
    local = np.zeros(pages.shape, np.int32)
    lens = np.zeros(len(b["kv_lens"]), np.int32)
    rows = np.zeros(b["num_tokens"], np.int32)
    tok = 0
    for s, (q, kv) in enumerate(b["requests"]):
        n = -(-kv // _PAGE)
        own = [j for j in range(n) if pages[s, j] % _SHARDS == role]
        local[s, : len(own)] = pages[s, own] // _SHARDS
        positions = [
            j * _PAGE + o for j in own for o in range(_PAGE) if j * _PAGE + o < kv
        ]
        lens[s] = len(positions)
        for i in range(q):
            p = kv - q + i
            rows[tok + i] = sum(1 for x in positions if x <= p)
        tok += q
    return local, lens, rows


def _local_to_global(b, role, rows):
    """Map a rank's local positions back to sequence positions (NumPy)."""
    pages = _seq_pages(b)
    out = np.full(rows.shape, -1, np.int64)
    tok = 0
    for s, (q, kv) in enumerate(b["requests"]):
        n = -(-kv // _PAGE)
        own = [j for j in range(n) if pages[s, j] % _SHARDS == role]
        for i in range(q):
            r = rows[tok + i]
            ok = r >= 0
            j = np.asarray(own, np.int64)[np.where(ok, r // _PAGE, 0)] if own else 0
            out[tok + i] = np.where(ok, j * _PAGE + r % _PAGE, -1)
        tok += q
    return out


class TestShardIndexTables(CustomTestCase):
    def test_tables_match_bruteforce(self):
        # Decode rows, a verify-like request and a short prefill on one table.
        b = _batch([(1, 9000), (6, 5000), (300, 2700), (1, 130)], seed=1)
        real = len(b["requests"])
        for role in (0, 3, 15):
            got = jax.jit(
                shard_index_tables,
                static_argnames=("shards", "page_size", "num_tokens"),
            )(
                *(jnp.asarray(b[k]) for k in _META), jnp.asarray([role], jnp.int32),
                shards=_SHARDS, page_size=_PAGE, num_tokens=b["num_tokens"],
            )  # fmt: skip
            local, lens, rows = _tables_bruteforce(b, role)
            got_local = np.asarray(got[0]).reshape(local.shape)
            np.testing.assert_array_equal(got_local[:real], local[:real])
            np.testing.assert_array_equal(np.asarray(got[1])[:real], lens[:real])
            np.testing.assert_array_equal(np.asarray(got[2]), rows)
            ids = np.asarray(got[3]).reshape(local.shape)
            np.testing.assert_array_equal(ids % _SHARDS, role)
            np.testing.assert_array_equal(ids[:real] // _SHARDS, local[:real])


def _random_candidates(rng, num_tokens, width, valid_frac=0.9, ties=False):
    scores = rng.normal(size=(_SHARDS, num_tokens, width)).astype(np.float32)
    if ties:
        scores = np.round(scores * 2) / 2  # many equal values at the k-th score
    idx = (
        np.stack(
            [rng.permutation(4 * width)[:width] for _ in range(_SHARDS * num_tokens)]
        )
        .reshape(_SHARDS, num_tokens, width)
        .astype(np.int32)
    )
    drop = rng.random((_SHARDS, num_tokens, width)) > valid_frac
    idx[drop] = -1
    bits = scores.view(np.int32).copy()
    bits[idx < 0] = BITS_NEG_INF
    return idx, bits


def _merge_reference(bits, own_idx, role, topk):
    """NumPy: candidates ranked by score, ties in (rank, slot) order; this
    rank's among the first ``topk``."""
    shards, num_tokens, width = bits.shape
    keys = bits.astype(np.int64)
    keys = np.where(keys < 0, keys ^ 0x7FFFFFFF, keys)  # float order
    keys = keys.transpose(1, 0, 2).reshape(num_tokens, -1)
    order = np.argsort(-keys, axis=1, kind="stable")
    chosen = np.zeros_like(keys, bool)
    np.put_along_axis(chosen, order[:, :topk], True, axis=1)
    chosen = chosen.reshape(num_tokens, shards, width)[:, role]
    return np.where(chosen & (own_idx >= 0), own_idx, -1)


class TestMergeShardTopk(CustomTestCase):
    def test_matches_sort_reference(self):
        cases = {
            "random": dict(seed=0, num_tokens=13, width=256),
            "ties fill exactly k": dict(seed=1, num_tokens=9, width=256, ties=True),
            "fewer than k valid": dict(seed=2, num_tokens=8, width=128, valid_frac=0.5),
            # Every rank sends all its candidates: the merge is the exact top-k.
            "width k": dict(seed=3, num_tokens=3, width=_TOPK),
        }
        for name, case in cases.items():
            with self.subTest(name):
                rng = np.random.default_rng(case.pop("seed"))
                idx, bits = _random_candidates(rng, **case)
                valid = (idx >= 0).sum(axis=(0, 2))
                kept = np.zeros(idx.shape[1], np.int64)
                for role in range(_SHARDS):
                    got = np.asarray(
                        merge_shard_topk(
                            jnp.asarray(bits), jnp.asarray(idx[role]),
                            jnp.asarray([role], jnp.int32), topk=_TOPK,
                        )
                    )  # fmt: skip
                    want = _merge_reference(bits, idx[role], role, _TOPK)
                    np.testing.assert_array_equal(got, want)
                    kept += (got >= 0).sum(axis=1)
                np.testing.assert_array_equal(kept, np.minimum(valid, _TOPK))


def _hot_keys(rng, num_tokens_total, hot_frac):
    """Keys with a shared direction on a random subset of pages (top-k clusters
    on those pages); the rest iid."""
    keys = rng.normal(size=(num_tokens_total, _DIM)).astype(np.float32)
    pages = -(-num_tokens_total // _PAGE)
    hot = rng.random(pages) < hot_frac
    direction = rng.normal(size=_DIM).astype(np.float32)
    mask = np.repeat(hot, _PAGE)[:num_tokens_total]
    keys[mask] += 3.0 * direction
    return keys, direction


def _index_cache(b, prefix_keys):
    """Unsharded index-key cache with every request's prefix keys stored."""
    from sglang_tpu.attention.pallas.dsa_index_topk import (
        _store_keys,
        index_key_cache_shape,
    )
    from sglang_tpu.attention.pallas.util import quantize_fp8_ue8m0

    cache = jnp.zeros(index_key_cache_shape(b["num_pages"], _PAGE, _DIM), jnp.uint8)
    # Prefill each request's prefix as one batch (one row per prefix token).
    prefix_lens = np.zeros(len(b["kv_lens"]), np.int32)
    for s, (q, kv) in enumerate(b["requests"]):
        prefix_lens[s] = kv - q
    cu = np.concatenate([[0], np.cumsum(prefix_lens)]).astype(np.int32)
    k_fp8, _, k_byte = quantize_fp8_ue8m0(jnp.asarray(prefix_keys))
    return _store_keys(
        cache, k_fp8, k_byte, jnp.asarray(prefix_lens), jnp.asarray(b["page_indices"]),
        jnp.asarray(cu), jnp.asarray([0, 0, len(prefix_lens)], jnp.int32),
    )  # fmt: skip


@unittest.skipUnless(_on_tpu(), "StreamIndex scoring + SparseCore top-k need a TPU")
class TestShardedIndexerKernels(CustomTestCase):
    def _compare(self, requests, decode_query_size, seed, hot_frac):
        """Every rank scores its own pages and sends all its candidates: each
        stores exactly its own keys, and the merged rows are the unsharded top-k."""
        from sglang_tpu.attention.pallas.dsa_index_topk import dsa_indexer_step

        rng = np.random.default_rng(seed)
        b = _batch(requests, seed=seed)
        num_tokens = b["num_tokens"]
        prefix = sum(kv - q for q, kv in requests)
        keys, direction = _hot_keys(rng, prefix + num_tokens, hot_frac)
        cache = _index_cache(b, keys[:prefix])
        query = rng.normal(size=(num_tokens, _HEADS, _DIM)).astype(np.float32)
        query += direction[None, None] * (hot_frac > 0)
        step = (
            jnp.asarray(query),
            jnp.asarray(keys[prefix:]),
            jnp.asarray(rng.uniform(0.25, 1.75, (num_tokens, _HEADS)), jnp.float32),
        )
        meta = [
            jnp.asarray(b[k])
            for k in ("kv_lens", "page_indices", "cu_q_lens", "distribution")
        ]
        want, want_cache = dsa_indexer_step(
            *step, cache, *meta, weight_scale=_WEIGHT_SCALE, topk=_TOPK,
            decode_query_size=decode_query_size,
        )  # fmt: skip
        want, want_cache = np.asarray(want), np.asarray(want_cache)

        local_pages = -(-b["num_pages"] // _SHARDS) + 1
        host = np.asarray(cache)
        idxs, scores = [], []
        for role in range(_SHARDS):
            mine = host[role::_SHARDS]
            mine = np.concatenate(
                [mine, np.zeros((local_pages - len(mine), *host.shape[1:]), np.uint8)]
            )
            tables = shard_index_tables(
                *(jnp.asarray(b[k]) for k in _META), jnp.asarray([role], jnp.int32),
                shards=_SHARDS, page_size=_PAGE, num_tokens=num_tokens,
            )  # fmt: skip
            idx, sc, new_cache = dsa_indexer_step_shard(
                *step, jnp.asarray(mine), *meta, *tables[:3],
                jnp.asarray([role], jnp.int32), weight_scale=_WEIGHT_SCALE,
                topk=_TOPK, shards=_SHARDS, decode_query_size=decode_query_size,
            )  # fmt: skip
            own = want_cache[role::_SHARDS]
            np.testing.assert_array_equal(np.asarray(new_cache)[: len(own)], own)
            idxs.append(np.asarray(idx))
            scores.append(np.asarray(sc))
        all_scores = jnp.asarray(np.stack(scores))
        rows = [
            _local_to_global(
                b, role,
                np.asarray(
                    merge_shard_topk(
                        all_scores, jnp.asarray(idxs[role]),
                        jnp.asarray([role], jnp.int32), topk=_TOPK,
                    )
                ),
            )
            for role in range(_SHARDS)
        ]  # fmt: skip
        hits = total = 0
        for t in range(num_tokens - 1):  # the last row is padding
            ref = set(want[t][want[t] >= 0].tolist())
            got = set()
            for role in range(_SHARDS):
                got |= set(rows[role][t][rows[role][t] >= 0].tolist())
            hits += len(ref & got)
            total += len(ref)
            self.assertLessEqual(len(got), _TOPK)
        # The unsharded top-k up to equal scores at the cut.
        self.assertGreaterEqual(hits / max(total, 1), 0.999)

    def test_decode_rows(self):
        # Clustered keys put most of a row's top-k on a few ranks; the short
        # request leaves most roles without a page.
        self._compare([(1, 40_000), (1, 9_000), (1, 700)], 1, 0, 0.05)

    def test_verify_rows(self):
        self._compare([(6, 20_000), (6, 6_000)], 6, 2, 0.02)


@unittest.skipUnless(_on_tpu(), "the latent store is a SparseCore scatter")
class TestShardAttentionLocalRows(CustomTestCase):
    def test_local_rows_attend_the_same_keys(self):
        """The kv-shard attention over a rank's local positions and the local page
        table equals it over global positions and the allocator table."""
        import ml_dtypes

        from sglang_tpu.attention.pallas.mla_sparse_fused import (
            sparse_mla_attention_kv_shard,
        )

        rng = np.random.default_rng(11)
        b = _batch([(1, 9000), (1, 3000)], seed=11)
        local_pages = -(-b["num_pages"] // _SHARDS)
        tokens, heads, width = b["num_tokens"], 64, 1024
        f8 = ml_dtypes.float8_e4m3fn
        q = (
            jnp.asarray(rng.normal(size=(tokens, heads, 512)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(tokens, heads, 64)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(tokens, 512)).astype(f8)),
            jnp.asarray(rng.normal(size=(tokens, 64)).astype(f8)),
        )
        nope = rng.integers(0, 0x70, (local_pages, _PAGE, 4, 128), dtype=np.uint8)
        rope = rng.integers(0, 0x70, (local_pages, _PAGE // 4, 4, 128), dtype=np.uint8)
        role = 5
        global_rows = np.full((tokens, _TOPK), -1, np.int32)
        local_rows = np.full((tokens, width), -1, np.int32)
        pages = _seq_pages(b)
        for t, (_, kv) in enumerate(b["requests"]):
            picks = rng.permutation(kv)[:_TOPK]
            global_rows[t, : len(picks)] = picks
            own_pages = [
                j for j in range(-(-kv // _PAGE)) if pages[t, j] % _SHARDS == role
            ]
            local = [
                own_pages.index(p // _PAGE) * _PAGE + p % _PAGE
                for p in picks
                if pages[t, p // _PAGE] % _SHARDS == role
            ]
            local_rows[t, : len(local)] = local
        tables = shard_index_tables(
            *(jnp.asarray(b[k]) for k in _META), jnp.asarray([role], jnp.int32),
            shards=_SHARDS, page_size=_PAGE, num_tokens=tokens,
        )  # fmt: skip
        step = jax.jit(
            lambda *a, rows_page_indices=None: sparse_mla_attention_kv_shard(
                *a, sm_scale=float(256**-0.5), k_scale=1.0, shards=_SHARDS,
                rows_page_indices=rows_page_indices,
            )
        )  # fmt: skip
        meta = (
            jnp.asarray(b["kv_lens"]), jnp.asarray(b["page_indices"]),
            jnp.asarray(b["cu_q_lens"]), jnp.asarray(b["distribution"]),
        )  # fmt: skip
        want, want_lse, _, _ = step(
            *q, jnp.asarray(nope), jnp.asarray(rope), *meta,
            jnp.asarray(global_rows), jnp.asarray([role], jnp.int32),
        )  # fmt: skip
        got, got_lse, _, _ = step(
            *q, jnp.asarray(nope), jnp.asarray(rope), *meta,
            jnp.asarray(local_rows), jnp.asarray([role], jnp.int32),
            rows_page_indices=tables[3],
        )  # fmt: skip
        real = tokens - 1
        diff = np.abs(np.asarray(got, np.float32) - np.asarray(want, np.float32))[:real]
        self.assertLess(float(diff.max()), 1e-2)
        np.testing.assert_allclose(
            np.asarray(got_lse)[:real],
            np.asarray(want_lse)[:real],
            rtol=1e-5,
            atol=1e-5,
        )


def _latent_batch(requests, world, seed):
    """``requests`` [(prefix, new)] over a pool of world * 48 pages, with caches
    of finite FP8 bytes."""
    b = _batch([(q, p + q) for p, q in requests], seed=seed, pool_pages=world * 48)
    rng = np.random.default_rng(seed + 100)
    n = b["num_pages"]
    b["nope"] = rng.integers(0, 0x70, (n, _PAGE, 4, 128), dtype=np.uint8)
    b["rope"] = rng.integers(0, 0x70, (n, _PAGE // 4, 4, 128), dtype=np.uint8)
    return b


def _gather(buffers, b, world, window=0, order=False):
    """Every device's scratch of ``buffers`` ([L * world, ...], device r holding
    pages r::world) gathered for batch ``b``; ``order``: with an ordering operand."""
    from sglang_tpu.kernels.mla_shard_gather import (
        live_shard_pages,
        shard_page_gather,
    )

    def per_device(*args):
        *bufs, pages, kv_lens, cu, dist, role = args
        own, counts = live_shard_pages(
            pages[0], kv_lens[0], cu[0], dist[0], role[0], shards=world,
            page_size=_PAGE, local_pages=bufs[0].shape[1], window=window,
        )  # fmt: skip
        outs = shard_page_gather(
            tuple(x[0] for x in bufs), own, counts, role[0], shards=world,
            order=role[0].astype(jnp.float32) if order else None,
        )  # fmt: skip
        return tuple(out[None] for out in outs)

    local = [np.stack([x[r::world] for r in range(world)]) for x in buffers]
    rep = [np.stack([b[k]] * world) for k in _META]
    roles = np.arange(world, dtype=np.int32)[:, None]
    return [
        np.asarray(x) for x in _on_mesh(per_device, *local, *rep, roles, world=world)
    ]


def _requests_batch(page_lists, kv_lens, q_lens, num_pages):
    """A batch with explicit page lists per request (ids may repeat across
    requests) plus one padding row."""
    pps = max(len(p) for p in page_lists) + 2
    n = len(page_lists)
    pages = np.zeros((n + 1, pps), np.int32)
    cu = np.zeros(n + 2, np.int32)
    for s, p in enumerate(page_lists):
        pages[s, : len(p)] = p
        cu[s + 1] = cu[s] + q_lens[s]
    pages[-1] = pages[0]
    cu[-1] = cu[-2] + 1
    return dict(
        page_indices=pages.reshape(-1),
        kv_lens=np.asarray(list(kv_lens) + [1], np.int32),
        cu_q_lens=cu,
        distribution=np.asarray([0, 0, n], np.int32),
        num_tokens=int(cu[-1]),
        num_pages=num_pages,
        requests=list(zip(q_lens, kv_lens)),
    )


def _with_latent(b, seed):
    rng = np.random.default_rng(seed + 100)
    n = b["num_pages"]
    b["nope"] = rng.integers(0, 0x70, (n, _PAGE, 4, 128), dtype=np.uint8)
    b["rope"] = rng.integers(0, 0x70, (n, _PAGE // 4, 4, 128), dtype=np.uint8)
    return b


def _live_pages(b, window=0):
    """Allocator ids of the pages a ``window``-token look-back (0: all) reaches."""
    pages = _seq_pages(b)
    out = set()
    for s, (q, kv) in enumerate(b["requests"]):
        first = max(0, kv - q - (window - 1)) // _PAGE if window else 0
        out |= set(pages[s, first : -(-kv // _PAGE)].tolist())
    return sorted(out)


class TestLiveShardPages(CustomTestCase):
    def test_matches_bruteforce(self):
        """Every live page listed once, ascending, with every role's count."""
        from sglang_tpu.kernels.mla_shard_gather import live_shard_pages

        shards, local_pages = 4, 40
        shared = [5, 9, 13, 2]
        runs = [1 + 4 * i for i in range(12)] + [4 * 30 + 4 * i for i in range(5)]
        cases = {
            "scattered pages": (_batch([(200, 3000), (60, 100), (40, 900)], seed=0,
                                       pool_pages=shards * local_pages), 0),
            "shared prefix": (_requests_batch(
                [shared + [100, 101], shared + [140], [3, 77]], [700, 600, 256],
                [100, 88, 1], shards * local_pages), 0),
            "window": (_batch([(100, 3000), (5, 900)], seed=1,
                              pool_pages=shards * local_pages), 256),
            "runs of consecutive pages": (_requests_batch(
                [runs], [len(runs) * _PAGE], [64], shards * local_pages), 0),
        }  # fmt: skip
        for name, (b, window) in cases.items():
            want = [set() for _ in range(shards)]
            for g in _live_pages(b, window):
                want[g % shards].add(g // shards)
            for role in range(shards):
                with self.subTest(name, role=role):
                    pages, counts = live_shard_pages(
                        *(jnp.asarray(b[k]) for k in _META),
                        jnp.asarray([role], jnp.int32), shards=shards,
                        page_size=_PAGE, local_pages=local_pages, window=window,
                    )  # fmt: skip
                    pages, counts = np.asarray(pages), np.asarray(counts)
                    own = pages[: counts[role]]
                    self.assertTrue(np.all(np.diff(own) > 0))
                    self.assertEqual(own.tolist(), sorted(want[role]))
                    np.testing.assert_array_equal(counts, [len(w) for w in want])


class TestShardPageGather(CustomTestCase):
    def setUp(self):
        self.world = _world()
        if self.world < 2:
            self.skipTest("needs >= 2 devices")

    def test_latent_pages(self):
        from sglang_tpu.kernels.mla_shard_gather import scratch_page_indices

        cases = {
            "scattered pages": ([(3000, 200), (100, 60), (900, 40)], 0, 0),
            "window limited": ([(3000, 200), (0, 100)], 128, 1),
            "few pages, some roles empty": ([(0, 64)], 0, 2),
        }
        for name, (requests, window, seed) in cases.items():
            with self.subTest(name):
                b = _latent_batch(requests, self.world, seed)
                nope, rope = _gather((b["nope"], b["rope"]), b, self.world, window)
                live = np.asarray(_live_pages(b, window))
                at = scratch_page_indices(
                    live, shards=self.world, local_pages=nope.shape[1] // self.world
                )
                for d in range(self.world):  # every device holds every live page
                    np.testing.assert_array_equal(nope[d][at], b["nope"][live])
                    np.testing.assert_array_equal(rope[d][at], b["rope"][live])

    def test_ordering_operand_keeps_pages(self):
        """``order=`` (an unread operand, so XLA cannot merge the call into an
        identical earlier one) gathers the same bytes."""
        from sglang_tpu.kernels.mla_shard_gather import scratch_page_indices

        b = _latent_batch([(3000, 200), (100, 60), (900, 40)], self.world, 3)
        plain = _gather((b["nope"], b["rope"]), b, self.world)
        ordered = _gather((b["nope"], b["rope"]), b, self.world, order=True)
        live = np.asarray(_live_pages(b))
        at = scratch_page_indices(
            live, shards=self.world, local_pages=plain[0].shape[1] // self.world
        )
        for d in range(self.world):
            for got, want, src in zip(ordered, plain, (b["nope"], b["rope"])):
                np.testing.assert_array_equal(got[d][at], src[live])
                np.testing.assert_array_equal(got[d][at], want[d][at])

    def test_latent_pages_cached_prefix(self):
        """Radix-cache layouts: requests sharing prefix pages, and a cached prefix
        low in the pool with the new tokens' pages at its top."""
        from sglang_tpu.kernels.mla_shard_gather import scratch_page_indices

        world = self.world
        pool = world * 48
        prefix = list(range(1, 1 + 20))
        cases = {
            "shared prefix": ([prefix + [60, 61], prefix + [90]], [2600, 2580], [40, 20]),
            "cached prefix, far new pages": (
                [prefix + list(range(pool - 6, pool))], [3300], [700]),
        }  # fmt: skip
        for seed, (name, (lists, kv, q)) in enumerate(cases.items()):
            with self.subTest(name):
                b = _with_latent(_requests_batch(lists, kv, q, pool), seed)
                nope, rope = _gather((b["nope"], b["rope"]), b, world)
                live = np.asarray(_live_pages(b))
                at = scratch_page_indices(
                    live, shards=world, local_pages=nope.shape[1] // world
                )
                for d in range(world):
                    np.testing.assert_array_equal(nope[d][at], b["nope"][live])
                    np.testing.assert_array_equal(rope[d][at], b["rope"][live])

    def test_index_key_pages(self):
        """One index-key buffer with a trash page per rank; it never moves."""
        from sglang_tpu.attention.pallas.dsa_index_topk import index_key_cache_shape
        from sglang_tpu.kernels.mla_shard_gather import scratch_page_indices

        world = self.world
        b = _batch([(512, 9000), (300, 4000)], seed=7, pool_pages=600)
        local_pages = -(-b["num_pages"] // world) + 1
        rng = np.random.default_rng(7)
        full = rng.integers(
            0, 255, index_key_cache_shape(local_pages * world, _PAGE, _DIM), np.uint8
        )
        (got,) = _gather((full,), b, world)
        scratch = np.asarray(
            scratch_page_indices(
                jnp.asarray(b["page_indices"]), shards=world, local_pages=local_pages
            )
        )
        pps = _seq_pages(b).shape[1]
        for s, (_, kv) in enumerate(b["requests"]):
            for j in range(-(-kv // _PAGE)):
                g = b["page_indices"][s * pps + j]
                for dev in range(world):
                    np.testing.assert_array_equal(
                        got[dev][scratch[s * pps + j]], full[g]
                    )

    def test_window_over_scratch_matches_unsharded(self):
        """The token split's window attention over the gathered scratch equals the
        per-query kernel over the unsharded cache bit for bit, with and without lse."""
        from sglang_tpu.attention.pallas.mla_sparse.kernel import (
            TENSORCORE_CACHE_LAYOUT,
            sparse_ragged_paged_attention,
        )
        from sglang_tpu.attention.pallas.mla_sparse_fused import (
            sparse_mla_scratch_attention,
        )

        world, heads, rows_total = self.world, 64, 256
        requests = [(2500, 150), (60, 100)]
        b = _latent_batch(requests, world, seed=3)
        nope, rope = _gather((b["nope"], b["rope"]), b, world)
        rng = np.random.default_rng(4)
        rows = np.full((rows_total, _TOPK), -1, np.int32)
        token = 0
        for p, q in requests:
            for i in range(q):
                m = min(_TOPK, p + i + 1)
                rows[token, :m] = rng.choice(p + i + 1, size=m, replace=False)
                token += 1
        q = jnp.asarray(rng.normal(size=(rows_total, heads, 576)), jnp.bfloat16)
        # One window of the batch: tokens [96, 224) of 256.
        start, win = 96, 128
        wcu = np.clip(b["cu_q_lens"] - start, 0, win).astype(np.int32)
        common = (
            jnp.asarray(b["page_indices"]),
            jnp.asarray(wcu),
            jnp.asarray(b["distribution"]),
            jnp.asarray(rows[start : start + win]),
        )
        kw = dict(sm_scale=256**-0.5, k_scale=0.6)
        real = int(wcu[b["distribution"][2]])
        for return_lse in (False, True):
            got = sparse_mla_scratch_attention(
                q[start : start + win, :, :512], q[start : start + win, :, 512:],
                jnp.asarray(nope[1]), jnp.asarray(rope[1]), *common, shards=world,
                return_lse=return_lse, **kw,
            )  # fmt: skip
            want = sparse_ragged_paged_attention(
                q[start : start + win], jnp.asarray(b["nope"]), jnp.asarray(b["rope"]),
                common[3], common[0], common[1], common[2],
                cache_layout=TENSORCORE_CACHE_LAYOUT, return_lse=return_lse, **kw,
            )  # fmt: skip
            got = got if return_lse else (got,)
            want = want if return_lse else (want,)
            np.testing.assert_array_equal(
                np.asarray(got[0][:real].astype(jnp.float32)),
                np.asarray(want[0][:real, :, :512].astype(jnp.float32)),
            )
            if return_lse:
                np.testing.assert_array_equal(
                    np.asarray(got[1][:real]), np.asarray(want[1][:real])
                )


class TestA2AMerge(CustomTestCase):
    def test_matches_reference_merge(self):
        world = _world()
        if world < 2:
            self.skipTest("needs >= 2 devices")
        heads, dim, tokens = 4, 512, 11
        rng = np.random.default_rng(5)
        out = rng.normal(size=(world, tokens, world * heads, dim)).astype(np.float32)
        out = out.astype(jnp.bfloat16)
        lse = rng.normal(size=(world, tokens, world * heads)).astype(np.float32) * 3
        lse[1, 2] = np.finfo(np.float32).min  # a rank with no candidate
        # Token 0: lses whose low half word is a bf16 NaN (even ranks) or not; the
        # transport must keep the bits (a bf16 copy moves the NaN ones by 0.25).
        nan_low, plain_low = np.array([0x4280FFC1, 0x42807FC1], np.uint32).view(
            np.float32
        )
        lse[:, 0] = np.where(np.arange(world)[:, None] % 2 == 0, nan_low, plain_low)
        got = _on_mesh(
            lambda o, l: merge_partials_a2a(o[0], l[0], world=world)[None],
            out,
            lse,
            world=world,
        )
        got = np.asarray(got.astype(jnp.float32))
        full = merge_partials(jnp.asarray(out).astype(jnp.float32), jnp.asarray(lse))
        full = np.asarray(full.astype(jnp.bfloat16).astype(jnp.float32))
        for rank in range(world):
            np.testing.assert_allclose(
                got[rank],
                full[:, rank * heads : (rank + 1) * heads],
                rtol=8e-3,
                atol=1e-6,
            )  # one bf16 step: the same f32 merge, fused in another order


if __name__ == "__main__":
    unittest.main()
