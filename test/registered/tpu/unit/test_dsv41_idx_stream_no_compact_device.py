# SPDX-License-Identifier: Apache-2.0
"""Device contract behind SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT.

The prefill indexer's pipelined path takes streaming_topk(unordered=True) ids and,
with the flag, skips compact_ids. CSA2's prepare_main_records needs a valid prefix:
every id >= 0 before any -1, ids in range and unique, the count = min(k, eligible
keys). The flag keeps the kernel's set unchanged (the sort only reorders it), so
this checks the prefix contract on the SparseCore kernel at the prefill shapes.
"""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

# Nightly only: ~830 s in the single-chip phase, too slow for the 45-minute TPU
# PR gate (execution budget) on this branch.
register_tpu_ci(
    est_time=900,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

os.environ.setdefault("JAX_PLATFORMS", "tpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.tuned import (
    topk_reconstruction_threshold,
)
from sglang_tpu.kernels.deepseek_v41.index_selection.selection import compact_ids
from sglang_tpu.kernels.deepseek_v41.index_selection.streaming_topk import (
    streaming_topk,
)

K = 512


def _scores(distribution, rows, width, rng):
    scores = rng.normal(size=(rows, width)).astype(np.float32)
    if distribution == "equal":
        scores[:] = 1
    elif distribution == "masked":
        scores[:, ::3] = -np.inf
        scores[:4] = -np.inf
    elif distribution == "sparse_finite":
        # Fewer finite keys than k in some rows.
        scores[:] = -np.inf
        for row in range(rows):
            keep = rng.choice(width, size=int(rng.integers(0, 2 * K)), replace=False)
            scores[row, keep] = rng.normal(size=keep.size)
    return scores


def check_valid_prefix(ids, scores, length):
    """The prefix contract for one row; returns the number of winners."""
    valid = ids >= 0
    count = int(valid.sum())
    assert valid[:count].all() and not valid[count:].any(), "a -1 inside the prefix"
    assert (ids[count:] == -1).all(), "a padding slot other than -1"
    winners = ids[:count]
    assert (winners < length).all(), "an id past the row's valid length"
    assert np.unique(winners).size == count, "a duplicate id"
    assert np.isfinite(scores[winners]).all(), "a -inf key selected"
    eligible = int(np.isfinite(scores[:length]).sum())
    assert count == min(K, eligible), (count, eligible)
    return count


@pytest.mark.parametrize("width", [65536, 262144])
@pytest.mark.parametrize("distribution", ["random", "equal", "masked", "sparse_finite"])
def test_unordered_streaming_ids_are_a_valid_prefix(width, distribution):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    rng = np.random.default_rng(23)
    rows = 64
    scores = _scores(distribution, rows, width, rng)
    lengths = np.resize(
        np.array([0, 1, 511, 512, 513, 4096, 16385, 50176, width], np.int32), rows
    )
    ids = np.asarray(
        streaming_topk(
            jnp.asarray(scores),
            valid_lengths=jnp.asarray(lengths),
            k=K,
            exclude_neg_inf=True,
            unordered=True,
            reconstruct_threshold=topk_reconstruction_threshold(K),
        )
    )[:, :K]
    sorted_ids = np.asarray(compact_ids(jnp.asarray(ids)))
    for row, length in enumerate(lengths):
        count = check_valid_prefix(ids[row], scores[row], int(length))
        # compact_ids only reorders: the same set, ascending.
        np.testing.assert_array_equal(
            np.sort(ids[row, :count]), sorted_ids[row, :count]
        )
        assert (sorted_ids[row, count:] == -1).all()


def _prefill_inputs(tokens, width, rng, groups, page=128):  # INDEX_PAGE_SIZE
    """Prefill-shaped indexer inputs: grouped requests, mixed context lengths."""
    from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.cache import (
        PAGE_ROWS,
        PackedFP8Layout,
        quantize_index_rows,
    )

    layout = PackedFP8Layout(512, page_size=page)
    keys = jnp.asarray(rng.normal(size=(layout.pages * page, 128)), jnp.bfloat16)
    values, scales, _ = quantize_index_rows(keys)
    bits = np.asarray(jax.lax.bitcast_convert_type(values, jnp.uint8))
    bits = bits.astype(np.uint32).reshape(-1, 32, 4)
    words = bits[..., 0] | bits[..., 1] << 8 | bits[..., 2] << 16 | bits[..., 3] << 24
    fields = np.concatenate(
        (words.view(np.int32), np.asarray(scales).view(np.int32)[:, None]), axis=1
    )
    records = np.arange(len(keys))
    words_at = (records // page * layout.page_stride * 128)[:, None]
    words_at = (
        words_at + np.arange(PAGE_ROWS)[None, :] * page + (records % page)[:, None]
    )
    pool = np.zeros(layout.pages * layout.page_stride * 128, np.int32)
    pool[words_at] = fields
    pool = jnp.asarray(pool.reshape(-1, 128))
    table = rng.integers(0, layout.pages, (groups, width // page)).astype(np.int32)
    per = tokens // groups
    requests = np.repeat(np.arange(groups), per).astype(np.int32)
    base = np.minimum(np.resize([width, 50_000, 600, 12_000], groups), width)
    lengths = np.concatenate([b - per + 1 + np.arange(per) for b in base])
    lengths = np.clip(lengths, 0, width).astype(np.int32)
    if groups > 2:
        # A trailing padding request: no visible keys, request id -1.
        lengths[-per:] = 0
        requests[-per:] = -1
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, page)
    return pool, table, requests, lengths, q, weights, layout_args


def run_prefill_select(inputs, tokens, width, *, no_compact):
    """select_fp8_indexer_jax as the prefill indexer calls it (IDX_BLOCK_COMPACT on).
    Returns (compiled, args): traced and compiled inside the flag's override (the flag
    is read at trace time), with every serving input a runtime argument."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels.deepseek_v41.index_selection.selection import (
        select_fp8_indexer_jax,
    )

    pool, table, requests, lengths, q, weights, layout_args = inputs

    def run(q, w, n, pool, table, requests):
        return select_fp8_indexer_jax(
            q,
            (pool,),
            table,
            w,
            n,
            jnp.full((tokens, 0), -1, jnp.int32),
            requests,
            n.max().reshape(1),
            layout_args,
            K,
            8,
            False,
            False,
            True,
            width,
            compact=True,
        )[0]

    args = (
        q,
        weights,
        jnp.asarray(lengths),
        pool,
        jnp.asarray(table),
        jnp.asarray(requests),
    )
    with tpu_envs.SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT.override(no_compact):
        compiled = jax.jit(run).lower(*args).compile()  # a fresh function per setting
    return compiled, args


def sort_count(compiled) -> int:
    return compiled.as_text().count(" sort(")


# Score widths above one 64K K tile take the chunked prefill path (streaming top-k);
# a 64K-wide layer takes block top-k, whose ids are already ascending (F3).
@pytest.mark.parametrize(
    "tokens,groups,width", [(2048, 1, 524288), (2048, 4, 524288), (1024, 2, 262144)]
)
def test_prefill_select_same_set_valid_prefix(tokens, groups, width):
    """End to end through the scorer and the pipelined streaming top-k: with the
    flag the ids are the same set per row as the sorted default, as a valid prefix."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    rng = np.random.default_rng(31 + groups)
    inputs = _prefill_inputs(tokens, width, rng, groups)
    lengths = inputs[3]
    off_fn, args = run_prefill_select(inputs, tokens, width, no_compact=False)
    on_fn, _ = run_prefill_select(inputs, tokens, width, no_compact=True)
    # Engagement: the compiled program has fewer sorts with the flag.
    assert sort_count(on_fn) < sort_count(off_fn), (
        sort_count(on_fn),
        sort_count(off_fn),
    )
    off, on = np.asarray(off_fn(*args)), np.asarray(on_fn(*args))
    for row in range(tokens):
        n_off = int((off[row] >= 0).sum())
        valid = on[row] >= 0
        n_on = int(valid.sum())
        assert n_on == n_off, row
        assert valid[:n_on].all() and (on[row, n_on:] == -1).all(), (
            f"row {row}: not a valid prefix"
        )
        np.testing.assert_array_equal(
            np.sort(on[row, :n_on]), off[row, :n_off], err_msg=f"row {row}"
        )
        assert (on[row, :n_on] < int(lengths[row])).all(), (
            f"row {row}: id past its length"
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
