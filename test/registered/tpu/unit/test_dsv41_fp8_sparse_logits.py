# SPDX-License-Identifier: Apache-2.0
"""Sparse FP8 index scoring: candidate gather and candidate scores vs a dense reference."""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.ci.gate_matrix import sweep

register_tpu_ci(
    est_time=180,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)
register_tpu_ci(
    est_time=240,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

os.environ.setdefault("JAX_PLATFORMS", "tpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang_tpu.kernels.index_selection.fp8.cache import (
    quantize_index_rows,
    write_index_keys,
)
from sglang_tpu.kernels.index_selection.fp8.fused_topk import candidate_byte_table
from sglang_tpu.kernels.index_selection.fp8.pages import cache_shape
from sglang_tpu.models.deepseek_v41.kernels.index_candidates.candidates import (
    gather_candidate_keys,
)
from sglang_tpu.models.deepseek_v41.kernels.index_candidates.selection import (
    prepare_candidate_keys,
    select_fp8_prepared_topk,
    select_from_prepared_candidates,
)
from sglang_tpu.models.deepseek_v41.kernels.index_candidates.sparse import (
    candidate_windows,
    fp8_gathered_mqa_logits,
    fp8_gathered_mqa_topk,
)


def _sorted_ids(ids):
    """Valid IDs ascending with -1 at the tail, for unordered comparisons."""
    limit = np.iinfo(np.int32).max
    ids = np.sort(np.where(ids >= 0, ids, limit), axis=-1)
    return np.where(ids == limit, -1, ids)


def _candidate_fixture(counts, short, seed=371, width=4096, count=128, dup_pages=0):
    """``dup_pages``: every K page a copy of one of that many pages, so tokens at
    one in-page offset score equal (ties at the k-th score)."""
    rng = np.random.default_rng(seed)
    page_size, block, padding = 128, 8, 3
    groups = len(counts)
    num_pages = groups * width // page_size
    keys = rng.normal(size=(num_pages * page_size, 128))
    if dup_pages:
        keys = keys.reshape(num_pages, page_size, 128)
        keys = keys[rng.integers(0, dup_pages, num_pages)].reshape(-1, 128)
    keys = jnp.asarray(keys, jnp.bfloat16)
    records = jnp.arange(keys.shape[0], dtype=jnp.int32)
    cache = jax.jit(lambda c: write_index_keys(c, records, keys))(
        jnp.zeros(cache_shape(num_pages, page_size, keys.shape[-1]), jnp.uint8)
    )
    pages = rng.permutation(num_pages).reshape(groups, -1).astype(np.int32)
    # Contiguous request rows with causal lengths, then invalid padding rows.
    owners = np.concatenate(
        [np.repeat(np.arange(groups), counts), np.full(padding, -1)]
    ).astype(np.int32)
    lengths = []
    for size in counts:
        top = rng.integers(64, 512) if short else rng.integers(width // 2, width)
        lengths.append(np.maximum(top - size + 1 + np.arange(size), 1))
    lengths = np.concatenate(lengths + [np.full(padding, width)]).astype(np.int32)
    tokens = owners.size
    candidates = np.full((tokens, count), -1, np.int32)
    for row in range(tokens):
        chosen = rng.choice(width // block, count - 8, replace=False)
        candidates[row, : chosen.size] = np.sort(chosen)
    raw_q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.bfloat16)
    q, scales, _ = quantize_index_rows(raw_q)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32) * scales
    return dict(
        page_size=page_size,
        cache=cache,
        pages=pages,
        owners=owners,
        lengths=lengths,
        candidates=candidates,
        q=q,
        weights=weights,
        width=width,
        block=block,
    )


def _decode_keys(cache, records):
    page_size = cache.shape[-1]
    raw = cache[records // page_size, :, :, records % page_size]
    keys = raw[:, :-1].reshape(records.size, -1).view(jnp.float8_e4m3fn)
    scales = jax.lax.bitcast_convert_type(raw[:, -1], jnp.float32)
    return (keys.astype(jnp.float32) * scales[:, None]).astype(jnp.bfloat16)


def _reference_scores(f):
    """Dense FP32 scores from decoded keys, -inf outside the visible context."""
    page_size, width = f["page_size"], f["width"]
    position = np.arange(width)
    scores = np.full((f["owners"].size, width), -np.inf, np.float32)
    for group in range(f["pages"].shape[0]):
        rows = np.flatnonzero(f["owners"] == group)
        records = (
            f["pages"][group, position // page_size] * page_size + position % page_size
        )
        keys = _decode_keys(f["cache"], jnp.asarray(records))
        logits = jnp.einsum(
            "qhd,kd->qhk",
            f["q"][rows].astype(jnp.float32),
            keys.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        dense = np.asarray(
            (jnp.maximum(logits, 0) * f["weights"][rows][..., None]).sum(1)
        )
        visible = position[None] < f["lengths"][rows][:, None]
        scores[rows] = np.where(visible, dense, -np.inf)
    return scores


def _assert_top_scores(selected, scores, allowed, k, ordered):
    for row in range(selected.shape[0]):
        ids = selected[row][selected[row] >= 0]
        live = np.flatnonzero(allowed[row])
        assert np.unique(ids).size == ids.size, row
        assert np.all(allowed[row, ids]), row
        assert ids.size == min(k, live.size), (row, ids.size, live.size)
        if ordered:
            np.testing.assert_array_equal(selected[row, : ids.size], np.sort(ids))
        if ids.size < live.size:
            rest = np.setdiff1d(live, ids)
            tolerance = 1e-2 * np.abs(scores[row, live]).max()
            assert scores[row, ids].min() >= scores[row, rest].max() - tolerance, row


# Per-request query counts: decode, uniform and mixed speculative widths
# (odd counts stay unpaired), and prefill-sized requests.
@pytest.mark.parametrize(
    "counts",
    sweep(
        (
            (1,) * 8,
            (2,) * 4,
            (3,) * 4,
            (4,) * 3,
            (6,) * 2,
            (1, 3, 2, 6, 5),
            (257, 128),
        ),
        (
            (1,) * 8,
            (1, 3, 2, 6, 5),
            (257, 128),
        ),
    ),
)
@pytest.mark.parametrize("unordered", [False, True])
def test_candidate_scoring_matches_dense_reference_real_tpu(counts, unordered):
    assert jax.default_backend() == "tpu"
    f = _candidate_fixture(counts, short=False)
    k, block, width = 512, f["block"], f["width"]
    pages, owners, lengths, candidates = map(
        jnp.asarray, (f["pages"], f["owners"], f["lengths"], f["candidates"])
    )
    prepared = jax.jit(
        lambda: prepare_candidate_keys(
            f["cache"],
            pages,
            candidates,
            owners,
            block,
            width,
        )
    )()
    select = jax.jit(
        lambda q, w: select_from_prepared_candidates(
            q, w, lengths, prepared, k, block, unordered, width
        )
    )
    selected = np.asarray(select(f["q"], f["weights"]))
    # A prepared union is reused by later layers with other queries.
    # Unordered selection fixes the set, not its order.
    reused = np.asarray(select(f["q"], f["weights"] * 2))
    if unordered:
        reused, expected = _sorted_ids(reused), _sorted_ids(selected)
    else:
        expected = selected
    np.testing.assert_array_equal(reused, expected)
    scores = _reference_scores(f)
    position = np.arange(width)
    member = np.stack(
        [np.isin(position // block, row[row >= 0]) for row in f["candidates"]]
    )
    allowed = (
        (f["owners"] >= 0)[:, None] & (position[None] < f["lengths"][:, None]) & member
    )
    assert selected.shape == (f["owners"].size, k)
    _assert_top_scores(selected, scores, allowed, k, ordered=not unordered)


@pytest.mark.parametrize(
    "counts",
    sweep(
        ((1,) * 8, (2,) * 4, (3,) * 4, (6,), (6,) * 2, (6,) * 4, (1, 3, 2, 6, 5)),
        ((6,), (6,) * 2, (1, 3, 2, 6, 5)),
    ),
)
@pytest.mark.parametrize("short", [False, True])
def test_fused_topk_matches_the_sparsecore_select_real_tpu(counts, short):
    """SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS: the TensorCore top-k fused into
    the gathered scorer returns what the SparseCore top-k + compact sort returns,
    and its scores match the unfused scorer bit for bit."""
    assert jax.default_backend() == "tpu"
    f = _candidate_fixture(counts, short=short)
    k, block, width = 512, f["block"], f["width"]
    pages, owners, lengths, candidates = map(
        jnp.asarray, (f["pages"], f["owners"], f["lengths"], f["candidates"])
    )
    prepared = jax.jit(
        lambda: prepare_candidate_keys(
            f["cache"],
            pages,
            candidates,
            owners,
            block,
            width,
        )
    )()
    sparsecore = jax.jit(
        lambda q, w: select_from_prepared_candidates(
            q, w, lengths, prepared, k, block, True, width
        )
    )
    fused = jax.jit(
        lambda q, w: select_fp8_prepared_topk(q, w, lengths, prepared, k, block, width)
    )
    for scale in (1.0, 2.0):
        weights = f["weights"] * scale
        np.testing.assert_array_equal(
            np.asarray(fused(f["q"], weights)),
            _sorted_ids(np.asarray(sparsecore(f["q"], weights))),
        )
    if short:
        return
    keys, block_ids, offsets, valid, spans = prepared
    windows = candidate_windows(block_ids, spans, jnp.where(valid, lengths, 0), block)
    capacity = block_ids.shape[1] * block
    _, debug = fp8_gathered_mqa_topk(
        f["q"],
        keys,
        f["weights"],
        windows,
        candidate_byte_table(block_ids, block),
        query_start_loc=offsets,
        output_width=capacity,
        k=k,
        block=block,
        debug_scores=True,
    )
    plain = fp8_gathered_mqa_logits(
        f["q"],
        keys,
        f["weights"],
        windows,
        query_start_loc=offsets,
        output_width=capacity,
    )
    np.testing.assert_array_equal(
        np.asarray(debug).view(np.uint32), np.asarray(plain).view(np.uint32)
    )


@pytest.mark.parametrize("dup_pages", [1, 3])
@pytest.mark.parametrize("counts", [(6,), (6,) * 2, (1, 3, 2)])
def test_fused_topk_breaks_ties_as_the_sparsecore_select_real_tpu(counts, dup_pages):
    """With K pages repeated, rows tie at the k-th score across all 2048 x 8
    candidate columns (the serving width, where the SparseCore top-k scans its
    blocks out of column order); the fused top-k still returns the SparseCore
    top-k + sort's IDs, taking ties in streaming_topk's scan order."""
    assert jax.default_backend() == "tpu"
    f = _candidate_fixture(
        counts, short=False, width=1 << 15, count=2048, dup_pages=dup_pages
    )
    k, block, width = 512, f["block"], f["width"]
    pages, owners, lengths, candidates = map(
        jnp.asarray, (f["pages"], f["owners"], f["lengths"], f["candidates"])
    )
    prepared = jax.jit(
        lambda: prepare_candidate_keys(
            f["cache"],
            pages,
            candidates,
            owners,
            block,
            width,
        )
    )()
    sparsecore = jax.jit(
        lambda q, w: select_from_prepared_candidates(
            q, w, lengths, prepared, k, block, True, width
        )
    )
    fused = jax.jit(
        lambda q, w: select_fp8_prepared_topk(q, w, lengths, prepared, k, block, width)
    )
    np.testing.assert_array_equal(
        np.asarray(fused(f["q"], f["weights"])),
        _sorted_ids(np.asarray(sparsecore(f["q"], f["weights"]))),
    )
    keys, block_ids, offsets, valid, spans = prepared
    windows = candidate_windows(block_ids, spans, jnp.where(valid, lengths, 0), block)
    scores = np.asarray(
        fp8_gathered_mqa_logits(
            f["q"],
            keys,
            f["weights"],
            windows,
            query_start_loc=offsets,
            output_width=block_ids.shape[1] * block,
        )
    )
    kth = -np.sort(-scores, axis=1)[:, k - 1 : k]
    assert np.any(np.sum(scores == kth, axis=1) > 1), "fixture has no tie at the k-th"


@pytest.mark.parametrize("page_size,head_dim", [(128, 128), (256, 128), (256, 64)])
def test_write_records_round_trip(page_size, head_dim):
    """Each written key decodes from its own slot; every other slot keeps its bytes."""
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 writes require TPU")
    # The scoring tests read keys back through the layout they were written
    # with, so only this case catches a key written to the wrong slot.
    rng = np.random.default_rng(29)
    pages = 6
    slots = pages * page_size
    # More keys than one 128-record write batch, shuffled across pages.
    records = rng.permutation(slots)[:300].astype(np.int32)
    records[::17] = -1
    records[5] = slots  # Past the cache: skipped like -1.
    keys = jnp.asarray(rng.normal(size=(records.size, head_dim)), jnp.bfloat16)
    prior = rng.integers(
        0, 256, cache_shape(pages, page_size, head_dim), dtype=np.uint8
    )
    cache = jax.jit(write_index_keys)(jnp.asarray(prior), jnp.asarray(records), keys)
    live = (records >= 0) & (records < slots)
    values, scales, _ = quantize_index_rows(keys)
    expected = (values.astype(jnp.float32) * scales[:, None]).astype(jnp.bfloat16)
    decoded = _decode_keys(cache, jnp.asarray(records[live]))
    np.testing.assert_array_equal(np.asarray(decoded), np.asarray(expected)[live])
    untouched = np.ones(slots, bool)
    untouched[records[live]] = False
    untouched = untouched.reshape(pages, page_size)
    np.testing.assert_array_equal(
        np.asarray(cache).transpose(0, 3, 1, 2)[untouched],
        prior.transpose(0, 3, 1, 2)[untouched],
    )


@pytest.mark.parametrize("page_size", [128, 256])
def test_write_records_coalesced_runs(page_size):
    """Empty, skewed, multi-run, and multi-batch contiguous writes preserve untouched bytes."""
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 writes require TPU")
    rng = np.random.default_rng(43 + page_size)
    pages, head_dim = 6, 128
    slots = pages * page_size
    prior = rng.integers(
        0, 256, cache_shape(pages, page_size, head_dim), dtype=np.uint8
    )
    prior_jax = jnp.asarray(prior)
    write_jit = jax.jit(write_index_keys)
    empty = write_jit(
        prior_jax, jnp.empty((0,), jnp.int32), jnp.empty((0, head_dim), jnp.bfloat16)
    )
    np.testing.assert_array_equal(np.asarray(empty), prior)

    records = np.concatenate(
        [
            np.arange(0, page_size),
            page_size + np.arange(5, page_size - 7),
            2 * page_size + np.r_[0:3, 17, 120:page_size],
            3 * page_size + np.arange(200),
            np.array([-1, slots, -1]),
        ]
    ).astype(np.int32)
    records = records[rng.permutation(records.size)]
    keys = jnp.asarray(rng.normal(size=(records.size, head_dim)), jnp.bfloat16)
    cache = write_jit(prior_jax, jnp.asarray(records), keys)
    live = (records >= 0) & (records < slots)
    values, scales, _ = quantize_index_rows(keys)
    expected = (values.astype(jnp.float32) * scales[:, None]).astype(jnp.bfloat16)
    decoded = _decode_keys(cache, jnp.asarray(records[live]))
    np.testing.assert_array_equal(np.asarray(decoded), np.asarray(expected)[live])
    untouched = np.ones(slots, bool)
    untouched[records[live]] = False
    untouched = untouched.reshape(pages, page_size)
    np.testing.assert_array_equal(
        np.asarray(cache).transpose(0, 3, 1, 2)[untouched],
        prior.transpose(0, 3, 1, 2)[untouched],
    )


@pytest.mark.parametrize("page_size", [128, 256])
@pytest.mark.parametrize("fragments", [16, 2048, 131072])
def test_candidate_gather(page_size, fragments):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore execution requires TPU")
    # Random bytes expose any byte- or word-order slip in the int32 cache view.
    pages, per_page = 8, page_size // 8
    raw = np.random.default_rng(23).integers(
        0, 256, cache_shape(pages, page_size, 128), dtype=np.uint8
    )
    # Word [p, f, t] is bytes [p, f, :, t], little-endian.
    words = np.ascontiguousarray(raw.transpose(0, 1, 3, 2)).view(np.int32)[..., 0]
    ids = np.random.default_rng(19).integers(
        -1, pages * per_page, (3, fragments), dtype=np.int32
    )
    ids[:, ::7] = -1
    offsets = jnp.array([0, 3, 3, 3], jnp.int32)  # Two trailing empty groups.
    out = jax.jit(lambda b, p: gather_candidate_keys(b, p, offsets, block=8))(
        jnp.asarray(raw), jnp.asarray(ids)
    )
    assert out.shape == (3 * fragments // 16 * raw.shape[1], 128)
    out = np.asarray(out).reshape(3, fragments // 16, raw.shape[1], 128)
    # Only valid fragments of live groups are defined; skipped tiles and
    # ignored fragments are left uninitialized by the gather.
    valid = ids[0] >= 0
    got = (
        out[0]
        .reshape(fragments // 16, raw.shape[1], 16, 8)
        .transpose(0, 2, 1, 3)
        .reshape(fragments, raw.shape[1], 8)[valid]
    )
    expected = (
        words.reshape(pages, raw.shape[1], per_page, 8)
        .transpose(0, 2, 1, 3)
        .reshape(pages * per_page, raw.shape[1], 8)[ids[0, valid]]
    )
    np.testing.assert_array_equal(got, expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
