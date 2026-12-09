"""Scorer block maxima, cp5 block top-k over them and the folded 1M select.

SGLANG_TPU_DSV41_IDX_MAXIMA must select the same keys and publish the same
candidate blocks as the default path (sets; exact ties at +-0 may reorder).
"""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

# Nightly only: ~713 s in the single-chip phase, too slow for the 45-minute TPU
# PR gate (execution budget) on this branch.
register_tpu_ci(
    est_time=780,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

os.environ.setdefault("JAX_PLATFORMS", "tpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.kernels.index_selection import block_topk, block_topk_maxima
from sglang_tpu.kernels.index_selection.fp8.cache import (
    PAGE_ROWS,
    PackedFP8Layout,
    quantize_index_rows,
)
from sglang_tpu.kernels.index_selection.fp8.mqa_logits.dense import fp8_paged_mqa_logits
from sglang_tpu.kernels.index_selection.fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    paged_mqa_key_tile,
)
from sglang_tpu.models.deepseek_v41.kernels.index_candidates import publication
from sglang_tpu.models.deepseek_v41.kernels.index_candidates.selection import (
    select_fp8_indexer_jax,
)

K, BLOCK, PUBLISH, PAGE = 512, 8, 2048, 256


def _tpu():
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore / packed FP8 kernels require TPU")


def _pack(keys, layout):
    """Feature-major pages, as in test_dsv41_fp8_paged_mqa_logits."""
    values, scales, _ = quantize_index_rows(keys)
    bits = np.asarray(jax.lax.bitcast_convert_type(values, jnp.uint8))
    bits = bits.astype(np.uint32).reshape(-1, 32, 4)
    words = bits[..., 0] | bits[..., 1] << 8 | bits[..., 2] << 16 | bits[..., 3] << 24
    fields = np.concatenate(
        (words.view(np.int32), np.asarray(scales).view(np.int32)[:, None]), axis=1
    )
    size, records = layout.page_size, np.arange(len(keys))
    words_at = (records // size * layout.page_stride * 128)[:, None]
    words_at = (
        words_at + np.arange(PAGE_ROWS)[None, :] * size + (records % size)[:, None]
    )
    pool = np.zeros(layout.pages * layout.page_stride * 128, np.int32)
    pool[words_at] = fields
    return pool.reshape(-1, 128)


def _lengths(rows, width, rng):
    """Empty, short (<= k), mid and long rows, plus a full-width row."""
    picks = [0, 300, K + 1, 50_000, 150_000, width]
    lengths = np.resize(picks, rows)
    lengths = np.minimum(lengths, width)
    extra = rng.integers(1, width + 1, rows)
    lengths = np.where(np.arange(rows) < len(picks), lengths, extra)
    return lengths.astype(np.int32)


def _sets(a, b, what):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, what
    for row in range(a.shape[0]):
        np.testing.assert_array_equal(
            np.sort(a[row][a[row] >= 0]),
            np.sort(b[row][b[row] >= 0]),
            err_msg=f"{what} row {row}",
        )


def _synthetic(rows, width, rng, distribution="random"):
    scores = rng.normal(size=(rows, width)).astype(np.float32)
    if distribution == "relu":
        scores = np.maximum(scores - 1, 0)
    lengths = _lengths(rows, width, rng)
    past = np.arange(width)[None] >= lengths[:, None]
    # Within a row's last block the scorer writes -inf; past it, unwritten
    # tiles hold anything. Poison everything past the last block.
    last_block_end = -(-lengths // 16) * 16
    scores[np.arange(width)[None] >= last_block_end[:, None]] = np.nan
    scores[past & (np.arange(width)[None] < last_block_end[:, None])] = -np.inf
    return scores, lengths


def _block_maxima(scores, lengths, block):
    """What the scorer emits for each block of the visible prefix (rest: NaN)."""
    rows, width = scores.shape
    clean = np.where(np.arange(width)[None] < lengths[:, None], scores, -np.inf)
    maxima = clean.reshape(rows, -1, block).max(-1)
    live = -(-lengths // block)
    maxima[np.arange(maxima.shape[1])[None] >= live[:, None]] = np.nan
    return maxima.astype(np.float32)


@pytest.mark.parametrize("distribution", ["random", "relu"])
@pytest.mark.parametrize("publish", [0, PUBLISH])
@pytest.mark.parametrize("rows", [6, 16, 48])
def test_given_maxima_matches_block_topk_512k(rows, publish, distribution):
    _tpu()
    width = 524288
    if not block_topk_maxima.is_supported(rows, width, K, BLOCK, given_maxima=True):
        pytest.skip("Given maxima of this shape do not fit SparseCore VMEM")
    rng = np.random.default_rng(rows + publish)
    scores, lengths = _synthetic(rows, width, rng, distribution)
    maxima = _block_maxima(scores, lengths, BLOCK)
    s, n, m = (jnp.asarray(x) for x in (scores, lengths, maxima))
    new = block_topk_maxima.block_topk(
        s, n, k=K, block_size=BLOCK, publish=publish, maxima=m
    )
    new = new if publish else (new,)
    if block_topk.is_supported(rows, width, K, BLOCK):
        old = block_topk.block_topk(s, n, k=K, block_size=BLOCK, publish=publish)
        old = old if publish else (old,)
        for a, b, what in zip(new, old, ("selected", "published")):
            _sets(a, b, what)
    # Independently: the exact top-k multiset of each visible row.
    selected = np.asarray(new[0])
    for row, length in enumerate(lengths):
        visible = scores[row, :length]
        ids = selected[row][selected[row] >= 0]
        finite = np.isfinite(visible)
        assert np.unique(ids).size == ids.size == min(K, finite.sum()), row
        assert (ids < length).all(), row
        if ids.size:
            expected = np.sort(visible[finite])[::-1][: ids.size]
            np.testing.assert_array_equal(
                np.sort(visible[ids])[::-1], expected, err_msg=f"row {row}"
            )


@pytest.mark.parametrize("rows", [6, 16, 48])
def test_folded_maxima_1m_matches_exact_top_k(rows):
    _tpu()
    width = 1048576
    if not block_topk_maxima.is_supported(
        rows, width, K, 2 * BLOCK, given_maxima=True, maxima_block=BLOCK
    ):
        pytest.skip("Folded maxima of this shape do not fit SparseCore VMEM")
    rng = np.random.default_rng(100 + rows)
    scores, lengths = _synthetic(rows, width, rng)
    maxima = _block_maxima(scores, lengths, BLOCK)
    s, n, m = (jnp.asarray(x) for x in (scores, lengths, maxima))
    selected = np.asarray(
        block_topk_maxima.block_topk(
            s, n, k=K, block_size=2 * BLOCK, maxima=m, maxima_block=BLOCK
        )
    )
    for row, length in enumerate(lengths):
        visible = scores[row, :length]
        ids = selected[row][selected[row] >= 0]
        finite = np.isfinite(visible)
        assert np.unique(ids).size == ids.size == min(K, finite.sum()), row
        assert (ids < length).all(), row
        if ids.size:
            expected = np.sort(visible[finite])[::-1][: ids.size]
            np.testing.assert_array_equal(
                np.sort(visible[ids])[::-1], expected, err_msg=f"row {row}"
            )
    # Publication from the maxima equals the masked block-max publication.
    clean = np.where(np.arange(width)[None] < lengths[:, None], scores, -np.inf)
    expected = publication.candidate_block_scores(
        jnp.asarray(clean), n, block_size=BLOCK
    )
    got = publication.visible_block_scores(m, n, block_size=BLOCK)
    exp, got = np.asarray(expected), np.asarray(got)
    np.testing.assert_array_equal(exp, got)


def _indexer_inputs(tokens, width, rng, groups):
    layout = PackedFP8Layout(512, page_size=PAGE)
    keys = jnp.asarray(rng.normal(size=(layout.pages * PAGE, 128)), jnp.bfloat16)
    pool = jnp.asarray(_pack(keys, layout))
    table = rng.integers(0, layout.pages, (groups, width // PAGE)).astype(np.int32)
    requests = np.repeat(np.arange(groups), tokens // groups).astype(np.int32)
    # Long, mid, full, short (<= k), very long, tiny, ... contexts per request.
    picks = [150_000, 50_000, width, 600, 300_000, 6, 100_000, 12_000]
    base = np.minimum(np.resize(picks, groups), width)
    per = tokens // groups
    lengths = np.concatenate([b - per + 1 + np.arange(per) for b in base])
    lengths = np.clip(lengths, 0, width).astype(np.int32)
    if groups > 2:
        # A trailing padding request: no visible keys, request id -1.
        lengths[-per:] = 0
        requests[-per:] = -1
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, PAGE)
    return pool, table, requests, lengths, q, weights, layout_args


def _select(env, clamp, inputs, tokens, width, publish):
    pool, table, requests, lengths, q, weights, layout_args = inputs
    count = PUBLISH if publish else 0

    def run(q, w, n):
        return select_fp8_indexer_jax(
            q,
            (pool,),
            jnp.asarray(table),
            w,
            n,
            jnp.full((tokens, count), -1, jnp.int32),
            jnp.asarray(requests),
            n.max().reshape(1),
            layout_args,
            K,
            BLOCK,
            publish,
            False,
            True,
            width,
        )

    with (
        tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA.override(env),
        tpu_envs.SGLANG_TPU_DSV41_PUBLISH_CLAMP.override(clamp),
    ):
        # A fresh function per setting: the env is read at trace time.
        return jax.jit(lambda *a: run(*a))(q, weights, jnp.asarray(lengths))


@pytest.mark.parametrize(
    "tokens,groups,width,publish",
    [
        (6, 1, 524288, False),
        (16, 2, 524288, False),
        (48, 8, 524288, False),
        (6, 1, 1048576, True),
        (16, 2, 1048576, True),
        (48, 8, 1048576, True),
    ],
)
def test_indexer_env_matches_default(tokens, groups, width, publish):
    """End to end through the dense scorer: same keys, same published blocks,
    against both the plain and the publish-clamped default paths."""
    _tpu()
    rng = np.random.default_rng(tokens + width)
    inputs = _indexer_inputs(tokens, width, rng, groups)
    pool, table, requests, lengths, q, weights, layout_args = inputs
    # Reference scores: the scorer's quantized values tie often, and streaming
    # top-k (default 1M path) breaks ties at the k-th value without ID order,
    # so selections compare as score multisets, publications as block sets.
    per = tokens // groups
    scores = np.asarray(
        fp8_paged_mqa_logits(
            q,
            pool,
            weights,
            jnp.asarray(lengths),
            jnp.asarray(table),
            query_start_loc=jnp.asarray(np.arange(groups + 1) * per, jnp.int32),
            max_model_len=width,
            q_scale=jnp.ones_like(weights),
            query_size=6,
            cache_layout=PackedFP8Layout(*layout_args),
        )
    )

    def values(selected, what):
        selected = np.asarray(selected)
        out = []
        for row, length in enumerate(lengths):
            ids = selected[row][selected[row] >= 0]
            assert np.unique(ids).size == ids.size, f"{what} row {row}"
            assert (ids < max(length, 0)).all(), f"{what} row {row}"
            out.append(np.sort(scores[row, ids]))
        return out

    new_sel, new_pub = _select(True, False, inputs, tokens, width, publish)
    new_values = values(new_sel, "new")
    for clamp in (False, True):
        old_sel, old_pub = _select(False, clamp, inputs, tokens, width, publish)
        for row, (a, b) in enumerate(zip(new_values, values(old_sel, "old"))):
            np.testing.assert_array_equal(a, b, err_msg=f"clamp={clamp} row {row}")
        _sets(new_pub, old_pub, f"published clamp={clamp}")


@pytest.mark.parametrize("width", [65536, 524288])
def test_scorer_maxima_match_its_scores(width):
    """Within each row's visible blocks the maxima equal the scores' block max."""
    _tpu()
    rng = np.random.default_rng(width)
    tokens, groups = 12, 2
    pool, table, requests, lengths, q, weights, layout_args = _indexer_inputs(
        tokens, width, rng, groups
    )
    layout = PackedFP8Layout(*layout_args)
    offsets = np.searchsorted(requests, np.arange(groups + 1)).astype(np.int32)
    kwargs = dict(
        query_start_loc=jnp.asarray(offsets),
        max_model_len=width,
        q_scale=jnp.ones_like(weights),
        query_size=6,
        cache_layout=layout,
    )
    args = (q, pool, weights, jnp.asarray(lengths), jnp.asarray(table))
    plain = np.asarray(fp8_paged_mqa_logits(*args, **kwargs))
    scores, maxima = fp8_paged_mqa_logits(*args, **kwargs, block_maxima=BLOCK)
    scores, maxima = np.asarray(scores), np.asarray(maxima)
    key_tile = paged_mqa_key_tile(width, PAGE, PACKED_FP8_MQA_CONFIG.key_tile)
    for row, length in enumerate(lengths):
        defined = -(-int(length) // key_tile) * key_tile
        np.testing.assert_array_equal(scores[row, :defined], plain[row, :defined])
        live = -(-int(length) // BLOCK)
        expected = scores[row, : live * BLOCK].reshape(live, BLOCK).max(-1)
        np.testing.assert_array_equal(maxima[row, :live], expected, str(row))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
