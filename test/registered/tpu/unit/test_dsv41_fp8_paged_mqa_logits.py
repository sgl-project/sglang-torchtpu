# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: tests/kernels/deepseek_v41/test_fp8_paged_mqa_logits.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged FP8 MQA logits across page sizes, padded widths and ragged lengths."""

import os
import sys
from functools import partial
from unittest.mock import patch

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=300,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

os.environ.setdefault("JAX_PLATFORMS", "tpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PAGE_ROWS,
    PackedFP8Layout,
    quantize_index_rows,
)
from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.dense_logits import (
    fp8_paged_mqa_logits,
)
from sglang_tpu.kernels.deepseek_v41.index_selection.selection import (
    select_fp8_indexer_jax,
)


def _pack(keys, layout):
    """Feature-major pages: field f of record r at row-word f * page_size + r."""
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
    dequantized = values.astype(jnp.float32) * scales[:, None]
    return pool.reshape(-1, 128), dequantized


@pytest.mark.parametrize(
    "page_size,max_model_len",
    [(128, 8192), (128, 50000), (128, 98816), (256, 8192), (256, 98816)],
)
def test_paged_mqa_logits_matches_reference(page_size, max_model_len):
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 scoring requires TPU")
    rng = np.random.default_rng(7)
    counts = np.array([6, 5, 6])  # A ragged request leaves a partial query tile.
    # Near-full, empty-to-short, and mid-width histories; one invalid page.
    bases = np.array([max_model_len - 5, 0, max_model_len // 2 - 3])
    lengths = np.concatenate([b + np.arange(c) for b, c in zip(bases, counts)])
    owners = np.repeat(np.arange(len(counts)), counts)
    per_request = -(-max_model_len // page_size)
    layout = PackedFP8Layout(len(counts) * per_request, page_size=page_size)
    table = rng.permutation(layout.pages).reshape(len(counts), per_request)
    table[2, 1] = -1
    keys = jnp.asarray(rng.normal(size=(layout.pages * page_size, 128)), jnp.bfloat16)
    pool, dequantized = _pack(keys, layout)
    split = int(layout.pages * 0.6) * layout.page_stride
    tokens = len(lengths)
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)

    result = fp8_paged_mqa_logits(
        q,
        (jnp.asarray(pool[:split]), jnp.asarray(pool[split:])),
        weights,
        jnp.asarray(lengths, jnp.int32),
        jnp.asarray(table, jnp.int32),
        query_start_loc=jnp.asarray(
            np.concatenate(([0], np.cumsum(counts))), jnp.int32
        ),
        max_model_len=max_model_len,
        q_scale=jnp.ones_like(weights),
        query_size=6,
        cache_layout=layout,
    )
    scores = np.asarray(result)

    position = np.arange(max_model_len)
    for request in range(len(counts)):
        rows = owners == request
        pages = table[request][position // page_size]
        logical = dequantized[np.maximum(pages, 0) * page_size + position % page_size]
        logits = jnp.einsum(
            "qhd,kd->qhk",
            q[rows].astype(jnp.float32),
            logical,
            precision=jax.lax.Precision.HIGHEST,
        )
        expected = np.asarray(
            (jnp.maximum(logits, 0) * weights[rows][..., None]).sum(1)
        )
        visible = (position[None] < lengths[rows][:, None]) & (pages >= 0)[None]
        actual = scores[rows]
        np.testing.assert_array_equal(np.isneginf(actual), ~visible)
        np.testing.assert_allclose(
            actual[visible], expected[visible], rtol=2e-2, atol=2e-2 * expected.max()
        )


# Decode-sized batch whose request rows are interleaved and query_start_loc is
# omitted: selection must sort instead of scoring rows against a neighbor's pages.
def test_unsorted_requests_select_own_pages():
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 selection requires TPU")
    tokens, width, topk, page_size, groups = 288, 16384, 512, 256, 48
    rng = np.random.default_rng(13)
    requests = rng.permutation(np.repeat(np.arange(groups), tokens // groups))
    lengths = rng.integers(topk + 1, width + 1, tokens).astype(np.int32)
    layout = PackedFP8Layout(512, page_size=page_size)
    keys = jnp.asarray(rng.normal(size=(layout.pages * page_size, 128)), jnp.bfloat16)
    pool, _ = _pack(keys, layout)
    pool = jnp.asarray(pool)
    table = rng.integers(0, layout.pages, (groups, width // page_size)).astype(np.int32)
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, page_size)
    selected = np.asarray(
        jax.jit(
            lambda q, w, n: select_fp8_indexer_jax(
                q,
                (pool,),
                jnp.asarray(table),
                w,
                n,
                jnp.empty((tokens, 0), jnp.int32),
                jnp.asarray(requests, jnp.int32),
                n.max().reshape(1),
                layout_args,
                topk,
                8,
                False,
                False,
                True,
                width,
            )[0]
        )(q, weights, jnp.asarray(lengths))
    )
    # Reference scores of each row against its own request, scored in sorted order.
    order = np.argsort(requests, kind="stable")
    offsets = np.searchsorted(requests[order], np.arange(groups + 1))
    sorted_scores = np.asarray(
        fp8_paged_mqa_logits(
            q[order],
            pool,
            weights[order],
            jnp.asarray(lengths[order]),
            jnp.asarray(table),
            query_start_loc=jnp.asarray(offsets, jnp.int32),
            max_model_len=width,
            q_scale=jnp.ones_like(weights),
            query_size=6,
            cache_layout=layout,
        )
    )
    scores = np.empty_like(sorted_scores)
    scores[order] = sorted_scores
    for row in range(tokens):
        visible = scores[row, : lengths[row]]
        ids = selected[row][selected[row] >= 0]
        assert np.unique(ids).size == ids.size == topk, row
        assert (ids < lengths[row]).all(), row
        kth = np.sort(visible)[-topk]
        tolerance = 2e-2 * np.abs(visible).max()
        assert visible[ids].min() >= kth - tolerance, row


@pytest.mark.parametrize(
    "rows,width,publish",
    [
        (1024, 1 << 20, True),
        (24, 1 << 20, True),
        (288, 1 << 20, True),
        (288, 1 << 19, False),
    ],
)
def test_agentx_wide_indexer(rows, width, publish):
    """The model op handles extend and verify, including ragged and invalid rows."""
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 selection requires TPU")
    from sglang_tpu.models.deepseek_v41.ops.indexer import _select

    page, k, block, count = 128, 512, 8, 2048
    layout = PackedFP8Layout(1, page_size=page)
    pool, _ = _pack(jnp.ones((page, 128), jnp.bfloat16), layout)
    # Use the same keys on every page so every visible score ties. Publication
    # must select the first blocks and force the newest (possibly partial) block.
    owners = np.zeros(rows, np.int32) if rows == 1024 else np.arange(rows) // 6
    owners[-1] = -1
    lengths = np.resize([0, 1, 511, 512, 41984, 240001], rows).astype(np.int32)
    lengths[-2] = width - 1
    args = (
        jnp.ones((rows, 32, 128), jnp.bfloat16),
        jnp.ones((rows, 32), jnp.float32),
        jnp.asarray(pool),
        jnp.zeros((int(owners.max()) + 1, width // page), jnp.int32),
        jnp.asarray(owners, jnp.int32),
        jnp.asarray(lengths),
        jnp.full((rows, count), -1, jnp.int32),
    )
    select = jax.jit(
        partial(
            _select,
            pages=1,
            page_stride=layout.page_stride,
            page_offset=0,
            page_size=page,
            topk=k,
            block_size=block,
            publish=publish,
            consume=False,
        )
    )
    if rows == 1024:
        # The eight runtime tiles share one host trace per kernel body.
        from sglang_tpu.kernels.deepseek_v41.index_selection import selection

        scorer = selection.score_visible_tiles
        selector = selection.block_topk
        with (
            patch.object(scorer, "__wrapped__", wraps=scorer.__wrapped__) as score,
            patch.object(selector, "block_topk", wraps=selector.block_topk) as topk,
        ):
            lowered = select.lower(*args)
        assert score.call_count == topk.call_count == 1
    else:
        lowered = select.lower(*args)
    ir = lowered.as_text()
    assert 'kernel_name = "fp8_paged_mqa_logits_dense_v2"' in ir
    assert 'kernel_name = "block_topk"' in ir
    selected, published = map(np.asarray, lowered.compile()(*args))
    for owner, length, ids, candidates in zip(owners, lengths, selected, published):
        visible = int(length) if owner >= 0 else 0
        valid = ids[ids >= 0]
        assert len(valid) == len(np.unique(valid)) == min(k, visible)
        assert (valid < visible).all()
        blocks = -(-visible // block) if publish else 0
        expected = np.arange(min(count, blocks))
        if blocks > count:
            expected[-1] = blocks - 1
        np.testing.assert_array_equal(candidates[: len(expected)], expected)
        assert (candidates[len(expected) :] == -1).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
