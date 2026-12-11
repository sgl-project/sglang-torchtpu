# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: tests/kernels/deepseek_v41/test_fp8_paged_mqa_logits.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged FP8 MQA logits across page sizes, padded widths and ragged lengths.

The DSv4.1 runtime indexer is ``kernels.deepseek_v41.index_selection`` (int32
``PackedFP8Layout`` pages, including the pool's padded page strides 36 and 40).
``test_uint8_paged_mqa_logits_matches_reference`` keeps covering the shared
``kernels.index_selection`` uint8 kernel in isolation; nothing mixes the two.
"""

import os
import sys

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

from sglang_tpu.kernels.deepseek_v41.index_selection import block_topk, streaming_topk
from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PAGE_ROWS,
    PackedFP8Layout,
    quantize_index_rows,
)
from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.dense_logits import (
    fp8_paged_mqa_logits,
)
from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    paged_mqa_key_tile,
)
from sglang_tpu.kernels.deepseek_v41.index_selection.selection import (
    _publish_candidate_blocks,
    select_fp8_indexer_jax,
    select_indices_jax,
    topk_reconstruction_threshold,
)
from sglang_tpu.kernels.index_selection.fp8.cache import (
    quantize_index_rows as uint8_quantize_index_rows,
)
from sglang_tpu.kernels.index_selection.fp8.mqa_logits.dense import (
    fp8_paged_mqa_logits as uint8_fp8_paged_mqa_logits,
)
from sglang_tpu.kernels.index_selection.fp8.pages import cache_shape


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
    "page_size,max_model_len,page_stride",
    [
        (128, 8192, None),
        (128, 50000, None),
        (128, 98816, None),
        (256, 8192, None),
        (256, 98816, None),
        # The DSv4.1 pool pads index pages to 8-row tiles per full page
        # (memory_pool.index_page_stride): 36 rows for ratio 1, 40 for ratio 2.
        (128, 8192, 36),
        (128, 50000, 40),
    ],
)
def test_paged_mqa_logits_matches_reference(page_size, max_model_len, page_stride):
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 scoring requires TPU")
    rng = np.random.default_rng(7)
    counts = np.array([6, 5, 6])  # A ragged request leaves a partial query tile.
    # Near-full, empty-to-short, and mid-width histories; one invalid page.
    bases = np.array([max_model_len - 5, 0, max_model_len // 2 - 3])
    lengths = np.concatenate([b + np.arange(c) for b, c in zip(bases, counts)])
    owners = np.repeat(np.arange(len(counts)), counts)
    per_request = -(-max_model_len // page_size)
    layout = PackedFP8Layout(
        len(counts) * per_request, page_stride=page_stride, page_size=page_size
    )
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
    key_tile = paged_mqa_key_tile(
        max_model_len, page_size, PACKED_FP8_MQA_CONFIG.key_tile
    )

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
        # Whole key tiles past a query tile's longest row are not written; up
        # to the end of each row's own last key tile the output is defined.
        defined = position[None] < -(-lengths[rows][:, None] // key_tile) * key_tile
        np.testing.assert_array_equal(np.isneginf(actual)[defined], ~visible[defined])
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


# The dense kernel leaves key tiles past a query tile's longest row unwritten
# (stale HBM, possibly NaN). Every reader of its scores must bound its reads by
# the row lengths: poisoned positions past each length must not change a result.
@pytest.mark.parametrize("poison", [np.nan, 3.0e38])
def test_score_readers_ignore_positions_past_lengths(poison):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore readers require TPU")
    rows, width, topk, count, block = 48, 65536, 512, 2048, 8
    rng = np.random.default_rng(29)
    clean = rng.normal(size=(rows, width)).astype(np.float32)
    lengths = rng.integers(topk + 1, width + 1, rows).astype(np.int32)
    lengths[:4] = width
    past = np.arange(width)[None] >= lengths[:, None]
    clean[past] = -np.inf
    poisoned = np.where(past, np.float32(poison), clean)
    clean, poisoned = jnp.asarray(clean), jnp.asarray(poisoned)
    n = jnp.asarray(lengths)

    def same_sets(a, b):
        a, b = np.asarray(a), np.asarray(b)
        for row in range(rows):
            np.testing.assert_array_equal(
                np.sort(a[row][a[row] >= 0]), np.sort(b[row][b[row] >= 0]), str(row)
            )

    stream = jax.jit(
        lambda s, n: streaming_topk.streaming_topk(
            s,
            valid_lengths=n.reshape(-1, 1),
            k=topk,
            exclude_neg_inf=True,
            unordered=True,
            reconstruct_threshold=topk_reconstruction_threshold(topk),
        )
    )
    same_sets(stream(clean, n), stream(poisoned, n))
    publish = jax.jit(lambda s, n: _publish_candidate_blocks(s, n, count, block, True))
    same_sets(publish(clean, n), publish(poisoned, n))
    if block_topk.is_supported(rows, width, topk, block):
        ranked = jax.jit(
            lambda s, n: block_topk.block_topk(
                s, n, k=topk, block_size=block, publish=count
            )
        )
        for a, b in zip(ranked(clean, n), ranked(poisoned, n)):
            same_sets(a, b)
    fallback = jax.jit(
        lambda s, n: select_indices_jax(
            s, n, jnp.empty((rows, 0), jnp.int32), topk, block, False, False, True
        )[0]
    )
    same_sets(fallback(clean, n), fallback(poisoned, n))


def _pack_uint8(keys, pages, page_size):
    """Byte b of field f of record r at [r // page_size, f, b, r % page_size]."""
    values, scales, _ = uint8_quantize_index_rows(keys)
    fields = np.concatenate(
        (
            np.asarray(jax.lax.bitcast_convert_type(values, jnp.uint8)).reshape(
                -1, keys.shape[-1] // 4, 4
            ),
            np.asarray(scales).view(np.uint8).reshape(-1, 1, 4),
        ),
        axis=1,
    )
    pool = fields.reshape(pages, page_size, -1, 4).transpose(0, 2, 3, 1)
    assert pool.shape == cache_shape(pages, page_size, keys.shape[-1])
    dequantized = values.astype(jnp.float32) * scales[:, None]
    return np.ascontiguousarray(pool), dequantized


@pytest.mark.parametrize(
    "page_size,max_model_len",
    [(128, 8192), (128, 50000), (128, 98816), (256, 8192), (256, 98816)],
)
def test_uint8_paged_mqa_logits_matches_reference(page_size, max_model_len):
    """The shared uint8 [P, 33, 4, page] kernel (kernels.index_selection)."""
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 scoring requires TPU")
    rng = np.random.default_rng(7)
    counts = np.array([6, 5, 6])  # A ragged request leaves a partial query tile.
    # Near-full, empty-to-short, and mid-width histories; one invalid page.
    bases = np.array([max_model_len - 5, 0, max_model_len // 2 - 3])
    lengths = np.concatenate([b + np.arange(c) for b, c in zip(bases, counts)])
    owners = np.repeat(np.arange(len(counts)), counts)
    per_request = -(-max_model_len // page_size)
    pages = len(counts) * per_request
    table = rng.permutation(pages).reshape(len(counts), per_request)
    table[2, 1] = -1
    keys = jnp.asarray(rng.normal(size=(pages * page_size, 128)), jnp.bfloat16)
    pool, dequantized = _pack_uint8(keys, pages, page_size)
    tokens = len(lengths)
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)

    result = uint8_fp8_paged_mqa_logits(
        q,
        jnp.asarray(pool),
        weights,
        jnp.asarray(lengths, jnp.int32),
        jnp.asarray(table, jnp.int32),
        query_start_loc=jnp.asarray(
            np.concatenate(([0], np.cumsum(counts))), jnp.int32
        ),
        max_model_len=max_model_len,
        q_scale=jnp.ones_like(weights),
        query_size=6,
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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
