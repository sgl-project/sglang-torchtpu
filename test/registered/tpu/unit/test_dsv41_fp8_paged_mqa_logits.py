# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged FP8 MQA logits across page sizes, padded widths and ragged lengths."""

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

from sglang_tpu.kernels.index_selection import block_topk, streaming_topk
from sglang_tpu.kernels.index_selection.fp8.cache import quantize_index_rows
from sglang_tpu.kernels.index_selection.fp8.mqa_logits.dense import (
    fp8_paged_mqa_logits,
)
from sglang_tpu.kernels.index_selection.fp8.pages import (
    TOKENS_PER_ROW,
    cache_shape,
    key_fields,
)
from sglang_tpu.kernels.index_selection.fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    paged_mqa_key_tile,
)
from sglang_tpu.kernels.index_selection.selection import _topk_from_scores
from sglang_tpu.models.deepseek_v41.kernels.index_candidates.publication import (
    publish_candidate_blocks,
)


def _pack(keys, pages, page_size, page_stride=None):
    """Pack keys as tight uint8 [pages, 33, 4, page_size] or padded int32."""
    values, scales, _ = quantize_index_rows(keys)
    fields = np.concatenate(
        (
            np.asarray(jax.lax.bitcast_convert_type(values, jnp.uint8)).reshape(
                -1, keys.shape[-1] // 4, 4
            ),
            np.asarray(scales).view(np.uint8).reshape(-1, 1, 4),
        ),
        axis=1,
    )
    dequantized = values.astype(jnp.float32) * scales[:, None]
    if page_stride is None:
        pool = fields.reshape(pages, page_size, -1, 4).transpose(0, 2, 3, 1)
        assert pool.shape == cache_shape(pages, page_size, keys.shape[-1])
        return np.ascontiguousarray(pool), dequantized
    words = np.ascontiguousarray(fields).view(np.int32).reshape(-1, key_fields(128))
    records = np.arange(len(keys))
    words_at = (records // page_size * page_stride * TOKENS_PER_ROW)[:, None] + (
        np.arange(key_fields(128))[None, :] * page_size + (records % page_size)[:, None]
    )
    flat = np.zeros(pages * page_stride * TOKENS_PER_ROW, np.int32)
    flat[words_at] = words
    return flat.reshape(-1, TOKENS_PER_ROW), dequantized


@pytest.mark.parametrize(
    "page_size,max_model_len,page_stride",
    [
        (128, 8192, None),
        (128, 50000, None),
        (128, 98816, None),
        (256, 8192, None),
        (256, 98816, None),
        (128, 8192, 36),
        (128, 8192, 40),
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
    pages = len(counts) * per_request
    table = rng.permutation(pages).reshape(len(counts), per_request)
    table[2, 1] = -1
    keys = jnp.asarray(rng.normal(size=(pages * page_size, 128)), jnp.bfloat16)
    pool, dequantized = _pack(keys, pages, page_size, page_stride=page_stride)
    tokens = len(lengths)
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)

    result = fp8_paged_mqa_logits(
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
        page_stride=page_stride,
    )
    scores = np.asarray(result)

    position = np.arange(max_model_len)
    for request in range(len(counts)):
        rows = owners == request
        req_pages = table[request][position // page_size]
        logical = dequantized[
            np.maximum(req_pages, 0) * page_size + position % page_size
        ]
        logits = jnp.einsum(
            "qhd,kd->qhk",
            q[rows].astype(jnp.float32),
            logical,
            precision=jax.lax.Precision.HIGHEST,
        )
        expected = np.asarray(
            (jnp.maximum(logits, 0) * weights[rows][..., None]).sum(1)
        )
        visible = (position[None] < lengths[rows][:, None]) & (req_pages >= 0)[None]
        actual = scores[rows]
        np.testing.assert_array_equal(np.isneginf(actual), ~visible)
        np.testing.assert_allclose(
            actual[visible], expected[visible], rtol=2e-2, atol=2e-2 * expected.max()
        )


# The dense kernel with skip_tail_padding=True leaves key tiles past a query
# tile's longest row unwritten (stale HBM, possibly NaN). Every reader of its
# scores must bound its reads by the row lengths: poisoned positions past each
# length must not change a result.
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
            reconstruct_threshold=streaming_topk.topk_reconstruction_threshold(topk),
        )
    )
    same_sets(stream(clean, n), stream(poisoned, n))
    publish = jax.jit(lambda s, n: publish_candidate_blocks(s, n, count, block, True))
    same_sets(publish(clean, n), publish(poisoned, n))
    if block_topk.is_supported(rows, width, topk, block):
        ranked = jax.jit(
            lambda s, n: block_topk.block_topk(
                s, n, k=topk, block_size=block, top_blocks=count, force_last_block=True
            )
        )
        for a, b in zip(ranked(clean, n), ranked(poisoned, n)):
            same_sets(a, b)
    fallback = jax.jit(lambda s, n: _topk_from_scores(s, n, topk))
    same_sets(fallback(clean, n), fallback(poisoned, n))


# SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES: loading only the pages up to each query
# group's longest row writes the same scores bitwise across uint8 and aligned
# int32 caches; ragged groups, a partial query tile, multi-tile rows and an
# invalid page inside a live range.
@pytest.mark.parametrize("page_stride", [None, 36])
def test_skip_past_pages_is_bitwise(page_stride):
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 scoring requires TPU")
    rng = np.random.default_rng(11)
    page_size, max_model_len = 128, 196608
    counts = np.array([6, 6, 5, 6])
    ends = np.array([max_model_len - 3, 3000, 70000, 140000])
    lengths = np.concatenate([e - (c - 1) + np.arange(c) for e, c in zip(ends, counts)])
    per_request = -(-max_model_len // page_size)
    pages = len(counts) * per_request
    table = rng.permutation(pages).reshape(len(counts), per_request)
    table[2, 100] = -1
    keys = jnp.asarray(rng.normal(size=(pages * page_size, 128)), jnp.bfloat16)
    pool, _ = _pack(keys, pages, page_size, page_stride=page_stride)
    tokens = len(lengths)
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)

    def score(skip):
        return np.asarray(
            fp8_paged_mqa_logits(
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
                page_stride=page_stride,
                skip_past_pages=skip,
            )
        )

    key_tile = paged_mqa_key_tile(
        max_model_len, page_size, PACKED_FP8_MQA_CONFIG.key_tile
    )
    defined = np.arange(max_model_len)[None] < (
        -(-lengths[:, None] // key_tile) * key_tile
    )
    served, skipped = score(False), score(True)
    np.testing.assert_array_equal(
        served.view(np.uint32)[defined], skipped.view(np.uint32)[defined]
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
