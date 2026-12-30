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

from sglang_tpu.kernels.index_selection.fp8.cache import quantize_index_rows
from sglang_tpu.kernels.index_selection.fp8.mqa_logits.dense import (
    fp8_paged_mqa_logits,
)
from sglang_tpu.kernels.index_selection.fp8.pages import cache_shape


def _pack(keys, pages, page_size):
    """Byte b of field f of record r at [r // page_size, f, b, r % page_size]."""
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
    pool = fields.reshape(pages, page_size, -1, 4).transpose(0, 2, 3, 1)
    assert pool.shape == cache_shape(pages, page_size, keys.shape[-1])
    dequantized = values.astype(jnp.float32) * scales[:, None]
    return np.ascontiguousarray(pool), dequantized


def _poison_unused_tail_slots(pool, table, lengths, owners, page_size):
    """Fill unused tail slots of partial last pages and trailing pages with FP8/FP32 NaN."""
    neg_nan_bytes = np.array([0x00, 0x00, 0xC0, 0xFF], dtype=np.uint8)[:, None]
    for request in range(table.shape[0]):
        req_max = int(lengths[owners == request].max())
        last_page, tail = divmod(req_max, page_size)
        if tail and last_page < table.shape[1]:
            phys = int(table[request, last_page])
            if phys >= 0:
                pool[phys, :-1, :, tail:] = np.uint8(0x7F)
                pool[phys, -1, :, tail:] = neg_nan_bytes
        first_unused = last_page + (1 if tail else 0)
        for p in range(first_unused, table.shape[1]):
            phys = int(table[request, p])
            if phys >= 0:
                pool[phys, :-1, :, :] = np.uint8(0xFF)
                pool[phys, -1, :, :] = neg_nan_bytes


def _pack_int32_padded(pool, page_stride, rows_per_full=None):
    """Pack uint8 [pages, fields, 4, 128] into a TPU-contiguous padded int32 cache.

    Returns flat ``[pages * page_stride, 128]`` when ``rows_per_full is None``,
    or 3D ``[full_pages, rows_per_full, 128]`` when full pages group multiple
    subpages to align dim 1 to TPU ``(8, 128)`` HBM tiles (e.g. ``72`` for
    ``page_stride=36``, ``40`` for ``page_stride=40``).
    """
    pages, fields, _, page_size = pool.shape
    assert page_size == 128
    live_words = (
        np.ascontiguousarray(pool.transpose(0, 1, 3, 2))
        .view(np.int32)
        .reshape(pages, fields, page_size)
    )
    if rows_per_full is None:
        total_pages = pages
    else:
        assert rows_per_full % page_stride == 0
        subpages_per_full = rows_per_full // page_stride
        total_pages = -(-pages // subpages_per_full) * subpages_per_full
    padded = np.full(
        (total_pages, page_stride, page_size), np.int32(0x7FC00000), dtype=np.int32
    )
    padded[:pages, :fields, :] = live_words
    if rows_per_full is None:
        return padded.reshape(total_pages * page_stride, page_size)
    return padded.reshape(total_pages // subpages_per_full, rows_per_full, page_size)


def _run_and_verify(
    *,
    page_size,
    max_model_len,
    query_size=6,
    reuse_keys=False,
    block_maxima=0,
    page_stride=None,
    rows_per_full=None,
    seed=7,
):
    rng = np.random.default_rng(seed)
    counts = np.array([max(query_size, 6), 5, max(query_size, 6)])
    # Near-full, empty-to-short, and mid-width histories; one invalid page.
    bases = np.array([max_model_len - (counts[0] - 1), 0, max_model_len // 2 - 3])
    lengths = np.concatenate([b + np.arange(c) for b, c in zip(bases, counts)])
    owners = np.repeat(np.arange(len(counts)), counts)
    per_request = -(-max_model_len // page_size)
    pages = len(counts) * per_request
    table = rng.permutation(pages).reshape(len(counts), per_request)
    table[2, 1] = -1
    keys = jnp.asarray(rng.normal(size=(pages * page_size, 128)), jnp.bfloat16)
    pool, dequantized = _pack(keys, pages, page_size)
    _poison_unused_tail_slots(pool, table, lengths, owners, page_size)
    cache_arr = (
        _pack_int32_padded(pool, page_stride, rows_per_full=rows_per_full)
        if page_stride is not None
        else pool
    )
    tokens = len(lengths)
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)

    qsl = jnp.asarray(np.concatenate(([0], np.cumsum(counts))), jnp.int32)
    result = fp8_paged_mqa_logits(
        q,
        jnp.asarray(cache_arr),
        weights,
        jnp.asarray(lengths, jnp.int32),
        jnp.asarray(table, jnp.int32),
        query_start_loc=qsl,
        max_model_len=max_model_len,
        q_scale=jnp.ones_like(weights),
        query_size=query_size,
        reuse_keys=reuse_keys,
        block_maxima=block_maxima,
        page_stride=page_stride,
    )
    if block_maxima:
        scores, maxima = np.asarray(result[0]), np.asarray(result[1])
    else:
        scores, maxima = np.asarray(result), None

    position = np.arange(max_model_len)
    for request in range(len(counts)):
        rows = owners == request
        pages_req = table[request][position // page_size]
        logical = dequantized[
            np.maximum(pages_req, 0) * page_size + position % page_size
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
        in_len = position[None] < lengths[rows][:, None]
        valid_page = (pages_req >= 0)[None]
        visible = in_len & valid_page
        actual = scores[rows]
        np.testing.assert_array_equal(actual[in_len & ~valid_page], -np.inf)
        np.testing.assert_allclose(
            actual[visible], expected[visible], rtol=2e-2, atol=2e-2 * expected.max()
        )
        if maxima is not None:
            req_max = maxima[rows]
            for local_r, row_len in enumerate(lengths[rows]):
                live_blocks = -(-int(row_len) // block_maxima)
                if live_blocks == 0:
                    continue
                row_exp = np.where(visible[local_r], expected[local_r], -np.inf)
                pad = (-max_model_len) % block_maxima
                if pad:
                    row_exp = np.pad(row_exp, (0, pad), constant_values=-np.inf)
                exp_blocks = row_exp.reshape(-1, block_maxima).max(-1)[:live_blocks]
                act_blocks = req_max[local_r, :live_blocks]
                fin = np.isfinite(exp_blocks)
                np.testing.assert_array_equal(np.isneginf(act_blocks), ~fin)
                if fin.any():
                    np.testing.assert_allclose(
                        act_blocks[fin],
                        exp_blocks[fin],
                        rtol=2e-2,
                        atol=2e-2 * exp_blocks[fin].max(),
                    )


@pytest.mark.parametrize("mode", ["default", "block_maxima", "reuse_keys"])
@pytest.mark.parametrize(
    "page_size,max_model_len",
    [(128, 8192), (128, 50000), (128, 98816), (256, 8192), (256, 98816)],
)
def test_paged_mqa_logits_matches_reference(page_size, max_model_len, mode):
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 scoring requires TPU")
    _run_and_verify(
        page_size=page_size,
        max_model_len=max_model_len,
        reuse_keys=mode == "reuse_keys",
        block_maxima=8 if mode == "block_maxima" else 0,
    )


@pytest.mark.parametrize("block_maxima", [0, 8])
@pytest.mark.parametrize(
    "page_stride,rows_per_full",
    [(36, None), (36, 72), (40, None), (40, 40)],
)
def test_paged_mqa_logits_padded_int32_page_stride(
    page_stride, rows_per_full, block_maxima
):
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 scoring requires TPU")
    _run_and_verify(
        page_size=128,
        max_model_len=50000,
        block_maxima=block_maxima,
        page_stride=page_stride,
        rows_per_full=rows_per_full,
        seed=17,
    )


def test_paged_mqa_logits_rejects_unaligned_3d_int32_page_stride():
    q = jnp.zeros((2, 32, 128), jnp.float8_e4m3fn)
    kv_cache = jnp.zeros((4, 36, 128), jnp.int32)
    weights = jnp.ones((2, 32), jnp.float32)
    lengths = jnp.array([128, 128], jnp.int32)
    table = jnp.array([[0, 1]], jnp.int32)
    qsl = jnp.array([0, 2], jnp.int32)
    with pytest.raises(ValueError, match="multiple of 8"):
        fp8_paged_mqa_logits(
            q,
            kv_cache,
            weights,
            lengths,
            table,
            query_start_loc=qsl,
            max_model_len=256,
            q_scale=jnp.ones_like(weights),
            query_size=2,
            page_stride=36,
        )


@pytest.mark.parametrize(
    "query_size,reuse_keys,block_maxima",
    [(6, True, 8), (2, False, 8), (4, False, 0), (8, False, 8)],
)
def test_paged_mqa_logits_reuse_keys_and_query_sizes(
    query_size, reuse_keys, block_maxima
):
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 scoring requires TPU")
    _run_and_verify(
        page_size=128,
        max_model_len=50000,
        query_size=query_size,
        reuse_keys=reuse_keys,
        block_maxima=block_maxima,
        seed=29,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
