# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-maximum top-k: ties, masked keys, short rows, forced and published blocks."""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=30,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

os.environ.setdefault("JAX_PLATFORMS", "tpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang_tpu.kernels.index_selection.block_topk import (
    block_topk,
    is_supported,
)

K, BLOCK, PUBLISH = 512, 8, 2048
# Empty, at most k, fewer than the scanned blocks' keys (4224), and full rows.
LENGTHS = [0, 1, 7, 511, 512, 513, 4223, 4224, 4225, 5001, 8191, 20000, 49407, 49408]
CASES = [(32, 49408, d) for d in ("random", "relu", "signed_zero", "masked")]
# 1M-token contexts (ratio 2 and 1): rows stream from HBM; the widest is
# unsupported and must fall back.
CASES += [(32, 524288, "random"), (32, 1048576, "masked")]


def _scores(distribution, rows, width, rng):
    scores = rng.normal(size=(rows, width)).astype(np.float32)
    if distribution == "relu":
        scores = np.maximum(scores - 1, 0)  # Most keys tie at zero.
    elif distribution == "signed_zero":
        scores[:] = 0
        scores[:, ::3] = np.float32(-0.0)
    elif distribution == "masked":
        scores[:, (np.arange(width) // 256) % 3 == 1] = -np.inf
    return scores


@pytest.mark.parametrize("publish", [0, PUBLISH])
@pytest.mark.parametrize("rows,width,distribution", [*CASES, (2048, 8192, "random")])
def test_block_topk(rows, width, distribution, publish):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    if publish and width // BLOCK < publish:
        pytest.skip("Publication needs more blocks than it publishes")
    if not is_supported(rows, width, K, BLOCK, top_blocks=publish):
        pytest.skip("Block maxima of this width do not fit SparseCore VMEM")
    rng = np.random.default_rng(23)
    scores = _scores(distribution, rows, width, rng)
    fixed = rows == 32 and width == LENGTHS[-1]
    lengths = np.resize(LENGTHS, rows) if fixed else rng.integers(0, width + 1, rows)
    lengths = lengths.astype(np.int32)
    scores[np.arange(width)[None, :] >= lengths[:, None]] = -np.inf
    result = block_topk(
        jnp.asarray(scores),
        jnp.asarray(lengths),
        k=K,
        block_size=BLOCK,
        top_blocks=publish,
        force_last_block=bool(publish),
    )
    selected = np.asarray(result[0] if publish else result)
    for row, length in enumerate(lengths):
        ids, visible = selected[row][selected[row] >= 0], scores[row, :length]
        rest = visible > -np.inf
        assert np.unique(ids).size == ids.size == min(K, rest.sum())
        assert (visible[ids] > -np.inf).all()
        rest[ids] = False
        if ids.size and rest.any():
            assert visible[ids].min() >= visible[rest].max()
        if publish:
            # The highest block maxima in radix order (+0 above -0), the newest
            # visible block forced first, lowest IDs on ties, ascending.
            blocks = scores[row].reshape(-1, BLOCK)
            maxima = blocks.max(-1)
            positive_zero = ((blocks == 0) & ~np.signbit(blocks)).any(-1)
            maxima[(maxima == 0) & positive_zero] = np.float32(0.0)
            maxima[(length - 1) // BLOCK] = np.inf
            blocks = np.flatnonzero(maxima[: -(-length // BLOCK)] > -np.inf)
            values = maxima[blocks]
            order = np.lexsort((blocks, np.signbit(values), -values))[:publish]
            expected = np.full(publish, -1, np.int32)
            expected[: order.size] = np.sort(blocks[order])
            np.testing.assert_array_equal(np.asarray(result[1])[row], expected)


@pytest.mark.parametrize(
    "rows,width,distribution",
    [
        (32, 49408, "random"),
        (32, 49408, "relu"),
        (32, 49408, "signed_zero"),
        (32, 49408, "masked"),
        (32, 49408, "unmasked_tail"),
        (32, 524288, "random"),
    ],
)
def test_block_topk_unpublished_matches_exact_top_k(rows, width, distribution):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    if not is_supported(rows, width, K, BLOCK):
        pytest.skip("Block maxima of this width do not fit SparseCore VMEM")
    rng = np.random.default_rng(37)
    base_dist = "random" if distribution == "unmasked_tail" else distribution
    scores = _scores(base_dist, rows, width, rng)
    lengths = (
        np.resize(LENGTHS, rows)
        if width == LENGTHS[-1]
        else rng.integers(0, width + 1, rows)
    ).astype(np.int32)
    tail_fill = np.float32(1e6) if distribution == "unmasked_tail" else -np.inf
    scores[np.arange(width)[None, :] >= lengths[:, None]] = tail_fill
    selected = np.asarray(
        block_topk(
            jnp.asarray(scores),
            jnp.asarray(lengths),
            k=K,
            block_size=BLOCK,
            top_blocks=0,
            force_last_block=False,
        )
    )
    for row, length in enumerate(lengths):
        positions = np.flatnonzero(scores[row, :length] > -np.inf)
        values = scores[row, positions]
        order = np.lexsort((positions, np.signbit(values), -values))[:K]
        expected = np.full(K, -1, np.int32)
        expected[: order.size] = np.sort(positions[order])
        np.testing.assert_array_equal(selected[row], expected)


def _radix_block_max(scores, block_size):
    """Per-block maximum in radix order (+0.0 strictly above -0.0)."""
    blocks = scores.reshape(*scores.shape[:-1], -1, block_size)
    maxima = blocks.max(-1)
    positive_zero = ((blocks == 0) & ~np.signbit(blocks)).any(-1)
    maxima[(maxima == 0) & positive_zero] = np.float32(0.0)
    return maxima


@pytest.mark.parametrize("publish", [0, PUBLISH])
@pytest.mark.parametrize(
    "rows,width,block_size,maxima_block,distribution",
    [
        (32, 524288, 8, 8, "random"),
        (32, 524288, 16, 8, "random"),
        (32, 524288, 16, 8, "relu"),
        (32, 524288, 16, 8, "signed_zero"),
        (32, 524288, 16, 8, "masked"),
        (24, 1048576, 16, 8, "masked"),
    ],
)
def test_block_topk_given_maxima(
    rows, width, block_size, maxima_block, distribution, publish
):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    publish_maxima = bool(publish) and block_size != maxima_block
    if not is_supported(
        rows,
        width,
        K,
        block_size,
        given_maxima=True,
        maxima_block=maxima_block,
        publish_maxima=publish if publish_maxima else 0,
        top_blocks=publish,
    ):
        pytest.skip("Given block maxima do not fit SparseCore VMEM")
    rng = np.random.default_rng(53)
    scores = _scores(distribution, rows, width, rng)
    # Include 17 (trailing -1 parents in select_and_publish_fine) and 273 (all -inf
    # tail block under "masked" distribution with force_last_block=True).
    lengths = np.resize(
        [0, 1, 17, 273, K - 1, K, K + 1, 8193, width // 2, width], rows
    ).astype(np.int32)
    scores[np.arange(width)[None, :] >= lengths[:, None]] = -np.inf
    maxima = _radix_block_max(scores, maxima_block)
    result = block_topk(
        jnp.asarray(scores),
        jnp.asarray(lengths),
        k=K,
        block_size=block_size,
        top_blocks=publish,
        force_last_block=bool(publish),
        maxima=jnp.asarray(maxima),
        maxima_block=maxima_block,
        publish_maxima=publish_maxima,
    )
    selected = np.asarray(result[0] if publish else result)
    pub_block = maxima_block if (publish and publish_maxima) else block_size
    for row, length in enumerate(lengths):
        ids, visible = selected[row][selected[row] >= 0], scores[row, :length]
        rest = visible > -np.inf
        assert np.unique(ids).size == ids.size == min(K, rest.sum())
        rest[ids] = False
        if ids.size and rest.any():
            assert visible[ids].min() >= visible[rest].max()
        if publish:
            bmax = _radix_block_max(scores[row], pub_block)
            bmax[(length - 1) // pub_block] = np.inf
            live = np.flatnonzero(bmax[: -(-length // pub_block)] > -np.inf)
            values = bmax[live]
            order = np.lexsort((live, np.signbit(values), -values))[:publish]
            expected = np.full(publish, -1, np.int32)
            expected[: order.size] = np.sort(live[order])
            np.testing.assert_array_equal(np.asarray(result[1])[row], expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
