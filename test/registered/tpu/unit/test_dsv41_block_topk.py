# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-maximum top-k: ties, masked keys, short rows, forced and published blocks."""

import os
import subprocess
import sys
from functools import partial
from unittest.mock import patch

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
    if not is_supported(rows, width, K, BLOCK):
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


@pytest.mark.parametrize("block", [8, 16])
@pytest.mark.parametrize("rows,width", [(256, 524288), (128, 262144)])
def test_block_topk_unpublished_wide_distinct_matches_exact_top_k(rows, width, block):
    """Without publication, every row's selection is the exact top-k multiset.

    Wide rows of distinct |N(0, 1)| scores with NaN tails verify scanning past k
    blocks never misses the k-th key.
    """
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    if not is_supported(rows, width, K, block):
        pytest.skip("Block maxima of this width do not fit SparseCore VMEM")
    rng = np.random.default_rng(rows + width + K)
    lengths = rng.integers(width // 2, width + 1, rows).astype(np.int32)
    scores = np.abs(rng.normal(size=(rows, width))).astype(np.float32)
    scores *= rng.uniform(0.5, 2.0, (rows, 1)).astype(np.float32)
    scores[np.arange(width)[None, :] >= lengths[:, None]] = np.nan
    selected = np.asarray(
        block_topk(jnp.asarray(scores), jnp.asarray(lengths), k=K, block_size=block)
    )
    for row, length in enumerate(lengths):
        visible = scores[row, :length]
        ids = selected[row][selected[row] >= 0]
        assert np.unique(ids).size == ids.size == K
        assert (ids < length).all()
        expected = np.sort(np.partition(visible, length - K)[length - K :])
        np.testing.assert_array_equal(
            np.sort(visible[ids]), expected, err_msg=f"row {row}"
        )


def _export_candidate_source():
    from jax import export

    from sglang_tpu.kernels.index_selection.fp8.pages import cache_shape
    from sglang_tpu.models.deepseek_v41.ops.indexer import _select
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    assert jax.default_backend() == "cpu"
    rows, pages = 6, 512
    shape = jax.ShapeDtypeStruct
    for page_stride, pool_spec in (
        (0, shape(cache_shape(pages, 128, 128), jnp.uint8)),
        (36, shape((pages * 36, 128), jnp.int32)),
    ):
        select = partial(
            _select,
            topk=K,
            block_size=BLOCK,
            publish=True,
            page_stride=page_stride,
        )
        with (
            patch(
                "sglang_tpu.pallas_export.get_pallas_tpu_device_kind",
                return_value="TPU7x",
            ),
            tpu_info_for_cpu_export(),
        ):
            ir = export.export(jax.jit(select), platforms=("tpu",))(
                shape((rows, 32, 128), jnp.bfloat16),
                shape((rows, 32), jnp.float32),
                pool_spec,
                shape((1, pages), jnp.int32),
                shape((rows,), jnp.int32),
                shape((rows,), jnp.int32),
                shape((rows, PUBLISH), jnp.int32),
            ).mlir_module()
        assert 'kernel_name = "block_topk"' in ir


def test_candidate_source_export():
    subprocess.run(
        [sys.executable, __file__, "--export-source"],
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
        check=True,
    )


if __name__ == "__main__":
    if "--export-source" in sys.argv:
        _export_candidate_source()
    else:
        sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
