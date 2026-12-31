# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DeepSeek-V4.1 indexer page-table masking."""

import importlib.util
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from sglang.test.ci.ci_register import register_cpu_ci, register_tpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
register_tpu_ci(
    est_time=30,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

_HAS_JAX = importlib.util.find_spec("jax") is not None
pytestmark = pytest.mark.skipif(not _HAS_JAX, reason="requires JAX")

if _HAS_JAX:
    import jax.numpy as jnp

    from sglang_tpu.kernels.index_selection import block_topk, selection
    from sglang_tpu.models.deepseek_v41.ops import indexer


def test_mask_pages_past_rows_invalidates_trailing_and_idle_columns():
    index_pages = jnp.array(
        [
            [6, 7, 10, 11, 0, 1, 0, 1],
            [4, 5, 0, 1, 0, 1, 0, 1],
            [0, 1, 0, 1, 0, 1, 0, 1],
        ],
        dtype=jnp.int32,
    )
    requests = jnp.array([0, 0, 1, -1], dtype=jnp.int32)
    # Row 0 max visible length = 300 -> ceil(300/128) = 3 pages (cols 0..2 kept)
    # Row 1 max visible length = 128 -> ceil(128/128) = 1 page  (col 0 kept)
    # Row 2 has no live queries -> all -1
    lengths = jnp.array([250, 300, 128, 999], dtype=jnp.int32)
    masked = np.asarray(
        indexer._mask_pages_past_rows(index_pages, requests, lengths, 128)
    )
    np.testing.assert_array_equal(
        masked,
        np.array(
            [
                [6, 7, 10, -1, -1, -1, -1, -1],
                [4, -1, -1, -1, -1, -1, -1, -1],
                [-1, -1, -1, -1, -1, -1, -1, -1],
            ],
            dtype=np.int32,
        ),
    )


@pytest.mark.parametrize(
    "tokens,limit,chunk,expected",
    [
        (192, 128, 96, 96),
        (288, 128, 96, 96),
        (256, 128, 96, None),
        (96, 128, 96, None),
    ],
)
def test_even_untiled_rows(tokens, limit, chunk, expected):
    assert selection.even_untiled_rows(tokens, limit, chunk) == expected


def test_resolve_block_topk_plan_routing():
    # Non-publishing calls must route to sparsecore_topk, never block_topk.
    with patch.object(block_topk, "is_supported") as mock_supported:
        assert selection._resolve_block_topk_plan(32, 65536, 512, None) is None
        mock_supported.assert_not_called()

    # force_last_block=True may pick the resident (block_maxima=0) path.
    blocks_forced = selection.TileBlocks(
        count=2048, block_size=8, force_last_block=True, rows=lambda *a, **kw: None
    )
    with patch.object(block_topk, "is_supported", return_value=True) as mock_supported:
        plan = selection._resolve_block_topk_plan(32, 65536, 512, blocks_forced)
        assert plan == selection._BlockTopKPlan(
            block_size=8,
            maxima_block=8,
            given_maxima=False,
            top_blocks=2048,
            publish_maxima=False,
        )
        assert mock_supported.call_args.kwargs["resident_only"] is True

    # force_last_block=False must skip resident (unmasked tail would corrupt
    # published block ranking) and fall through to given_maxima=True.
    blocks_unforced = selection.TileBlocks(
        count=2048, block_size=8, force_last_block=False, rows=lambda *a, **kw: None
    )
    calls = []

    def fake_supported(*args, **kwargs):
        calls.append(kwargs)
        # Reject resident and unfolded; accept 2x folded given_maxima.
        return kwargs.get("given_maxima", False) and args[3] == 16

    with patch.object(block_topk, "is_supported", side_effect=fake_supported):
        plan = selection._resolve_block_topk_plan(32, 524288, 512, blocks_unforced)
        assert plan == selection._BlockTopKPlan(
            block_size=16,
            maxima_block=8,
            given_maxima=True,
            top_blocks=2048,
            publish_maxima=True,
        )
        assert all(not c.get("resident_only", False) for c in calls)


def test_block_topk_selection_plan_resident_accounts_for_fetched_vector():
    rows, width, k, block_size, publish = 32, 49408, 512, 8, 2048
    lanes, sc_lanes = 128, 16
    block_width = ((width // block_size + lanes - 1) // lanes) * lanes
    fetch_limit = block_topk.default_blocks(k, sc_lanes)
    candidates = fetch_limit * block_size
    fixed_words = (
        block_topk.RADIX_BUCKETS
        + fetch_limit
        + max(fetch_limit, candidates, publish)
        + k
        + lanes
    )
    # Exact 1-buffer resident words without the 1-vector fetched scratch buffer.
    words_without_fetched = fixed_words + block_width + width

    def plan_for_vmem(vmem_bytes):
        fake_info = SimpleNamespace(
            num_lanes=lanes,
            sparse_core=SimpleNamespace(
                num_lanes=sc_lanes,
                vmem_capacity_bytes=vmem_bytes,
            ),
        )
        with (
            patch.object(block_topk.jax, "default_backend", return_value="tpu"),
            patch.object(block_topk.pltpu, "get_tpu_info", return_value=fake_info),
        ):
            return block_topk._selection_plan(
                rows, width, k, block_size, None, 0, publish=publish
            )

    # Budget short by 64B (sc_lanes words) must NOT pick resident mode.
    under_plan = plan_for_vmem(4 * words_without_fetched)
    assert under_plan is None or not under_plan[-2]
    # Budget with sc_lanes words included fits 1-buffer resident mode.
    exact_plan = plan_for_vmem(4 * (words_without_fetched + sc_lanes))
    assert exact_plan is not None and exact_plan[-2] is True and exact_plan[-1] == 1


@pytest.mark.parametrize(
    "shape,stride,expected",
    [
        ((16, 72, 128), 36, (32, 33, 128, 33, 36)),
        ((16, 40, 128), 40, (16, 33, 128, 33, 40)),
        ((1173 * 36, 128), 36, (1173, 33, 128, 33, 36)),
        ((1173 * 40, 128), 40, (1173, 33, 128, 33, 40)),
    ],
)
def test_fp8_cache_layout_accepts_tpu_contiguous_int32_shapes(shape, stride, expected):
    from sglang_tpu.kernels.index_selection.fp8.pages import cache_layout

    assert cache_layout(shape, jnp.dtype(jnp.int32), page_stride=stride) == expected


@pytest.mark.parametrize(
    "shape,stride",
    [
        ((16, 36, 128), 36),
        ((16, 33, 128), None),
    ],
)
def test_fp8_cache_layout_rejects_unaligned_3d_int32_dim1(shape, stride):
    from sglang_tpu.kernels.index_selection.fp8.pages import cache_layout

    with pytest.raises(ValueError, match="multiple of 8"):
        cache_layout(shape, jnp.dtype(jnp.int32), page_stride=stride)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
