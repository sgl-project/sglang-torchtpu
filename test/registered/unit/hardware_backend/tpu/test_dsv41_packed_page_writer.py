# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed FP8 page writer: consecutive runs, shuffled runs, random and decode
slots across tight uint8 and word-row-padded int32 (2D and 3D) cache layouts."""

import importlib.util
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=90,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

_HAS_JAX = importlib.util.find_spec("jax") is not None
pytestmark = pytest.mark.skipif(not _HAS_JAX, reason="requires JAX")

if _HAS_JAX:
    import jax.numpy as jnp

    from sglang_tpu.kernels.index_selection.fp8 import cache
    from sglang_tpu.kernels.index_selection.fp8.pages import (
        TOKENS_PER_ROW,
        cache_layout,
        cache_shape,
        key_fields,
    )


def _make_records(rng, slots, pattern):
    if pattern == "decode_rows":
        records = np.full(16, -1)
        records[:6] = rng.integers(0, slots - 6) + np.arange(6)
    elif pattern == "random":
        records = rng.choice(slots, 300, replace=False)
    else:
        first = rng.integers(0, slots // 2 - 700)
        records = np.concatenate(
            (first + np.arange(512), first + 1100 + np.arange(277), np.full(235, -1))
        )
        if pattern == "shuffled_runs":
            records[:300] = rng.permutation(records[:300])
    return jnp.asarray(records, jnp.int32)


@pytest.mark.parametrize(
    "layout_kind,page_size,page_stride",
    [
        ("uint8", 128, None),
        ("uint8", 256, None),
        ("int32_2d", 128, 33),
        ("int32_2d", 128, 36),
        ("int32_2d", 128, 40),
        ("int32_3d", 128, 36),
        ("int32_3d", 128, 40),
    ],
)
@pytest.mark.parametrize(
    "pattern", ["prefill_runs", "shuffled_runs", "random", "decode_rows"]
)
def test_packed_page_writer_matches_scatter(
    layout_kind, page_size, page_stride, pattern
):
    """The run-merging page writer (interpreted) is bitwise identical to a
    per-word scatter across tight uint8 and padded int32 layouts, leaving all
    padding rows untouched."""
    rng = np.random.default_rng(page_size * 7 + (page_stride or 0))
    fields = key_fields(128)
    pages = 24
    if layout_kind == "uint8":
        pool = jnp.asarray(
            rng.integers(0, 256, cache_shape(pages, page_size, 128), dtype=np.uint8)
        )
    elif layout_kind == "int32_2d":
        pool = jnp.asarray(
            rng.integers(
                -(2**31), 2**31, (pages * page_stride, TOKENS_PER_ROW), dtype=np.int32
            )
        )
    else:
        full_pages = pages // 2
        pool = jnp.asarray(
            rng.integers(
                -(2**31),
                2**31,
                (full_pages, 2 * page_stride, TOKENS_PER_ROW),
                dtype=np.int32,
            )
        )

    num_pages, _, _, _, rows_per_page = cache_layout(
        pool.shape, pool.dtype, page_stride=page_stride
    )
    records = _make_records(rng, num_pages * page_size, pattern)
    pages_idx = jnp.where(records >= 0, records // page_size, -1)
    columns = jnp.where(records >= 0, records % page_size, 0)
    values = jnp.asarray(
        rng.integers(-(2**31), 2**31, (records.size, fields), dtype=np.int32)
    )
    got = cache.write_packed_pages(
        pool,
        pages_idx,
        columns,
        values,
        page_stride=page_stride,
        interpret=True,
    )
    want = cache._write_packed_pages_cpu(
        pool, pages_idx, columns, values, page_stride=page_stride
    )
    assert got.shape == pool.shape and got.dtype == pool.dtype
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    if page_stride is not None and page_stride > fields:
        # Padding word rows between pages must remain untouched.
        got_pages = np.asarray(got).reshape(num_pages, rows_per_page, TOKENS_PER_ROW)
        orig_pages = np.asarray(pool).reshape(num_pages, rows_per_page, TOKENS_PER_ROW)
        np.testing.assert_array_equal(got_pages[:, fields:], orig_pages[:, fields:])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
