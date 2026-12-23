# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed FP8 page writer & sorted FP8 prepare across tight uint8 and aligned
int32 (2D and 3D) cache layouts."""

import importlib.util
import os
import re
import sys
from unittest.mock import patch

os.environ["JAX_PLATFORMS"] = "cpu"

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
    import jax
    import jax.numpy as jnp

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels.index_selection.fp8 import cache, prepare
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


def test_sorted_fp8_admission_follows_flag():
    """SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK gates prepare_sorted_fp8 on verified
    bounded decode token counts across uint8 and aligned int32 caches."""
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    flag = tpu_envs.SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK
    assert flag.default is False
    u8_pool = jax.ShapeDtypeStruct(cache_shape(8, 128, 128), jnp.uint8)
    i32_pool = jax.ShapeDtypeStruct((8 * 36, TOKENS_PER_ROW), jnp.int32)
    with (
        patch(
            "sglang_tpu.pallas_export.get_pallas_tpu_device_kind", return_value="TPU7x"
        ),
        tpu_info_for_cpu_export(),
    ):
        for tokens in (128, 144, 256, 288, 384, 512):
            keys = jax.ShapeDtypeStruct((tokens, 128), jnp.bfloat16)
            recs = jax.ShapeDtypeStruct((tokens,), jnp.int32)
            with flag.override(False):
                assert not prepare.supports_sorted_fp8(u8_pool, recs, keys)
                assert not prepare.supports_sorted_fp8(
                    i32_pool, recs, keys, page_stride=36
                )
            with flag.override(True):
                assert prepare.supports_sorted_fp8(u8_pool, recs, keys)
                assert prepare.supports_sorted_fp8(i32_pool, recs, keys, page_stride=36)
        # Non-admitted count stays on native writer even with flag on.
        with flag.override(True):
            assert not prepare.supports_sorted_fp8(
                u8_pool,
                jax.ShapeDtypeStruct((200,), jnp.int32),
                jax.ShapeDtypeStruct((200, 128), jnp.bfloat16),
            )


@pytest.mark.parametrize(
    "page_stride,pool_spec",
    [
        (0, jax.ShapeDtypeStruct(cache_shape(64, 128, 128), jnp.uint8)),
        (36, jax.ShapeDtypeStruct((32, 72, TOKENS_PER_ROW), jnp.int32)),
        (40, jax.ShapeDtypeStruct((64, 40, TOKENS_PER_ROW), jnp.int32)),
    ],
    ids=["uint8", "int32_stride36", "int32_stride40"],
)
def test_fused_prepare_in_exported_index_k_write(page_stride, pool_spec):
    """Exported _write_index_k includes indexer_sorted_fp8_prepare iff enabled
    and at an admitted token count, across uint8 and aligned int32 roots."""
    from jax import export

    from sglang_tpu.models.deepseek_v41.ops import indexer
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    def exported_kernels(onebank, tokens):
        def write(index_k, rec, keys):
            return indexer._write_index_k(index_k, rec, keys, page_stride)

        with (
            tpu_envs.SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK.override(onebank),
            patch(
                "sglang_tpu.pallas_export.get_pallas_tpu_device_kind",
                return_value="TPU7x",
            ),
            tpu_info_for_cpu_export(),
        ):
            ir = export.export(jax.jit(write), platforms=("tpu",))(
                pool_spec,
                jax.ShapeDtypeStruct((tokens,), jnp.int32),
                jax.ShapeDtypeStruct((tokens, 128), jnp.bfloat16),
            ).mlir_module()
        return set(re.findall(r'kernel_name = "([^"]+)"', ir))

    for tokens in (128, 144):
        on = exported_kernels(True, tokens)
        assert "indexer_sorted_fp8_prepare" in on
        assert "write_packed_fp8_pages" in on
        off = exported_kernels(False, tokens)
        assert "indexer_sorted_fp8_prepare" not in off
        assert "write_packed_fp8_pages" in off
    assert "indexer_sorted_fp8_prepare" not in exported_kernels(True, 200)


def test_write_packed_pages_chunks_above_smem_cap():
    """Writes exceeding PACKED_FP8_MAX_SMEM_TOKENS split into SMEM-safe chunks."""
    from jax import export

    from sglang_tpu.kernels.index_selection.fp8 import cache as fp8_cache
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    rng = np.random.default_rng(7)
    num_pages, page_size, head_dim = 8, 128, 128
    count = 300
    cache0 = jnp.zeros(cache_shape(num_pages, page_size, head_dim), jnp.uint8)
    slots = rng.choice(num_pages * page_size, size=count, replace=False).astype(
        np.int32
    )
    pages = jnp.asarray(slots // page_size)
    columns = jnp.asarray(slots % page_size)
    values = jnp.asarray(rng.integers(0, 1 << 20, size=(count, 33), dtype=np.int32))
    expected = fp8_cache.write_packed_pages(
        cache0, pages, columns, values, interpret=True
    )
    with patch.object(fp8_cache, "PACKED_FP8_MAX_SMEM_TOKENS", 128):
        chunked = fp8_cache.write_packed_pages(
            cache0, pages, columns, values, interpret=True
        )
    np.testing.assert_array_equal(np.asarray(chunked), np.asarray(expected))

    # 65536 tokens (512 pages x 128) must split into 2 calls so SMEM stays < 1 MiB.
    with (
        patch(
            "sglang_tpu.pallas_export.get_pallas_tpu_device_kind",
            return_value="TPU7x",
        ),
        tpu_info_for_cpu_export(),
    ):
        ir = export.export(jax.jit(fp8_cache.write_index_keys), platforms=("tpu",))(
            jax.ShapeDtypeStruct(cache_shape(512, 128, 128), jnp.uint8),
            jax.ShapeDtypeStruct((65536,), jnp.int32),
            jax.ShapeDtypeStruct((65536, 128), jnp.bfloat16),
        ).mlir_module()
    assert ir.count('kernel_name = "write_packed_fp8_pages"') == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
