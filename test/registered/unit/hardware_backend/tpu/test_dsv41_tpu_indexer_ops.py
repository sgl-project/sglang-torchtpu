# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DeepSeek-V4.1 indexer page-table masking."""

import importlib.util
import os
import sys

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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))


def test_compact_ids_matches_ops_compact():
    """selection.compact_ids (IDX_BLOCK_COMPACT) is the ops-level _compact."""
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates.selection import (
        compact_ids,
    )

    rng = np.random.default_rng(0)
    ids = rng.integers(-1, 1 << 20, size=(37, 512)).astype(np.int32)
    ids[3] = -1
    ids[5, ::2] = -1
    np.testing.assert_array_equal(
        np.asarray(compact_ids(jnp.asarray(ids))),
        np.asarray(indexer._compact(jnp.asarray(ids))),
    )
    already = np.asarray(indexer._compact(jnp.asarray(ids)))
    np.testing.assert_array_equal(
        np.asarray(compact_ids(jnp.asarray(already))), already
    )


@pytest.mark.parametrize("tokens", [512, 1024, 2048, 4096])
def test_maxima_never_engages_on_extend_programs(monkeypatch, tokens):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: True)
    assert not selection.maxima_rows_allowed(tokens)


@pytest.mark.parametrize("tokens", [6, 12, 48, 96, 192, 384])
def test_maxima_engages_on_verify_programs(monkeypatch, tokens):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: True)
    assert selection.maxima_rows_allowed(tokens)
    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: False)
    assert not selection.maxima_rows_allowed(tokens)


def test_maxima_gate_is_wired_into_selection():
    import inspect

    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    src = inspect.getsource(selection._select_fp8_indexer_jax)
    assert "maxima_env = decode_tiles and maxima_rows_allowed(tokens)" in src


@pytest.mark.parametrize(
    "tokens,limit,expected",
    [
        (384, 384, True),
        (385, 384, False),
        (0, 384, False),
        (192, 96, False),
        (96, 96, True),
        (512, 1024, True),
    ],
)
def test_maxima_rows_boundary_and_override(monkeypatch, tokens, limit, expected):
    """The cap is inclusive, zero rows never engage, and MAX_ROWS overrides the default."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: True)
    monkeypatch.setattr(
        tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS, "get", lambda: limit
    )
    assert selection.maxima_rows_allowed(tokens) is expected


def test_maxima_max_rows_default_is_384():
    from sglang_tpu.envs import envs as tpu_envs

    assert tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.default == 384
