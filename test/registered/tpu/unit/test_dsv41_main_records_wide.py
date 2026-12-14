# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_MAIN_RECORDS_WIDE on a TPU: csa2 cache.prepare_main_records
through its fused wide kernel (decode_preparation.main_records_wide_call) gives the
same records and counts as the native path, at the served decode buckets (6 tokens
per request, 1 to 64 requests) with 4096-column page tables, for deep selections,
padded rows and -1 table entries. A changed table entry changes the output
(positive control). Exported for TPU as the served op bridge exports it, the
program contains the fused kernel with the flag on and not with it off. The flag
is off by default.

Usage:
    python test/registered/tpu/unit/test_dsv41_main_records_wide.py
"""

import os
import re
import sys
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=180,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

PAGE, COLS, K = 64, 4096, 512
requires_tpu = pytest.mark.skipif(jax.default_backend() != "tpu", reason="needs a TPU")


def _case(requests, top, live, seed):
    """6 rows per request; per-request largest page uniform below `top`; rows at
    or past `live` are padding (starts clipped to it)."""
    rng = np.random.default_rng(seed)
    tokens = 6 * requests
    table = rng.integers(-1, 1 << 24, size=(requests, COLS)).astype(np.int32)
    starts = np.minimum(np.arange(requests + 1) * 6, live).astype(np.int32)
    tops = rng.integers(1, top + 1, size=requests)
    req = np.repeat(np.arange(requests), 6)
    selected = (
        rng.integers(0, 1 << 30, size=(tokens, K)) % (tops[req][:, None] * PAGE)
    ).astype(np.int32)
    counts = rng.integers(1, K + 1, size=tokens)
    selected[np.arange(K)[None, :] >= counts[:, None]] = -1
    # Row 0 (always live) selects a page whose table entry is -1: exercises the
    # sign byte of the limb reconstruction.
    selected[0, 0] = min(3, top - 1) * PAGE + 1
    table[0, min(3, top - 1)] = -1
    return selected, table, starts


def _prepare(selected, table, starts, wide):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache

    # The flag is read at trace time and is not a jit cache key: retrace per arm.
    cache.prepare_main_records.clear_cache()
    with tpu_envs.SGLANG_TPU_DSV41_MAIN_RECORDS_WIDE.override(wide):
        records, counts = cache.prepare_main_records(
            jnp.asarray(selected),
            jnp.asarray(table),
            jnp.asarray(starts),
            page_size=PAGE,
            onehot_requests=True,
        )
    return np.asarray(records), np.asarray(counts)


@requires_tpu
@pytest.mark.parametrize(
    "requests,top,live",
    [
        (1, 700, 6),
        (8, 700, 48),
        (16, 700, 96),
        (24, 700, 144),
        (32, 700, 192),
        (64, 700, 384),
        (16, 4096, 96),  # deep: every chunk
        (16, 2, 96),  # shallow: one chunk
        (32, 700, 150),  # padded tail rows
    ],
)
def test_wide_is_bitwise(requests, top, live):
    args = _case(requests, top, live, seed=requests * 7 + top + live)
    native = _prepare(*args, wide=False)
    wide = _prepare(*args, wide=True)
    np.testing.assert_array_equal(native[0], wide[0])
    np.testing.assert_array_equal(native[1], wide[1])


@requires_tpu
def test_positive_control():
    selected, table, starts = _case(16, 700, 96, seed=3)
    selected[0, 0] = 5 * PAGE
    native = _prepare(selected, table, starts, wide=False)
    table = table.copy()
    table[0, 5] += 1
    wide = _prepare(selected, table, starts, wide=True)
    assert not np.array_equal(native[0], wide[0])


def _exported_ir(requests, wide):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    def prepare(selected, table, starts):
        return cache.prepare_main_records(
            selected, table, starts, page_size=PAGE, onehot_requests=True
        )

    cache.prepare_main_records.clear_cache()
    with (
        tpu_envs.SGLANG_TPU_DSV41_MAIN_RECORDS_WIDE.override(wide),
        patch(
            "sglang_tpu.pallas_export.get_pallas_tpu_device_kind", return_value="TPU7x"
        ),
        tpu_info_for_cpu_export(),
    ):
        return export.export(jax.jit(prepare), platforms=("tpu",))(
            jax.ShapeDtypeStruct((6 * requests, K), jnp.int32),
            jax.ShapeDtypeStruct((requests, COLS), jnp.int32),
            jax.ShapeDtypeStruct((requests + 1,), jnp.int32),
        ).mlir_module()


def _kernels(ir):
    """Pallas kernel names in an exported program (the kernel_name attribute, so
    debug locations and function names cannot match)."""
    return set(re.findall(r'kernel_name = "([^"]+)"', ir))


@requires_tpu
@pytest.mark.parametrize("requests", [8, 16, 24])
def test_fused_kernel_in_exported_program(requests):
    assert "dsv41_main_records_wide" in _kernels(_exported_ir(requests, wide=True))
    native = _kernels(_exported_ir(requests, wide=False))
    assert "dsv41_main_records_wide" not in native
    assert "dsv41_main_records_matrix" not in native
    assert any(name.startswith("gather_page_ids") for name in native)


def test_flag_defaults_off():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache

    field = tpu_envs.SGLANG_TPU_DSV41_MAIN_RECORDS_WIDE
    assert field.default is False
    with field.override(None):
        field.clear()
        assert not cache._main_records_wide()
    with field.override(True):
        assert cache._main_records_wide()


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
