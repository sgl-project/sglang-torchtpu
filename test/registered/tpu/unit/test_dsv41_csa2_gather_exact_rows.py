# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS: the SparseCore KV gather with
exact_rows=True returns the padded gather's real rows bitwise, at verify and
extend row counts, with one or two banks, shallow and deep, invalid ids
included; and logs its engagement once per traced row count."""

import logging
import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=120,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

os.environ.setdefault("JAX_PLATFORMS", "tpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache

RECORDS = 1 << 16


def _banks(banks):
    key = jax.random.PRNGKey(banks)
    half = RECORDS // banks
    words = tuple(
        jax.random.randint(
            jax.random.fold_in(key, i), (half, 128), -(2**30), 2**30, jnp.int32
        )
        for i in range(banks)
    )
    scales = tuple(
        jax.random.uniform(jax.random.fold_in(key, 10 + i), (half,), jnp.float32)
        for i in range(banks)
    )
    return (words[0], scales[0]) if banks == 1 else (words, scales)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("banks", [1, 2])
@pytest.mark.parametrize("rows", [6, 12, 24, 48, 96, 33, 120, 144, 240])
def test_exact_rows_match_the_padded_gather(rows, banks, deep):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore gather requires TPU")
    words, scales = _banks(banks)
    rng = np.random.default_rng(rows)
    ids = rng.integers(0, RECORDS, (rows, 512)).astype(np.int32)
    ids[rng.random(ids.shape) < 0.05] = -1
    ids[0] = -1  # a fully invalid real row
    half = RECORDS // banks
    ids[1, :4] = [half - 1, half, RECORDS - 1, RECORDS]  # bank edges, one past the end
    ids = jnp.asarray(ids)
    want = cache.gather_csa2_kv_sc(words, scales, ids, deep=deep)
    got = cache.gather_csa2_kv_sc(words, scales, ids, deep=deep, exact_rows=True)
    for g, w in zip(got, want):
        assert g.shape == w.shape
        np.testing.assert_array_equal(
            np.asarray(g).view(np.uint32), np.asarray(w).view(np.uint32)
        )


def test_engagement_logged_once_per_row_count(caplog):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore gather requires TPU")
    cache._log_exact_rows.cache_clear()
    words, scales = _banks(1)
    ids = jnp.zeros((7, 512), jnp.int32)
    with caplog.at_level(logging.INFO, logger=cache.__name__):
        for _ in range(2):
            cache.gather_csa2_kv_sc(words, scales, ids, deep=True, exact_rows=True)
    lines = [r.message for r in caplog.records if "exact rows engaged" in r.message]
    assert lines == ["[csa2] SC gather exact rows engaged: 7 query rows (3584 ids)"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
