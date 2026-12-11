# SPDX-License-Identifier: Apache-2.0
"""The deep SparseCore KV gather with live_rows=True returns the live_rows=False
gather's words and scales bitwise (dead rows are zeros either way), for
trailing, interleaved, all-dead and no-dead row patterns, one or two banks,
with and without exact_rows; and csa2_pipeline passes live_rows exactly for the
deep gather."""

import os
import sys
from unittest import mock

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=150,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

os.environ.setdefault("JAX_PLATFORMS", "tpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache, pipeline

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
        jax.random.uniform(
            jax.random.fold_in(key, 10 + i), (half,), jnp.float32, 0.01, 1.0
        )
        for i in range(banks)
    )
    return (words[0], scales[0]) if banks == 1 else (words, scales)


def _ids(rows, pattern):
    rng = np.random.default_rng(rows * 7 + len(pattern))
    ids = rng.integers(0, RECORDS, (rows, 512)).astype(np.int32)
    ids[rng.random(ids.shape) < 0.05] = -1
    if pattern == "trailing":  # served verify layout: live rows, then padding rows
        ids[rows // 3 :] = -1
    elif pattern == "interleaved":
        ids[1::3] = -1
    elif pattern == "all_dead":
        ids[:] = -1
    elif (
        pattern == "last_live"
    ):  # only the final row (the exact-output boundary) is live
        ids[:-1] = -1
    # a live row with a single valid id must still take the gather path
    if pattern not in ("all_dead", "last_live"):
        ids[0] = -1
        ids[0, 511] = RECORDS - 1
    if pattern in ("none", "interleaved"):  # id 0 and both bank edges in a live row
        ids[2, :4] = [0, RECORDS // 2 - 1, RECORDS // 2, RECORDS - 1]
    if pattern not in ("all_dead",) and rows > 4:
        # rows whose only valid id is 0 (row max == 0): first lane of the first
        # slice, and last lane of the last slice
        ids[3] = -1
        ids[3, 0] = 0
        ids[4] = -1
        ids[4, 511] = 0
    return jnp.asarray(ids)


@pytest.mark.parametrize("exact_rows", [False, True])
@pytest.mark.parametrize("banks", [1, 2])
@pytest.mark.parametrize(
    "pattern", ["trailing", "interleaved", "all_dead", "last_live", "none"]
)
@pytest.mark.parametrize("rows", [6, 24, 96, 33])
def test_live_rows_match_the_served_gather(rows, pattern, banks, exact_rows):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore gather requires TPU")
    words, scales = _banks(banks)
    ids = _ids(rows, pattern)
    want = cache.gather_csa2_kv_sc(words, scales, ids, deep=True, exact_rows=exact_rows)
    got = cache.gather_csa2_kv_sc(
        words, scales, ids, deep=True, exact_rows=exact_rows, live_rows=True
    )
    for g, w in zip(got, want):
        assert g.shape == w.shape
        np.testing.assert_array_equal(
            np.asarray(g).view(np.uint32), np.asarray(w).view(np.uint32)
        )
    dead = np.all(np.asarray(ids) < 0, axis=1)
    assert not np.asarray(got[0])[dead].any() and not np.asarray(got[1])[dead].any()


def test_one_executable_across_changing_dead_rows():
    """One traced program (static shape) serves every dead-row pattern."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore gather requires TPU")
    words, scales = _banks(2)
    cache.gather_csa2_kv_sc.clear_cache()
    for pattern in ("none", "trailing", "all_dead", "interleaved", "last_live"):
        ids = _ids(40, pattern)
        want = cache.gather_csa2_kv_sc(words, scales, ids, deep=True, exact_rows=True)
        got = cache.gather_csa2_kv_sc(
            words, scales, ids, deep=True, exact_rows=True, live_rows=True
        )
        for g, w in zip(got, want):
            np.testing.assert_array_equal(
                np.asarray(g).view(np.uint32), np.asarray(w).view(np.uint32)
            )
    # one served + one live_rows executable for all five patterns
    assert cache.gather_csa2_kv_sc._cache_size() == 2


def test_live_rows_requires_the_deep_gather():
    words, scales = _banks(1)
    for rows in (6, 0):  # also before the empty-records early return
        with pytest.raises(ValueError, match="deep"):
            cache.gather_csa2_kv_sc(
                words, scales, jnp.zeros((rows, 512), jnp.int32), live_rows=True
            )


@pytest.mark.parametrize("rows, calls", [(6, 1), (96, 2)])  # single / chunked gathers
@pytest.mark.parametrize("deep", [False, True])
def test_pipeline_passes_live_rows_for_the_deep_gather(deep, rows, calls):
    seen = []

    def fake_gather(words, scales, records, **kw):
        seen.append(kw)
        if len(seen) == calls:
            raise RuntimeError("stop after the gather call")
        return (
            jnp.zeros((*records.shape, 128), jnp.int32),
            jnp.zeros(records.shape, jnp.float32),
        )

    q = jnp.zeros((rows, 64, 512), jnp.bfloat16)
    with mock.patch.object(pipeline, "gather_csa2_kv_sc", fake_gather):
        with pytest.raises(RuntimeError, match="stop after"):
            pipeline.csa2_pipeline(
                q,
                None,  # words
                None,  # scales
                jnp.zeros((rows, 512), jnp.int32),  # records
                None,  # swa
                None,  # starts
                None,  # positions
                None,  # sink
                None,  # rope
                None,  # metadata
                None,  # bounds
                jnp.zeros((rows,), jnp.int32),  # counts
                chunk_size=64,
                bq=8,
                scale=1.0,
                compress_ratio=4,
                deep_gather=deep,
            )
    assert len(seen) == calls
    assert all(kw["live_rows"] is deep for kw in seen)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
