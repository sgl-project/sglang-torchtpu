# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED on a TPU: sparse_mla.gather_page_ids with
the chunk loop bounded by each token block's largest logical page returns the same
page ids as the full loop, for a deep single request (short and long page ranges),
mixed requests, padded rows and a ragged token count; one changed table entry changes
the output (positive control); the flag is off by default. Through the served caller,
csa2 cache.prepare_main_records, the module imports and runs with the flag unset (on
the CPU too), and with the flag off and on matches a NumPy reference on a TPU.

Usage:
    python test/registered/tpu/unit/test_dsv4_gather_page_ids_bounded.py
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=120,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

SEQS, PPS, K = 64, 4096, 512


def _case(tokens, reqs, top, padded, seed):
    rng = np.random.default_rng(seed)
    table = rng.integers(1, 1 << 20, size=(SEQS, PPS)).astype(np.int32)
    seq = np.zeros(tokens, np.int32)
    logical = np.zeros((tokens, K), np.int32)
    per = max(1, tokens // reqs)
    for r in range(reqs):
        rows = slice(r * per, tokens if r == reqs - 1 else (r + 1) * per)
        seq[rows] = r
        hi = top if reqs == 1 else int(rng.integers(32, top))
        logical[rows] = rng.integers(0, hi, size=(rows.stop - rows.start, K))
    if padded:
        seq[tokens // 2 :] = 0
        logical[tokens // 2 :] = 0
    return jnp.asarray(table.reshape(-1)), jnp.asarray(logical), jnp.asarray(seq)


requires_tpu = pytest.mark.skipif(jax.default_backend() != "tpu", reason="needs a TPU")


@requires_tpu
@pytest.mark.parametrize(
    "tokens,reqs,top,padded",
    [
        (2048, 1, 256, False),
        (2048, 1, 2700, False),
        (2048, 8, 672, False),
        (2048, 1, 672, True),
        (1020, 3, 4096, False),
    ],
)
def test_bounded_is_bitwise(tokens, reqs, top, padded):
    from sglang_tpu.dsv4.core_attention import sparse_mla

    table, logical, seq = _case(tokens, reqs, top, padded, seed=tokens + reqs + top)
    full = sparse_mla.gather_page_ids(table, logical, seq, SEQS, bounded=False)
    bounded = sparse_mla.gather_page_ids(table, logical, seq, SEQS, bounded=True)
    np.testing.assert_array_equal(np.asarray(full), np.asarray(bounded))


@requires_tpu
def test_positive_control():
    from sglang_tpu.dsv4.core_attention import sparse_mla

    table, logical, seq = _case(2048, 1, 672, False, seed=7)
    logical = logical.at[0, 0].set(1)
    full = sparse_mla.gather_page_ids(table, logical, seq, SEQS, bounded=False)
    changed = sparse_mla.gather_page_ids(
        table.at[1].add(1), logical, seq, SEQS, bounded=True
    )
    assert not np.array_equal(np.asarray(full), np.asarray(changed))


def test_flag_defaults_off():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache

    field = tpu_envs.SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED
    assert field.default is False
    with field.override(None):
        field.clear()
        assert not cache._gather_page_ids_bounded()
    with field.override(True):
        assert cache._gather_page_ids_bounded()


def test_min_rows_gate():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache

    on = tpu_envs.SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED
    floor = tpu_envs.SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED_MIN_ROWS
    assert floor.default is None
    with on.override(True), floor.override(None):
        assert cache._gather_page_ids_bounded(96)
        assert cache._gather_page_ids_bounded(2048)
    with on.override(True), floor.override(385):
        assert not cache._gather_page_ids_bounded(384)
        assert cache._gather_page_ids_bounded(385)
        assert cache._gather_page_ids_bounded(2048)
    with on.override(False), floor.override(385):
        assert not cache._gather_page_ids_bounded(2048)


PAGE = 64


def _records_case(tokens, reqs, cols, live, seed):
    """[tokens, 512] valid-prefix selections over `reqs` ragged requests, of which the
    first `live` rows are real (starts[-1] == live) and the rest are padding."""
    rng = np.random.default_rng(seed)
    table = rng.integers(1, 1 << 24, size=(reqs, cols)).astype(np.int32)
    cuts = np.sort(rng.choice(np.arange(1, live), size=reqs - 1, replace=False))
    starts = np.concatenate([[0], cuts, [live]]).astype(np.int32)
    counts = rng.integers(1, K + 1, size=tokens)
    selected = rng.integers(0, cols * PAGE, size=(tokens, K)).astype(np.int32)
    selected[np.arange(K)[None, :] >= counts[:, None]] = -1
    return table, starts, selected


def _records_reference(table, starts, selected):
    rows = np.arange(selected.shape[0])
    req = np.clip(np.searchsorted(starts, rows, side="right") - 1, 0, len(table) - 1)
    valid = (selected >= 0) & (rows < starts[-1])[:, None]
    logical = np.maximum(selected, 0)
    pages = table[req[:, None], logical // PAGE]
    records = np.where(valid, pages * PAGE + logical % PAGE, -1).astype(np.int32)
    return records, valid.sum(axis=1).astype(np.int32)


def _prepare(table, starts, selected):
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache

    # The flag is read at trace time and is not a jit cache key: retrace per arm.
    cache.prepare_main_records.clear_cache()
    records, counts = cache.prepare_main_records(
        jnp.asarray(selected), jnp.asarray(table), jnp.asarray(starts), page_size=PAGE
    )
    return np.asarray(records), np.asarray(counts)


def test_served_caller_imports_and_runs_with_flag_unset():
    from sglang_tpu.envs import envs as tpu_envs

    table, starts, selected = _records_case(256, 3, 64, 200, seed=3)
    with tpu_envs.SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED.override(None):
        tpu_envs.SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED.clear()
        records, counts = _prepare(table, starts, selected)
    want_records, want_counts = _records_reference(table, starts, selected)
    np.testing.assert_array_equal(records, want_records)
    np.testing.assert_array_equal(counts, want_counts)


@requires_tpu
@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize(
    "tokens,reqs,cols,live",
    [
        (2048, 2, 700, 2048),  # deep rows reach page 700
        (2048, 8, 1024, 1500),  # ragged requests, padded tail rows
        (1020, 3, 4096, 1020),  # ragged token count, full-width table
    ],
)
def test_served_caller_matches_reference(flag, tokens, reqs, cols, live):
    from sglang_tpu.envs import envs as tpu_envs

    table, starts, selected = _records_case(
        tokens, reqs, cols, live, seed=tokens + cols
    )
    with tpu_envs.SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED.override(flag):
        records, counts = _prepare(table, starts, selected)
    want_records, want_counts = _records_reference(table, starts, selected)
    np.testing.assert_array_equal(records, want_records)
    np.testing.assert_array_equal(counts, want_counts)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
