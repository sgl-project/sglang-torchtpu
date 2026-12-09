# SPDX-License-Identifier: Apache-2.0
"""CPU tests for SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT (prefill indexer: the
pipelined streaming top-k ids skip compact_ids). The device prefix contract is in
test/registered/tpu/unit/test_dsv41_idx_stream_no_compact_device.py."""

import importlib.util
import inspect
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=20, suite="stage-a-test-tpu-unit", chips=1)

_HAS_JAX = importlib.util.find_spec("jax") is not None
pytestmark = pytest.mark.skipif(not _HAS_JAX, reason="requires JAX")


def test_default_off():
    from sglang_tpu.envs import envs as tpu_envs

    assert tpu_envs.SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT.get() is False


# (compact, stream_select, ascending path, flag, prefill program) -> skips the sort
GATE_CASES = [
    ((True, True, False, True, True), True),  # the one engaging case
    ((True, True, False, False, True), False),  # flag off: unchanged
    ((False, True, False, True, True), False),  # no IDX_BLOCK_COMPACT: ops sorts anyway
    ((True, False, False, True, True), False),  # not streaming top-k (lax.top_k)
    ((True, True, True, True, True), False),  # block top-k paths are already ascending
    (
        (True, True, False, True, False),
        False,
    ),  # decode / verify programs keep their order
]


@pytest.mark.parametrize("args,expected", GATE_CASES)
def test_gate(args, expected):
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    assert selection.stream_skips_compact(*args) is expected


def test_extend_threshold_is_above_every_verify_program():
    """Decode / verify programs are at most 64 requests x 6 draft rows; the smallest
    extend bucket is 512 rows."""
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    assert selection.STREAM_NO_COMPACT_MIN_ROWS > 64 * 6
    assert selection.STREAM_NO_COMPACT_MIN_ROWS <= 512


def test_gate_is_wired_into_both_pipelined_returns():
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    src = inspect.getsource(selection._select_fp8_indexer_jax)
    assert "tpu_envs.SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT.get()" in src
    assert "tokens >= STREAM_NO_COMPACT_MIN_ROWS" in src
    assert src.count("done(select_pipelined(), pipelined_compact)") == 2
    # The serial path keeps its own sort.
    assert "lambda: done(select_serial())" in src


def test_compact_ids_only_reorders_a_valid_prefix():
    """What the skip gives up: the order, not the set or the -1 tail."""
    import jax.numpy as jnp
    import numpy as np

    from sglang_tpu.models.deepseek_v41.kernels.index_candidates.selection import (
        compact_ids,
    )

    rng = np.random.default_rng(3)
    ids = np.full((8, 512), -1, np.int32)
    for row in range(8):
        n = int(rng.integers(0, 513))
        ids[row, :n] = rng.choice(100000, size=n, replace=False)
    out = np.asarray(compact_ids(jnp.asarray(ids)))
    for row in range(8):
        n = int((ids[row] >= 0).sum())
        assert np.array_equal(np.sort(ids[row, :n]), out[row, :n])
        assert (out[row, n:] == -1).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
