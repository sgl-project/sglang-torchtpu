"""SGLANG_TPU_DSV41_PUBLISH_MASK_IN_CONSUMER on TPU: candidate publication through the real
SparseCore top-k publishes bitwise the same ids with the visibility mask applied in the
consumer (newest block forced only) as with the full mask, even with garbage (NaN / inf /
huge) in the block maxima past each row's length. Covers the single-slice path and, at a
width past one slice, the partitioned long-row, short-row and row-group paths."""

import os
import sys
from contextlib import nullcontext

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=180,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

os.environ.setdefault("JAX_PLATFORMS", "tpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.kernels.deepseek_v41.index_selection import publication, selection

BLOCK = 8
COUNT = 2048  # SparseCore path: unordered, blocks >= 2048, 16 | k <= 4096
SLICE = 32 * 1024  # sparsecore_topk.MAX_SLICE_WORDS: wider rows partition (p > 1)


def _require_tpu():
    # JAX_PLATFORMS defaults to tpu above: a host without libtpu raises on the
    # backend probe instead of reporting another backend.
    try:
        on_tpu = jax.default_backend() == "tpu"
    except RuntimeError:
        on_tpu = False
    if not on_tpu:
        pytest.skip("SparseCore top-k requires TPU")


def _inputs(rows, blocks, seed, mode="any"):
    rng = np.random.default_rng(seed)
    maxima = rng.normal(size=(rows, blocks)).astype(np.float32)
    maxima[rng.random((rows, blocks)) < 0.05] = -np.inf  # empty blocks
    full = blocks * BLOCK
    if mode == "short":  # every row fits one slice
        lengths = rng.integers(0, (SLICE - 1024) * BLOCK, rows)
    elif mode == "grouped":  # long rows only inside one 8-row window
        lengths = rng.integers(0, (SLICE - 1024) * BLOCK, rows)
        lengths[8:12] = rng.integers((SLICE + 1024) * BLOCK, full + 1, 4)
    else:
        lengths = rng.integers(0, full + 1, rows)
        lengths[:4] = (0, full, 1, BLOCK * 300 + 3)  # empty, full, one key, mid
    live = -(-lengths // BLOCK)
    for r in range(rows):  # the scorer leaves trailing tiles unwritten
        maxima[r, live[r] :] = rng.choice(
            [np.nan, np.inf, 1e30, -1e30], blocks - live[r]
        )
    return jnp.asarray(maxima), jnp.asarray(lengths, jnp.int32)


def _publish(maxima, lengths, **kw):
    scores = jnp.zeros((maxima.shape[0], maxima.shape[1] * BLOCK), jnp.float32)
    out = selection._publish_candidate_blocks(scores, lengths, COUNT, BLOCK, True, **kw)
    return np.asarray(out)  # unsorted: the claim is bitwise, not set equality


def _off(maxima, lengths):
    return _publish(
        maxima,
        lengths,
        block_scores=publication.visible_block_scores(
            maxima, lengths, block_size=BLOCK
        ),
    )


@pytest.mark.parametrize(
    "rows,blocks,seed,mode",
    [
        (48, 2048, 0, "any"),  # one slice, keep-all rows
        (48, 16384, 1, "any"),  # one slice, eviction
        (144, 16384, 2, "any"),
        (48, 65536, 3, "any"),  # p > 1: long rows at the full width
        (48, 65536, 4, "short"),  # p > 1, every row fits a slice: short-row path
        (64, 65536, 5, "grouped"),  # SCTOPK_ROW_GROUPS window
    ],
)
def test_sparse_core_publication_is_bitwise(rows, blocks, seed, mode):
    _require_tpu()
    maxima, lengths = _inputs(rows, blocks, seed, mode)
    groups = (
        tpu_envs.SGLANG_TPU_SCTOPK_ROW_GROUPS.override(8)
        if mode == "grouped"
        else nullcontext()
    )
    with groups:
        off = _off(maxima, lengths)
        on = _publish(maxima, lengths, block_maxima=maxima)
    np.testing.assert_array_equal(on, off)


def test_positive_control_drops_the_newest_block():
    _require_tpu()
    maxima, lengths = _inputs(48, 16384, 6)  # COUNT < blocks: eviction happens
    off = _off(maxima, lengths)
    # Lengths-only mask, no newest-block force: some row must publish another set.
    unforced = jnp.where(jnp.isnan(maxima), -jnp.inf, maxima)
    bad = _publish(maxima, lengths, block_scores=unforced)
    assert not np.array_equal(np.sort(bad, axis=1), np.sort(off, axis=1))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
