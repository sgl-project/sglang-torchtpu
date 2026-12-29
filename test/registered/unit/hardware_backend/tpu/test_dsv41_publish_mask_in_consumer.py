# SPDX-License-Identifier: Apache-2.0
"""Candidate publication applies the block visibility mask in its SparseCore
consumer (forcing only the newest visible block), publishing bitwise the same
IDs as the full visibility mask."""

import importlib.util
import os
import sys
from unittest import mock

os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
import pytest

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=20,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

_HAS_JAX = importlib.util.find_spec("jax") is not None
needs_jax = pytest.mark.skipif(not _HAS_JAX, reason="requires JAX")

BLOCK = 8


def _live(lengths, blocks):
    return -(-np.clip(np.asarray(lengths), 0, blocks * BLOCK) // BLOCK)


def _maxima(rows, blocks, lengths, seed=0, garbage=True):
    import jax.numpy as jnp

    rng = np.random.default_rng(seed)
    m = rng.normal(size=(rows, blocks)).astype(np.float32)
    m[rng.random((rows, blocks)) < 0.05] = -np.inf  # empty blocks
    if garbage:
        # The scorer leaves trailing tiles unwritten: anything may sit past a row's length.
        live = _live(lengths, blocks)
        for r in range(rows):
            m[r, live[r] :] = rng.choice(
                [np.nan, np.inf, 1e30, -1e30], size=blocks - live[r]
            )
    return jnp.asarray(m)


def _lengths(rows, blocks, seed=1):
    import jax.numpy as jnp

    rng = np.random.default_rng(seed)
    lengths = rng.integers(0, blocks * BLOCK + 1, rows)
    lengths[0], lengths[1], lengths[2] = 0, blocks * BLOCK, 1  # empty, full, one key
    return jnp.asarray(lengths, jnp.int32)


@needs_jax
def test_newest_block_forced_matches_the_mask_on_visible_blocks():
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import publication

    rows, blocks = 16, 64
    lengths = _lengths(rows, blocks)
    maxima = _maxima(rows, blocks, np.asarray(lengths))
    full = np.asarray(
        publication.visible_block_scores(maxima, lengths, block_size=BLOCK)
    )
    forced = np.asarray(
        publication.newest_block_forced(maxima, lengths, block_size=BLOCK)
    )
    live = _live(lengths, blocks)
    for r in range(rows):
        np.testing.assert_array_equal(forced[r, : live[r]], full[r, : live[r]])
        if live[r] > 0:
            assert forced[r, live[r] - 1] == np.inf
        else:  # no visible block: nothing is forced
            np.testing.assert_array_equal(forced[r], np.asarray(maxima)[r])


def _reference_sparse_core_top_k(
    scores, k, lengths, scheduling_group_id=None, short_slice=False
):
    del scheduling_group_id, short_slice
    import jax
    import jax.numpy as jnp

    visible = jnp.arange(scores.shape[1])[None, :] < lengths[:, None]
    assert not bool(jnp.any(jnp.isnan(scores) & visible)), "NaN in a visible block"
    masked = jnp.where(visible, scores, -jnp.inf)
    values, ids = jax.lax.top_k(masked, k)
    return jnp.where(values > -jnp.inf, ids, -1)


def _published(maxima, lengths, count, unordered, on):
    import jax.numpy as jnp

    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import publication

    scores = jnp.zeros((maxima.shape[0], maxima.shape[1] * BLOCK), jnp.float32)
    if on:
        kw = {"block_maxima": maxima}
    else:
        kw = {
            "block_scores": publication.visible_block_scores(
                maxima, lengths, block_size=BLOCK
            )
        }
    out = publication.publish_candidate_blocks(
        scores, lengths, count, BLOCK, unordered, **kw
    )
    return np.asarray(out)  # unsorted: the claim is bitwise, not set equality


@needs_jax
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sparse_core_path_publishes_the_same_ids(seed):
    import jax.numpy as jnp

    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import publication
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    rows, blocks, count = 12, 2048, 64  # SparseCore path: blocks >= 2048, 16 | k
    lengths = _lengths(rows, blocks, seed + 10)
    maxima = _maxima(rows, blocks, np.asarray(lengths), seed=seed)
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_pallas_tpu_device_kind", return_value="TPU7x"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(
            publication, "_sparsecore_top_k", _reference_sparse_core_top_k
        ),
    ):
        off = _published(maxima, lengths, count, True, on=False)
        on = _published(maxima, lengths, count, True, on=True)
        # Positive control: dropping the newest-block force changes the published set.
        bad = publication.publish_candidate_blocks(
            jnp.zeros((rows, blocks * BLOCK)),
            lengths,
            count,
            BLOCK,
            True,
            block_scores=jnp.where(
                jnp.arange(blocks)[None] < jnp.asarray(_live(lengths, blocks))[:, None],
                maxima,
                -jnp.inf,
            ),
        )
    np.testing.assert_array_equal(on, off)
    assert not np.array_equal(np.sort(np.asarray(bad), axis=1), np.sort(off, axis=1))


@needs_jax
def test_lax_fallback_keeps_the_full_mask():
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import publication

    rows, blocks, count = 8, 64, 16  # blocks < 2048: lax.top_k path
    lengths = _lengths(rows, blocks)
    maxima = _maxima(rows, blocks, np.asarray(lengths), garbage=False)
    with mock.patch.object(
        publication, "_sparsecore_top_k", side_effect=AssertionError("SC path")
    ):
        np.testing.assert_array_equal(
            _published(maxima, lengths, count, True, on=True),
            _published(maxima, lengths, count, True, on=False),
        )


@needs_jax
def test_block_scores_and_block_maxima_are_exclusive():
    import jax.numpy as jnp

    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import publication

    m = jnp.zeros((2, 64), jnp.float32)
    with pytest.raises(ValueError, match="exclusive"):
        publication.publish_candidate_blocks(
            jnp.zeros((2, 512)),
            jnp.ones(2, jnp.int32),
            16,
            BLOCK,
            True,
            block_scores=m,
            block_maxima=m,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
