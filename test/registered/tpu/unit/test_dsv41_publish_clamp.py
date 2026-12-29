# SPDX-License-Identifier: Apache-2.0
"""Indexer publication block maxima: the live-length clamp is bitwise identical
to the unclamped Pallas kernel and jnp reduce, even with garbage past lengths."""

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

from sglang_tpu.models.deepseek_v41.kernels.index_candidates import publication
from sglang_tpu.models.deepseek_v41.kernels.index_candidates.tuned import (
    PUBLISH_BLOCK_MAX_CLAMPED_CONFIG,
    PUBLISH_BLOCK_MAX_CONFIG,
)

BLOCK = 8


def _reference(scores, lengths):
    rows, width = scores.shape
    masked = np.where(np.arange(width)[None, :] < lengths[:, None], scores, -np.inf)
    reduced = masked.reshape(rows, -1, BLOCK).max(-1)
    last = (lengths - 1) // BLOCK
    return np.where(
        np.arange(reduced.shape[1])[None, :] == last[:, None], np.inf, reduced
    )


CONFIGS = sorted(
    {
        (k[1], k[2], v)
        for k, v in {
            **PUBLISH_BLOCK_MAX_CONFIG,
            **PUBLISH_BLOCK_MAX_CLAMPED_CONFIG,
        }.items()
        if k[0] == 7 and k[3] == BLOCK
    }
)


@pytest.mark.parametrize("poison", [np.nan, 3.0e38])
@pytest.mark.parametrize("rows,width,config", CONFIGS)
def test_clamped_block_max_is_bitwise_exact(rows, width, config, poison):
    if jax.default_backend() != "tpu":
        pytest.skip("Pallas block-max kernel requires TPU")
    rng = np.random.default_rng(rows + width)
    scores = rng.normal(size=(rows, width)).astype(np.float32)
    # Live lengths well below the width (the clamp's case), plus edge rows.
    lengths = rng.integers(1, max(2, width // 3), rows).astype(np.int32)
    lengths[0] = 0
    lengths[-1] = width
    scores[np.arange(width)[None, :] >= lengths[:, None]] = poison
    s, n = jnp.asarray(scores), jnp.asarray(lengths)
    expected = _reference(scores, lengths).astype(np.float32)
    for clamp in (False, True):
        got = np.asarray(
            publication._candidate_block_scores(s, n, BLOCK, config, clamp)
        )
        np.testing.assert_array_equal(
            got.view(np.uint32), expected.view(np.uint32), f"clamp={clamp}"
        )


@pytest.mark.parametrize("poison", [np.nan, 3.0e38])
def test_candidate_block_scores_cpu_fallback_and_visible_maxima(poison):
    """Untargeted CPU path and visible_block_scores match reference bitwise."""
    rows, width = 12, 4096
    rng = np.random.default_rng(41)
    scores = rng.normal(size=(rows, width)).astype(np.float32)
    lengths = rng.integers(0, width + 1, rows).astype(np.int32)
    lengths[0], lengths[1], lengths[-1] = 0, 1, width
    scores[np.arange(width)[None, :] >= lengths[:, None]] = poison
    expected = _reference(scores, lengths).astype(np.float32)
    got = np.asarray(
        publication.candidate_block_scores(
            jnp.asarray(scores), jnp.asarray(lengths), block_size=BLOCK
        )
    )
    np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))

    clean = np.where(np.arange(width)[None, :] < lengths[:, None], scores, -np.inf)
    maxima = clean.reshape(rows, -1, BLOCK).max(-1).astype(np.float32)
    live = -(-lengths // BLOCK)
    maxima[np.arange(maxima.shape[1])[None, :] >= live[:, None]] = poison
    vis = np.asarray(
        publication.visible_block_scores(
            jnp.asarray(maxima), jnp.asarray(lengths), block_size=BLOCK
        )
    )
    np.testing.assert_array_equal(vis.view(np.uint32), expected.view(np.uint32))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
