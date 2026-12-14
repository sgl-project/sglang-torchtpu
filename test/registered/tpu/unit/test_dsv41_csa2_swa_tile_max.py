# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_CSA2_SWA_TILE_MAX on a TPU (unit-scale, non-saturated inputs): the SWA-only CSA2 body with each
tile's row maxima taken with the keys on sublanes must give bit-identical
attention to the per-row lane reductions, for one and several requests,
page-aligned and unaligned starts, prefixes shorter than the 128-token window,
and row counts that end in a partial tile. The positive control flips one query
bit and must change the output.

Usage:
    python test/registered/tpu/unit/test_dsv41_csa2_swa_tile_max.py
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=300,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

HEADS, HD, PAGE = 64, 512, 64
SCALE = HD**-0.5

# (rows, requests, first position): unaligned, aligned, short prefix, partial tile.
CASES = [
    (1024, 1, 4099),
    (1024, 8, 4099),
    (1536, 3, 4096),
    (1024, 8, 100),
    (1020, 3, 4099),
]


def _bits(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))


def _inputs(rows, reqs, prefix, seed):
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache

    per = rows // reqs
    cols = -(-(prefix + per + rows % reqs) // PAGE)
    key = jax.random.PRNGKey(seed)
    k = jax.random.split(key, 5)
    table = (1 + jnp.arange(reqs * cols, dtype=jnp.int32)).reshape(reqs, cols)
    sizes = [per] * reqs
    sizes[-1] += rows - per * reqs
    starts = jnp.asarray(np.concatenate([[0], np.cumsum(sizes)]), jnp.int32)
    positions = jnp.asarray(
        np.concatenate([prefix + np.arange(n) for n in sizes]), jnp.int32
    )
    meta, _, _ = cache.prepare_swa_metadata(
        table,
        starts,
        positions,
        jnp.zeros((reqs,), jnp.int32),
        page_size=PAGE,
        page_stride=PAGE,
        row_offset=0,
        non_causal=False,
        onehot_requests=True,
    )
    # Unit-scale q and keys keep the softmax diffuse (logit std ~1). At 4x scale it
    # is one-hot, and a bitwise comparison only sees each row's argmax key.
    q = jax.random.normal(k[0], (rows, HEADS, HD), jnp.float32).astype(jnp.bfloat16)
    swa = jax.random.normal(k[1], (reqs * cols + 1, PAGE, HD), jnp.float32).astype(
        jnp.bfloat16
    )
    swa = swa.at[0].set(0)
    sink = jax.random.normal(k[2], (HEADS,), jnp.float32) * 2
    theta = jax.random.uniform(k[3], (rows, 32), jnp.float32) * 2 * np.pi
    cos = jnp.concatenate((jnp.ones((rows, 64)), jnp.repeat(jnp.cos(theta), 2, 1)), 1)
    sign = jnp.where(jnp.arange(64) % 2 == 0, 1.0, -1.0)
    sin = jnp.concatenate(
        (jnp.zeros((rows, 64)), jnp.repeat(jnp.sin(theta), 2, 1) * sign), 1
    )
    rope = jnp.stack((cos, sin), 1).astype(jnp.float32)
    return q, swa, starts, positions, sink, rope, meta


def _mean_top_weight(q, swa, sink, rows, reqs, prefix, sample=(0, 1, -1)):
    """Mean top-1 SWA softmax weight (sink included, all heads) over a few query
    rows: the inputs must not be saturated (one-hot)."""
    per = rows // reqs
    cols = -(-(prefix + per + rows % reqs) // PAGE)
    q, swa, sink = (np.asarray(x, np.float32) for x in (q, swa, sink))
    tops = []
    for row in (r % rows for r in sample):
        request = min(row // per, reqs - 1)
        position = prefix + row - request * per
        keys = np.arange(max(position - 127, 0), position + 1)
        k = swa[1 + request * cols + keys // PAGE, keys % PAGE]
        scores = (q[row] @ k.T) * SCALE
        top = np.maximum(scores.max(axis=1), sink)
        weights = np.exp(scores - top[:, None])
        total = weights.sum(axis=1) + np.exp(sink - top)
        tops.append(weights.max(axis=1) / total)
    return float(np.mean(tops))


def _attend(q, swa, starts, positions, sink, rope, meta, tile_max):
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import csa2

    return csa2.csa2(
        q,
        None,
        None,
        swa,
        starts,
        positions,
        sink,
        rope,
        swa_metadata=meta,
        scale=SCALE,
        bq=8,
        packed_operands=True,
        swa_tile_max=tile_max,
    )


@pytest.fixture(scope="module", autouse=True)
def tpu_backend():
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")


@pytest.mark.parametrize("rows,reqs,prefix", CASES)
def test_tile_max_is_bitwise(rows, reqs, prefix):
    args = _inputs(rows, reqs, prefix, seed=rows + reqs + prefix)
    q, swa, _, _, sink, _, _ = args
    assert _mean_top_weight(q, swa, sink, rows, reqs, prefix) < 0.5
    served = _attend(*args, tile_max=False)
    tiled = _attend(*args, tile_max=True)
    assert np.array_equal(_bits(served), _bits(tiled))


def test_positive_control():
    # Negate one whole query row: far beyond bf16 rounding on a diffuse softmax.
    q, *rest = _inputs(1024, 8, 4099, seed=7)
    served = _attend(q, *rest, tile_max=False)
    tiled = _attend(q.at[-1].set(-q[-1]), *rest, tile_max=True)
    changed = np.any(_bits(served) != _bits(tiled), axis=(1, 2))
    assert changed[-1]


def test_flag_defaults_off_and_is_read_at_trace():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import csa2

    assert not csa2._swa_tile_max()
    with tpu_envs.SGLANG_TPU_DSV41_CSA2_SWA_TILE_MAX.override(True):
        assert csa2._swa_tile_max()


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
