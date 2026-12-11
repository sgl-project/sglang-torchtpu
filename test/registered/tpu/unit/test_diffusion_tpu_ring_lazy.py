# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image 2.1's lazy-offset ring steps (``tpu_splash_attn._flash_attention_ring_lazy``)
in Pallas interpret mode on the host CPU, against float64 attention.

Each case runs the production pair: a prefix step over this rank's heads of a
replicated head stack, then the target step resumed from its carry, and checks
the bf16 output over [real prefix keys | real target keys]. Keys past the real
counts hold NaN, so a key that leaks into the softmax fails the case.
"""

import os
import types
import unittest
from unittest.mock import patch

# Host-CPU tests: in the TPU image JAX would otherwise select the TPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.multimodal_gen import tpu_splash_attn as tsa

register_tpu_ci(est_time=120, suite="stage-a-test-tpu-unit", chips=1)

_PALLAS_CALL = pl.pallas_call
_HEADS, _RANK, _SCALE = 4, 1, 128**-0.5


def _interpret_call(*args, **kwargs):
    return _PALLAS_CALL(*args, interpret=True, **kwargs)


def _inputs(seq, prefix, target_kv, *, seed, key_ramp=None, prefix_ramp=None):
    """q ``[1, H, seq, 128]``, a two-rank prefix stack ``[2, H, prefix, 128]``
    and target k/v ``[1, H, target_kv, 128]``, float32 holding bf16 values.

    q and k take per-dim gains in [0.5, 6.5], the spread of the model's
    QK-norm weights; ``key_ramp`` (``prefix_ramp``) scales the target (prefix)
    keys from its first to its second value along the sequence, so later keys
    dominate.
    """
    rng = np.random.default_rng(seed)
    gain = np.exp(rng.uniform(np.log(0.5), np.log(6.5), (2, 128)))
    q = rng.standard_normal((1, _HEADS, seq, 128)) * gain[0]
    kp = rng.standard_normal((2, _HEADS, prefix, 128)) * gain[1]
    vp = rng.standard_normal((2, _HEADS, prefix, 128))
    k = rng.standard_normal((1, _HEADS, target_kv, 128)) * gain[1]
    v = rng.standard_normal((1, _HEADS, target_kv, 128))
    if key_ramp is not None:
        k = k * np.linspace(*key_ramp, target_kv)[:, None]
    if prefix_ramp is not None:
        kp = kp * np.linspace(*prefix_ramp, prefix)[:, None]
    bf16 = lambda a: np.asarray(jnp.asarray(a, jnp.bfloat16), np.float32)  # noqa: E731
    return tuple(map(bf16, (q, kp, vp, k, v)))


def _reference(q, kp, vp, k, v, prefix_real, target_real):
    keys = np.concatenate((kp[_RANK, :, :prefix_real], k[0, :, :target_real]), 1)
    values = np.concatenate((vp[_RANK, :, :prefix_real], v[0, :, :target_real]), 1)
    scores = np.einsum("hsd,htd->hst", q[0].astype(np.float64), keys) * _SCALE
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    return np.einsum("hst,htd->hsd", probs, values)[None]


def _pair(ring_step, q, kp, vp, k, v, prefix_real, target_real):
    """bf16 output of the prefix step then the resumed target step."""
    as_bf16 = lambda a: jnp.asarray(a, jnp.bfloat16)  # noqa: E731
    q, kp, vp, k, v = map(as_bf16, (q, kp, vp, k, v))
    prefix_info = jnp.array([_RANK * _HEADS, prefix_real], jnp.int32)
    target_info = jnp.array([0, target_real], jnp.int32)
    with jax.default_device(jax.devices("cpu")[0]):
        out, lse = ring_step(q, kp, vp, prefix_info, None, None, _SCALE)
        out, _ = ring_step(q, k, v, target_info, out, lse, _SCALE)
    return np.asarray(out.astype(jnp.bfloat16).astype(jnp.float32))


class TestLazyRingSteps(CustomTestCase):
    def setUp(self):
        tpu_info = types.SimpleNamespace(vmem_capacity_bytes=64 << 20)
        for target in (
            patch.object(pl, "pallas_call", _interpret_call),
            patch.object(pltpu, "get_tpu_info", lambda: tpu_info),
        ):
            target.start()
            self.addCleanup(target.stop)

    def _check(
        self,
        *,
        seq,
        prefix,
        prefix_real,
        target_kv,
        target_real,
        rtol=4e-3,
        nan_padding=True,
        **kw,
    ):
        """The lazy pair's error against float64 is within ``rtol * |ref| +
        rtol * max|ref|`` and at most 1.5x the running-max pair's (plus a bf16
        rounding step), so a lazier but sloppier softmax fails."""
        q, kp, vp, k, v = _inputs(seq, prefix, target_kv, seed=seq + prefix, **kw)
        if nan_padding:
            kp[:, :, prefix_real:] = vp[:, :, prefix_real:] = np.nan
            k[:, :, target_real:] = v[:, :, target_real:] = np.nan
        args = (q, kp, vp, k, v, prefix_real, target_real)
        want = _reference(*args)
        got = _pair(tsa._flash_attention_ring_lazy, *args)
        running_max = _pair(tsa._flash_attention_ring, *args)
        self.assertFalse(np.isnan(got).any())
        peak = np.abs(want).max()
        err, ring_err = np.abs(got - want), np.abs(running_max - want)
        outside = err > rtol * np.abs(want) + rtol * peak
        self.assertEqual(int(outside.sum()), 0, f"max error {err.max():.3e}")
        self.assertLessEqual(err.max(), 1.5 * ring_err.max() + 2**-8 * peak)
        return err.max() / peak

    def test_prompt_prefix_and_static_target_tail(self):
        # 512 prefix keys: the prefix kernel's carry resumes the target step;
        # target 2048 + 256 keys, all real (the static edge tile).
        self._check(
            seq=2304, prefix=512, prefix_real=300, target_kv=2304, target_real=2304
        )

    def test_lazy_prefix_and_padded_target_edge_block(self):
        # 1024 prefix keys; 4 padding keys past the target's real count in
        # its last block (the static edge tile).
        self._check(
            seq=2304, prefix=1024, prefix_real=700, target_kv=2304, target_real=2300
        )

    def test_finite_padding_keys_are_masked(self):
        # Finite keys past the real counts (NaN ones would also send a
        # column to the exact redo, which masks them itself).
        self._check(
            seq=2304,
            prefix=1024,
            prefix_real=700,
            target_kv=2304,
            target_real=2300,
            nan_padding=False,
        )

    def test_long_ragged_target_block_in_sub_chunks(self):
        # A last block of 768 keys (past the edge tile's 512): rolled
        # sub-chunks over its 762 real keys.
        self._check(
            seq=2816, prefix=512, prefix_real=300, target_kv=2816, target_real=2810
        )

    def test_image_prefix_over_three_kv_blocks(self):
        # An edit's text + condition-image prefix (4608 keys).
        self._check(
            seq=1152, prefix=4608, prefix_real=4500, target_kv=1152, target_real=1152
        )

    def test_every_fast_block_redone_exactly(self):
        # Any positive chunk sum overflows: the prefix kernel redoes every
        # column, every fast block or sub-chunk of the target step is redone
        # by the exact step and the query block stays exact.
        with (
            patch.object(tsa, "_LIVE_LENGTH_SUM_LIMIT", 0.0),
            patch.object(tsa, "_RING_LAZY_PREFIX_SUM_LIMIT", 0.0),
        ):
            self._check(
                seq=2304, prefix=1024, prefix_real=700, target_kv=2304, target_real=2300
            )

    def test_growing_prefix_logits_overflow_its_offset(self):
        # Prefix keys growing 1x -> 8x: later keys pass the first 128 keys'
        # max by more than the offset's headroom, so the prefix kernel takes
        # its exact running-max loop.
        q, kp, _, _, _ = _inputs(
            2304, 1024, 2304, seed=2304 + 1024, prefix_ramp=(1.0, 8.0)
        )
        scores = np.einsum("hsd,htd->hst", q[0], kp[_RANK, :, :700]) * (
            _SCALE * np.log2(np.e)
        )
        offset = scores[:, :, :128].max(-1) + tsa._RING_LAZY_PREFIX_HEADROOM
        # The case reaches the redo (some column's sum passes the limit).
        self.assertGreater((scores.max(-1) - offset).max(), 100)
        self._check(
            seq=2304,
            prefix=1024,
            prefix_real=700,
            target_kv=2304,
            target_real=2300,
            rtol=1e-2,
            prefix_ramp=(1.0, 8.0),
        )

    def test_growing_logits_overflow_the_offset(self):
        # Target keys growing 1x -> 8x along the sequence: later blocks
        # overflow the offset set by earlier ones and take the redo path.
        self._check(
            seq=2304,
            prefix=1024,
            prefix_real=700,
            target_kv=2304,
            target_real=2300,
            rtol=1e-2,
            key_ramp=(1.0, 8.0),
        )


if __name__ == "__main__":
    unittest.main()
