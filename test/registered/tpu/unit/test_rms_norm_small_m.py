# SPDX-License-Identifier: Apache-2.0
"""The one-op small-rows RMSNorm must compute RMSNorm.forward_native's math: the
residual sum rounded to the input dtype, the norm in f32, then the weight multiply
in f32 (or, with cast_x_before_out_mul, after the cast) and the cast."""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

assert "jax" not in sys.modules
os.environ["JAX_PLATFORMS"] = "tpu"

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.kernels.rms_norm_small_m import rms_norm_small_m

EPS = 1e-6


def _native(x, w, r=None, cast_first=False):
    """RMSNorm.forward_native in jnp, as XLA runs it."""
    x32 = x.astype(jnp.float32)
    if r is not None:
        x32 = x32 + r.astype(jnp.float32)
        r = x32.astype(x.dtype)
    x32 = x32 * jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + EPS)
    if cast_first:
        y = w * x32.astype(x.dtype)
    else:
        y = (x32 * w.astype(jnp.float32)).astype(x.dtype)
    return y if r is None else (y, r)


def _ulps(got, want):
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    ulp = 2.0 ** (np.floor(np.log2(np.maximum(np.abs(want), 1e-30))) - 7)
    return np.abs(got - want) / ulp


class TestRmsNormSmallM(CustomTestCase):
    def test_matches_forward_native(self):
        rng = np.random.default_rng(0)
        for rows, hidden in ((1, 512), (3, 2048), (64, 6144)):
            x = jnp.asarray(rng.standard_normal((rows, hidden)) * 3, jnp.bfloat16)
            r = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
            w = jnp.asarray(1 + 0.1 * rng.standard_normal(hidden), jnp.bfloat16)
            for cast_first in (False, True):
                kw = dict(eps=EPS, cast_x_before_out_mul=cast_first)
                got = jax.jit(lambda x, w: rms_norm_small_m(x, w, **kw))(x, w)
                want = jax.jit(lambda x, w: _native(x, w, cast_first=cast_first))(x, w)
                # Only the variance reduction order differs: at most one bf16 step.
                self.assertLessEqual(float(_ulps(got, want).max()), 1.0)
                got, got_r = jax.jit(lambda x, r, w: rms_norm_small_m(x, w, r, **kw))(
                    x, r, w
                )
                want, want_r = jax.jit(
                    lambda x, r, w: _native(x, w, r, cast_first=cast_first)
                )(x, r, w)
                np.testing.assert_array_equal(np.asarray(got_r), np.asarray(want_r))
                self.assertLessEqual(float(_ulps(got, want).max()), 1.0)


if __name__ == "__main__":
    unittest.main()
