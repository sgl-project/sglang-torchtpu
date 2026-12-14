# SPDX-License-Identifier: Apache-2.0
"""Decode mHC seams on TPU7x, compiled as served (xla_allow_excess_precision=False):

- SGLANG_TPU_DSV41_MHC_SIX_ROWS at 40 rows (the T48 DSpark draft seams): the
  unpadded (logical_rows) seam returns the same bits as the 16-padded seam, for
  three chained shifted seams and three chained qa seams.

Each test also checks a positive control: a one-ulp change in one input row moves
the outputs.
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.models.deepseek_v41.kernels.mhc import shifted_post_pre_rms as kernel

register_tpu_ci(
    est_time=240,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

M, D = 4, 5120
RMS_EPS, HC_EPS, NORM_EPS, SINKHORN_ITERS = 1e-6, 1e-6, 1e-6, 20
# The served torch_tpu compile disables XLA excess precision; JAX defaults keep it.
_AS_SERVED = {"xla_allow_excess_precision": False}


def _require_tpu7x():
    if jax.default_backend() != "tpu" or "7" not in jax.devices()[0].device_kind:
        pytest.skip("TPU7x JAX backend (TPU CI)")


def _seam_inputs(tokens, qa, seed=7):
    keys = jax.random.split(jax.random.key(seed), 12)
    normal = jax.random.normal
    args = (
        (normal(keys[0], (tokens, D)) * 0.5).astype(jnp.bfloat16),
        (normal(keys[1], (tokens, M * D)) * 0.5).astype(jnp.bfloat16),
        jax.nn.sigmoid(normal(keys[2], (tokens, M))) * 2,
        jax.nn.softmax(normal(keys[3], (tokens, M, M)), axis=-1),
        kernel.pack_mix_weight(normal(keys[4], (M * (M + 2), M * D)) * 0.01),
        jnp.array([0.1, 0.2, 0.3], jnp.float32),
        normal(keys[5], (M * (M + 2),)) * 0.1,
        jax.nn.sigmoid(normal(keys[6], (tokens, M))) + HC_EPS,
        (1 + 0.1 * normal(keys[7], (D,))).astype(jnp.bfloat16),
    )
    if qa:
        args += (
            (normal(keys[8], (D, 1792)) * 8).astype(jnp.float8_e4m3fn),
            jax.random.uniform(keys[9], (1792,), minval=1e-4, maxval=1e-3),
            1 + 0.1 * normal(keys[10], (1280,)),
            1 + 0.1 * normal(keys[11], (512,)),
        )
    return args


def _seam_chain(qa, *args):
    """Three chained seams: each takes the previous value, residual and gates."""
    from sglang_tpu.models.deepseek_v41 import qa_chain_op

    y, residual, post, comb, packed, scale, base, pre, norm = args[:9]
    results = []
    for _ in range(3):
        if qa:
            outs = qa_chain_op._boundary_qa(
                y, residual, post, comb, packed, scale, base, pre, norm, *args[9:],
                RMS_EPS, HC_EPS, SINKHORN_ITERS, NORM_EPS, 1280, 1e-6,
            )  # fmt: skip
        else:
            outs = kernel._shifted_jax(
                y, residual, post, comb, packed, scale, base, pre, norm,
                RMS_EPS, HC_EPS, SINKHORN_ITERS, NORM_EPS,
            )  # fmt: skip
        residual, post, comb, y, pre = outs[:5]
        post = post.reshape(post.shape[0], M)
        results.extend(outs)
    return results


def _bits(x):
    return np.ascontiguousarray(np.asarray(x)).view(np.uint8)


def _assert_bitwise(ref, got):
    assert len(ref) == len(got)
    for a, b in zip(ref, got, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert not np.isnan(np.asarray(a, np.float32)).any()
        np.testing.assert_array_equal(_bits(a), _bits(b))


def _control(run, args):
    """One bf16 ulp on y[0, 7] must move the first residual."""
    y = args[0]
    bumped = jax.lax.bitcast_convert_type(
        jax.lax.bitcast_convert_type(y[0, 7], jnp.uint16) + jnp.uint16(1),
        jnp.bfloat16,
    )
    return jax.block_until_ready(run(y.at[0, 7].set(bumped), *args[1:]))


@pytest.mark.parametrize("qa", [False, True])
def test_six_rows_40_is_bitwise_as_served(qa, monkeypatch):
    """40 rows under MHC_SIX_ROWS_40: three chained seams run unpadded and
    return the bits of the 16-padded seams (logical outputs are 40 rows tall
    either way)."""
    _require_tpu7x()
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setenv("SGLANG_TPU_DSV41_MHC_SIX_ROWS_40", "1")
    args = _seam_inputs(40, qa, seed=31)
    outs = {}
    for six in (True, False):
        with tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(six):
            assert kernel.six_rows_mode(40, "shifted") is six
            run = jax.jit(lambda *a: _seam_chain(qa, *a), compiler_options=_AS_SERVED)
            outs[six] = jax.block_until_ready(run(*args))
            if six:
                control = _control(run, args)
    _assert_bitwise(outs[False], outs[True])
    assert not np.array_equal(_bits(control[0]), _bits(outs[True][0]))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
