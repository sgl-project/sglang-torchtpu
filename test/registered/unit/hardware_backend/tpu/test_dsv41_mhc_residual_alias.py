# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_MHC_RESIDUAL_ALIAS: the V4.1 mHC kernel's public entry aliases
the incoming residual (input 1) onto the updated residual (output 0) at decode
shapes only; off, or above VMEM_SEAM_MAX_ROWS, the call is unchanged."""

import sys

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41.kernels.mhc import shifted_post_pre_rms as mhc


class _Capture:
    """Stands in for pl.pallas_call: records the aliases, returns zeros."""

    def __init__(self):
        self.aliases = []

    def __call__(self, kernel, *, out_shape, **kwargs):
        self.aliases.append(kwargs.get("input_output_aliases", {}))

        def run(*operands):
            return jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), out_shape)

        return run


def _inputs(t):
    m, d = 4, 5120
    f32, bf16 = jnp.float32, jnp.bfloat16
    return dict(
        x=jnp.zeros((t, d), bf16),
        flat=jnp.zeros((t, m * d), bf16),
        post=jnp.zeros((t, m, 1), f32),
        comb=jnp.zeros((t, m, m), f32),
        weight=jnp.zeros((m * d, 128), bf16),
        scale=jnp.zeros((3,), f32),
        base=jnp.zeros((m * (m + 2),), f32),
        pre=jnp.zeros((t, m), f32),
    )


def _mix_call_aliases(monkeypatch, t, flag, **kwargs):
    cap = _Capture()
    monkeypatch.setattr(mhc.pl, "pallas_call", cap)
    monkeypatch.setattr(
        mhc.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(chip_version=pltpu.ChipVersion.TPU_7X),
    )
    with tpu_envs.SGLANG_TPU_DSV41_MHC_RESIDUAL_ALIAS.override(flag):
        # A fresh jit per call: the flag is read at trace time.
        jax.jit(lambda kw: mhc.shifted_post_pre_rms(**kw, **kwargs))(_inputs(t))
    return cap.aliases[0]  # the mix kernel is the entry's first call


@pytest.mark.parametrize("t", [16, 32, 64])
def test_decode_rows_alias_the_incoming_residual(monkeypatch, t):
    assert _mix_call_aliases(monkeypatch, t, False) == {}
    assert _mix_call_aliases(monkeypatch, t, True) == {1: 0}


def test_six_logical_rows_with_vmem_seam_inputs_alias(monkeypatch):
    aliases = _mix_call_aliases(
        monkeypatch, 6, True, logical_rows=6, unpinned_seam_inputs=True
    )
    assert aliases == {1: 0}


@pytest.mark.parametrize("t", [128, 2048])
def test_prefill_rows_stay_unaliased(monkeypatch, t):
    assert _mix_call_aliases(monkeypatch, t, True) == {}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
