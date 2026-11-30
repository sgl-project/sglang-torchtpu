"""K3 prefill MLA flash kernel (prefill_megakernel.mla_flash_prefill_packed):
deeper key/value prefetch (KernelConfig.mla_flash_prefetch) and one query tile
for a short window (mla_flash_whole_window) give the same bits as double
buffering with 256-row query tiles, in Pallas TPU interpret mode."""

import dataclasses
import unittest
from unittest import mock

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

# Needs jax, which the CPU runners do not install; the TPU unit stage's time
# budget is spent, so test_k3_programs_nightly.py runs it in the TPU nightly.
register_tpu_ci(
    est_time=240,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)


def _run(config, *, tokens, prefix, capacity, seed):
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.k3_programs.kimi_k3.kernels import prefill_megakernel as k

    rng = np.random.default_rng(seed)

    def bf16(*shape, scale=1.0):
        return jnp.asarray(rng.normal(0, scale, shape), jnp.bfloat16)

    query = bf16(3, tokens, 256, scale=0.3)
    key, value = bf16(3, tokens, 256), bf16(3, tokens, 128)
    arena = (bf16(1, 3, capacity, 256), bf16(1, 3, 128, capacity))
    # One sequence over the whole window on a ``prefix``-token cached prefix
    # (offsets | lengths | checkpoints | bases | cached).
    segments = jnp.asarray([0, tokens, 0, 0, prefix], jnp.int32)
    original = k.pl.pallas_call

    def interpret(*args, **kwargs):
        # DMAs land at their waits, so a tile overwritten before it is read
        # would show; races between them are reported too.
        kwargs["interpret"] = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True
        )
        return original(*args, **kwargs)

    with (
        mock.patch.object(k, "_config", lambda: config),
        mock.patch.object(k.pl, "pallas_call", interpret),
    ):
        out = k.mla_flash_prefill_packed(
            query,
            key,
            value,
            jnp.asarray([tokens], jnp.int32),
            segments,
            count=1,
            tile=256,
            arena=arena,
        )
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call

    races = interpret_pallas_call.races
    assert races is not None and not races.races_found, "interpret mode found a race"
    return np.asarray(out).view(np.uint16)


class TestFlashPrefetch(CustomTestCase):
    def test_same_bits(self):
        from sglang_tpu.k3_programs.kimi_k3.config import KernelConfig

        base = KernelConfig()
        deep = dataclasses.replace(base, mla_flash_prefetch=5)
        whole = dataclasses.replace(deep, mla_flash_whole_window=True)
        # 512 and 1024 windows stream the prefix in 512-key tiles; 2048 in
        # 2048-key tiles. The first prefix ends inside a tile (a masked edge).
        for tokens, prefix, capacity in (
            (512, 5000, 8192),
            (1024, 3584, 4096),
            (2048, 6144, 8192),
        ):
            with self.subTest(tokens=tokens):
                args = dict(
                    tokens=tokens, prefix=prefix, capacity=capacity, seed=tokens
                )
                want = _run(base, **args)
                np.testing.assert_array_equal(_run(deep, **args), want)
                if tokens < base.mla_flash_qtile:
                    np.testing.assert_array_equal(_run(whole, **args), want)

    def test_config_bounds(self):
        from sglang_tpu.k3_programs.kimi_k3.config import KernelConfig

        with self.assertRaises(ValueError):
            KernelConfig(mla_flash_prefetch=0)


if __name__ == "__main__":
    unittest.main()
