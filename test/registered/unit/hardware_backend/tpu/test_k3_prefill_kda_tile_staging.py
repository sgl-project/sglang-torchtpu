"""K3 prefill KDA tile with its large values staged in VMEM
(KernelConfig.prefill_kda_tile_staging) against the unstaged tile
(prefill_megakernel.make_kda_tiled), in Pallas TPU interpret mode with race
detection: full tiles, a partial last tile, a partial first tile followed by
an empty one, and an empty window. The carried conv history matches bit for
bit and padding rows stay zero; the output and the delta-rule state match to
FP32 rounding, since the CPU interpreter compiles the shared chunk math
separately in each kernel body (check kda compares the fused layer bit for
bit on the TPU)."""

import dataclasses
import unittest
from unittest import mock

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

# Needs jax, which the CPU runners do not install; the TPU unit stage's time
# budget is spent, so test_k3_programs_nightly.py runs it in the TPU nightly.
register_tpu_ci(
    est_time=60,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)

HIDDEN, TOKENS = 512, 384


def _inputs():
    import jax.numpy as jnp

    rng = np.random.default_rng(0)

    def draw(shape, dtype, scale, offset=0.0):
        value = offset + scale * rng.standard_normal(shape)
        return jnp.asarray(value, jnp.float32).astype(dtype)

    bf16, f32 = jnp.bfloat16, jnp.float32
    return (
        draw((TOKENS, HIDDEN), bf16, 1.0),
        draw((HIDDEN, 128), bf16, HIDDEN**-0.5),
        draw((128, 384), bf16, 128**-0.5),
        draw((HIDDEN, 1664), bf16, HIDDEN**-0.5),
        draw((4, 3, 3, 128), f32, 0.5),
        draw((3, 1), f32, 0.5),
        draw((3, 128), f32, 0.5),
        draw((8, 128), f32, 0.1, 1.0),
        draw((3, 128, 128), f32, 0.1),
        draw((3, 3, 3, 128), bf16, 0.5),
    )


def _run(config, inputs, length):
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.k3_programs.kimi_k3.kernels import prefill_megakernel as k

    run = k.make_kda_tiled(
        seq_len=TOKENS,
        tile=128,
        interpret=pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True
        ),
    )
    with mock.patch.object(k, "_config", lambda: config):
        out = run(*inputs, jnp.asarray([length], jnp.int32))
    races = interpret_pallas_call.races
    assert races is not None and not races.races_found, "interpret mode found a race"
    return [np.asarray(x, np.float32) for x in out]


class TestKdaTileStaging(CustomTestCase):
    def test_staged_tile(self):
        from sglang_tpu.k3_programs.kimi_k3.config import KernelConfig

        base = KernelConfig()
        staged = dataclasses.replace(base, prefill_kda_tile_staging=True)
        inputs = _inputs()
        for length in (384, 300, 100, 0):
            with self.subTest(length=length):
                want = _run(base, inputs, length)
                got = _run(staged, inputs, length)
                np.testing.assert_array_equal(got[2], want[2], "conv history")
                np.testing.assert_array_equal(got[0][length:], 0, "padding rows")
                for name, a, b in (
                    ("output", got[0], want[0]),
                    ("state", got[1], want[1]),
                ):
                    distance = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)
                    self.assertLess(distance, 1e-4, name)


if __name__ == "__main__":
    unittest.main()
