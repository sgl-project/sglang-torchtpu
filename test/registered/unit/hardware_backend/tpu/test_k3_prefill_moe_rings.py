"""K3 fused prefill MoE layouts behind its kernel knobs: the half rings'
regions and hops (prefill_moe.fused._half_regions, _half_hops,
KernelConfig.prefill_moe_half_ring) cover each (row, column) of a rank's
partials once per direction at every window, and the compact code's rolled
accumulator clear (_clear, KernelConfig.prefill_moe_compact_code) zeroes
the whole buffer in Pallas TPU interpret mode."""

import unittest

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

# Needs jax, which the CPU runners do not install; the TPU unit stage's time
# budget is spent, so test_k3_programs_nightly.py runs it in the TPU nightly.
register_tpu_ci(
    est_time=30,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)

# (window, ring rows and columns a rank), as fused._routed_experts sizes them.
WINDOWS = (
    (512, 16, 1792),
    (1024, 32, 1792),
    (2048, 64, 1792),
    (4096, 128, 1792),
    (8192, 256, 896),
)


def _cover(regions, rows, columns):
    hits = np.zeros((rows, columns), np.int32)
    for begin, size, column, width in regions:
        hits[begin : begin + size, column : column + width] += 1
    return hits


class TestRingLayouts(CustomTestCase):
    def test_half_rings(self):
        from sglang_tpu.k3_programs.kimi_k3.kernels.prefill_moe import fused

        for window, rows, columns in WINDOWS:
            with self.subTest(window=window):
                regions = fused._half_regions(rows, columns)
                self.assertEqual(len(regions), 6)
                # Stream 2 f + d: cycle family f, direction d; each direction's
                # three families split the columns.
                for direction in (0, 1):
                    hits = _cover(regions[direction::2], rows, columns)
                    np.testing.assert_array_equal(hits, 1)
        # Each owner's 31 peers: 15 ahead on one direction, 16 behind on the other.
        for family in range(3):
            hops = fused._half_hops(2 * family), fused._half_hops(2 * family + 1)
            self.assertEqual(hops, (15, 16))


class TestCompactClear(CustomTestCase):
    def test_clear(self):
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.k3_programs.kimi_k3.kernels.prefill_moe import fused

        def kernel(x_ref, o_ref):
            o_ref[...] = x_ref[...]
            fused._clear(o_ref, 128)

        # The FP32 sums buffer: (window, 2, packed half).
        for shape in ((512, 2, 896), (2048, 2, 896)):
            with self.subTest(shape=shape):
                x = jnp.ones(shape, jnp.float32)
                out = pl.pallas_call(
                    kernel,
                    out_shape=x,
                    interpret=pltpu.InterpretParams(),
                )(x)
                np.testing.assert_array_equal(np.asarray(out), 0)


if __name__ == "__main__":
    unittest.main()
