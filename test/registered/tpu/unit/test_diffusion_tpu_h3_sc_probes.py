# SPDX-License-Identifier: Apache-2.0
"""Host-CPU unit tests for MiniMax-H3 TPU7x SparseCore probe invariants."""

from __future__ import annotations

import importlib.util
import os
import unittest

import numpy as np

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)
_PROBE_PATH = os.path.join(
    _REPO_ROOT, "benchmark", "tpu", "diffusion", "minimax_h3_sc_probes.py"
)


def _load_probe_module():
    spec = importlib.util.spec_from_file_location("minimax_h3_sc_probes", _PROBE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestMinimaxH3ScProbes(unittest.TestCase):
    def test_xor_4c_wave_schedule_is_collision_free_and_xy_balanced(self):
        probes = _load_probe_module()
        phys = (0, 1, 4, 5, 6, 7, 2, 3)
        table = probes.XOR_PEERS_4C
        self.assertEqual(len(table), 8)
        for rank, row in enumerate(table):
            self.assertEqual(len(row), 7)
            self.assertNotIn(rank, row)
            self.assertEqual(len(set(row)), 7)
        for wave in range(7):
            dsts = [table[r][wave] for r in range(8)]
            self.assertEqual(len(set(dsts)), 8, f"wave {wave} destination collision")
            x_hops = y_hops = d2d = 0
            for r in range(8):
                p0, p1 = phys[r], phys[dsts[r]]
                dx = ((p0 >> 1) & 1) ^ ((p1 >> 1) & 1)
                dy = ((p0 >> 2) & 1) ^ ((p1 >> 2) & 1)
                d2d += int(dx == 0 and dy == 0)
                x_hops += dx
                y_hops += dy
            if wave == 0:
                self.assertEqual((d2d, x_hops, y_hops), (8, 0, 0))
            elif wave <= 4:
                self.assertEqual((d2d, x_hops, y_hops), (0, 4, 4))
            else:
                self.assertEqual((d2d, x_hops, y_hops), (0, 8, 8))

    def test_xor_2c_wave_schedule_d2d_first(self):
        probes = _load_probe_module()
        table = probes.XOR_PEERS_2C
        self.assertEqual(len(table), 4)
        for rank, row in enumerate(table):
            self.assertEqual(row[0], rank ^ 1)
            self.assertEqual(set(row) | {rank}, {0, 1, 2, 3})

    def test_required_compiler_options_match_ghostfish_mpmd_requirements(self):
        probes = _load_probe_module()
        opts = probes.REQUIRED_COMPILER_OPTIONS
        self.assertEqual(opts["xla_mosaic_unsafe_allow_multicore_remote_dma"], "true")
        self.assertEqual(opts["xla_tpu_use_tc_device_shape_on_sc"], "true")
        self.assertEqual(opts["xla_tpu_enable_concurrent_sparse_core_offloading"], "true")

    def test_pow2_scale_from_amax_bounds_into_fp8_range(self):
        # Verify exact bit-twiddle power-of-two scaling formula on NumPy values.
        for amax in (0.0, 1e-4, 1.0, 448.0, 449.0, 1024.0, 10000.0):
            ratio = np.float32(max(amax / 448.0, 2.0**-120))
            bits = int(ratio.view(np.int32))
            exp_bits = (bits + 0x007FFFFF) & 0x7F800000
            scale = float(np.int32(exp_bits).view(np.float32))
            inv_scale = float(np.int32((254 << 23) - exp_bits).view(np.float32))
            if amax == 0.0:
                scale, inv_scale = 1.0, 1.0
            self.assertAlmostEqual(scale * inv_scale, 1.0, places=6)
            self.assertLessEqual(amax * inv_scale, 448.0 + 1e-3)


if __name__ == "__main__":
    unittest.main()
