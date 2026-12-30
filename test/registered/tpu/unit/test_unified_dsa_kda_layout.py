# SPDX-License-Identifier: Apache-2.0
"""KDA state placement in shared DSA pages: every head gets its own page row,
and a state written through the pool reads back unchanged."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.unified_dsa_kda_pool import (
    TpuUnifiedKDAStatePool,
    build_unit_layout,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# GLM-5.3-Flash at TP8: 11 DSA layers, 34 KDA layers, 8 heads of 128 x 128.
DSA, KDA, HEADS, D, CONV_DIM, KM1 = 11, 34, 8, 128, 3072, 3
NOPE_PAGE = (128, 4, 128)
INDEX_PAGE = (8, 4, 256)


def _layout(num_kda=KDA):
    return build_unit_layout(
        num_dsa_buffers=DSA,
        num_kda_layers=num_kda,
        heads=HEADS,
        head_state_bytes=D * D * 4,
        conv_layer_bytes=KM1 * CONV_DIM * 4,
        nope_page_bytes=128 * 4 * 128,
        index_page_bytes=8 * 4 * 256,
    )


def _pool(layout, num_pages):
    pool = TpuUnifiedKDAStatePool.__new__(TpuUnifiedKDAStatePool)
    pool.layout = layout
    pool.dsa_pool = SimpleNamespace(
        nope_buffer=[
            torch.zeros(num_pages, *NOPE_PAGE, dtype=torch.uint8) for _ in range(DSA)
        ],
        index_key_buffer=[
            torch.zeros(num_pages, *INDEX_PAGE, dtype=torch.uint8) for _ in range(DSA)
        ],
    )
    pool._rec_shape = (HEADS, D, D)
    pool._conv_shape = (KM1, 1, CONV_DIM)
    return pool


class TestUnifiedDsaKdaLayout(unittest.TestCase):
    def test_every_head_has_its_own_position(self):
        for num_kda in (KDA, 33, 12, 1):
            layout = _layout(num_kda)
            seen = set()
            for groups in layout.placement:
                heads = []
                for buf, cols, hs in groups:
                    for col in cols:
                        self.assertLess(col, layout.units_per_slot)
                        self.assertNotIn((buf, col), seen)
                        seen.add((buf, col))
                    heads += hs
                self.assertEqual(sorted(heads), list(range(HEADS)))
            self.assertEqual(len(seen), num_kda * HEADS)
        self.assertEqual(_layout().units_per_slot, 25)

    def test_rejects_state_larger_than_a_page(self):
        with self.assertRaises(ValueError):
            build_unit_layout(
                num_dsa_buffers=DSA,
                num_kda_layers=KDA,
                heads=HEADS,
                head_state_bytes=D * D * 8,
                conv_layer_bytes=KM1 * CONV_DIM * 4,
                nope_page_bytes=128 * 4 * 128,
                index_page_bytes=8 * 4 * 256,
            )

    def test_state_round_trip(self):
        layout = _layout()
        batch, num_pages = 3, 1 + 3 * layout.units_per_slot
        pool = _pool(layout, num_pages)
        units = (torch.randperm(num_pages - 1) + 1).reshape(batch, -1)
        written = {}
        for layer in range(KDA):
            conv = torch.randn(batch, KM1, 1, CONV_DIM)
            rec = torch.randn(batch, HEADS, D, D)
            pool.scatter_layer_state(layer, units, conv, rec)
            written[layer] = (conv, rec)
        for layer, (conv, rec) in written.items():
            got_conv, got_rec = pool.gather_layer_state(layer, units)
            torch.testing.assert_close(got_conv, conv, rtol=0, atol=0)
            torch.testing.assert_close(got_rec, rec, rtol=0, atol=0)

    def test_hole_rows_are_skipped(self):
        layout = _layout()
        num_pages = 1 + 2 * layout.units_per_slot
        pool = _pool(layout, num_pages)
        units = torch.arange(1, num_pages).reshape(2, -1)
        conv = torch.randn(2, KM1, 1, CONV_DIM)
        rec = torch.randn(2, HEADS, D, D)
        pool.scatter_layer_state(0, units, conv, rec)
        holes = torch.cat((torch.full_like(units[:1], -1), units[1:]))
        pool.scatter_layer_state(0, holes, conv.neg(), rec.neg())
        got_conv, got_rec = pool.gather_layer_state(0, units)
        torch.testing.assert_close(got_conv[0], conv[0], rtol=0, atol=0)
        torch.testing.assert_close(got_rec[0], rec[0], rtol=0, atol=0)
        torch.testing.assert_close(got_rec[1], rec[1].neg(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
