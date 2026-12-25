# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for PP wave Pallas sublane tiling helpers and PP row
prediction eligibility."""

import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.pp_scheduler import _can_predict_pp_rows
from sglang_tpu.pp_wave import _dtype_itemsize, _pp_chunk_rows, _sublane_tile_rows

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPpWavePermuteHelpers(CustomTestCase):
    def test_dtype_itemsize_and_sublane_tile_rows(self):
        self.assertEqual(_dtype_itemsize(torch.bfloat16), 2)
        self.assertEqual(_dtype_itemsize(torch.float32), 4)
        self.assertEqual(_sublane_tile_rows(2), 16)
        self.assertEqual(_sublane_tile_rows(4), 8)

    def test_pp_chunk_rows_prefers_256_and_stays_aligned(self):
        for rows in (1024, 2048, 3072, 4096):
            chunk = _pp_chunk_rows(rows, torch.bfloat16)
            self.assertEqual(chunk, 256)
            self.assertEqual(rows % chunk, 0)
            self.assertEqual(chunk % 16, 0)

        # Small power-of-two batch stays tile-aligned and divides max_rows.
        self.assertEqual(_pp_chunk_rows(32, torch.bfloat16) % 16, 0)
        self.assertEqual(32 % _pp_chunk_rows(32, torch.bfloat16), 0)

        with self.assertRaises(ValueError):
            _pp_chunk_rows(0, torch.bfloat16)

    def test_can_predict_pp_rows_gates_on_dp_and_cp(self):
        with (
            patch(
                "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                return_value=False,
            ),
            patch("sglang.srt.layers.cp.base.get_cp_strategy", return_value=None),
        ):
            self.assertTrue(_can_predict_pp_rows())

        with (
            patch(
                "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                return_value=True,
            ),
            patch("sglang.srt.layers.cp.base.get_cp_strategy", return_value=None),
        ):
            self.assertFalse(_can_predict_pp_rows())

        with (
            patch(
                "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                return_value=False,
            ),
            patch("sglang.srt.layers.cp.base.get_cp_strategy", return_value=object()),
        ):
            self.assertFalse(_can_predict_pp_rows())


if __name__ == "__main__":
    unittest.main()
