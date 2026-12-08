# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_CSA2_PADDING_DMA: CSA2's query-tile plan without padding tiles.

With the flag, the plan holds exactly the default plan's request tiles, in the
same order, and none of the synthetic padding request's tiles (the kernel zeroes
those rows by DMA); a call without request rows plans no tile (the kernel then
runs one masked padding tile). The kernel itself is checked bit for bit against
the default on TPU."""

import unittest

import jax.numpy as jnp
import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)


def _plan(starts, tokens, bq, padding_dma):
    from sglang_tpu.models.deepseek_v41.kernels.csa2.csa2 import build_query_tiles

    tiles, count = build_query_tiles(
        jnp.asarray(starts, jnp.int32), tokens, bq, padding_dma
    )
    return np.asarray(tiles)[: int(count)].tolist()


class TestCsa2PaddingPlan(CustomTestCase):
    CASES = {
        # name: (starts [B+1], tokens, bq)
        "decode 1 request, 16 slots": ([0, 6] + [6] * 15, 16, 8),
        "decode 2 requests": ([0, 6, 12] + [12] * 14, 16, 8),
        "10 requests": ([6 * i for i in range(11)] + [60] * 6, 64, 8),
        "mixed chunk + decode": ([0, 998, 1004] + [1004] * 14, 1024, 8),
        "decode rank in a mixed step": ([0, 6] + [6] * 15, 1024, 8),
        "repeated boundaries": ([0, 0, 5, 5, 13, 13], 24, 4),
        "no padding": ([0, 7, 16], 16, 8),
        "bq 1": ([0, 3, 5, 5], 8, 1),
    }

    def test_request_tiles_unchanged_padding_tiles_dropped(self):
        for name, (starts, tokens, bq) in self.CASES.items():
            with self.subTest(name):
                batch, real = len(starts) - 1, starts[-1]
                old = _plan(starts, tokens, bq, False)
                new = _plan(starts, tokens, bq, True)
                requests = [t for t in old if t[0] < batch]
                self.assertEqual(new, requests)
                self.assertTrue(all(t[0] < batch for t in new))
                covered = sum(t[2] for t in new)
                self.assertEqual(covered, real)

    def test_no_request_rows_plans_no_tile(self):
        self.assertEqual(_plan([0] * 17, 16, 8, True), [])
        self.assertEqual(_plan([0, 0], 8, 8, True), [])


if __name__ == "__main__":
    unittest.main()
