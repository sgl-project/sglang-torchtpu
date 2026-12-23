# SPDX-License-Identifier: Apache-2.0
"""The debug top-k overlap statistics (sglang_tpu/dsa_topk_overlap_debug.py)
against a set-based count: valid picks per row, then per block of 16 .. 2048 rows
the mean / min / max union of its picks and the mean / max count of 128-key pages
they touch; -1 entries count nowhere."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=20, suite="stage-a-test-tpu-unit", chips=1)

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.dsa_topk_overlap_debug import BLOCKS, PAGE, overlap_stats_jax


class TestTopkOverlapStats(CustomTestCase):
    def test_union_sizes(self):
        rng = np.random.default_rng(0)
        num_rows, topk, positions = 2048, 64, 4096
        rows = np.stack(
            [rng.choice(positions, topk, replace=False) for _ in range(num_rows)]
        ).astype(np.int32)
        rows[:, 48:] = -1
        rows[16:32] = rows[16]  # one 16-row block of identical rows
        got = jax.jit(lambda r: overlap_stats_jax(r, positions))(jnp.asarray(rows))
        want = [48]
        for block in BLOCKS:
            sets = [
                set(rows[b * block : (b + 1) * block].ravel()) - {-1}
                for b in range(num_rows // block)
            ]
            unions = [len(s) for s in sets]
            pages = [len({p // PAGE for p in s}) for s in sets]
            want += [sum(unions) // len(unions), min(unions), max(unions)]
            want += [sum(pages) // len(pages), max(pages)]
        self.assertEqual(np.asarray(got).tolist(), want)
        self.assertEqual(want[2], 48)


if __name__ == "__main__":
    unittest.main()
