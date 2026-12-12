# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_SCTOPK_ROW_GROUPS: sparsecore_topk ranks a few long rows apart
(partitioned, at the narrowest long-row bucket holding them, else the full
width) and the rest at the widest single-subcore slice.
The SparseCore kernel is replaced by an exact reference top-k (CPU cannot run
it), so this checks the grouping, merge and branch choice: every row gets the
reference set, whichever branch runs. Kernel set-equality between partition
factors is checked on TPU."""

import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _reference(
    scores,
    k,
    row_lengths,
    *,
    p=1,
    write_empty=True,
    return_scores=False,
    width=None,
    **_,
):
    del p, write_empty
    if width is not None:
        scores = scores[:, :width]  # the kernel's in-place read of each prefix
    n = scores.shape[1]
    s = (
        scores
        if scores.dtype == jnp.float32
        else jax.lax.bitcast_convert_type(scores, jnp.float32)
    )
    masked = jnp.where(jnp.arange(n)[None, :] < row_lengths[:, None], s, -jnp.inf)
    values, ids = jax.lax.top_k(masked, k)
    ids = jnp.where(values > -jnp.inf, ids, -1)
    if return_scores:
        return ids, jax.lax.bitcast_convert_type(values, jnp.int32)
    return ids


def _sets(ids):
    return [frozenset(int(x) for x in row if x >= 0) for row in np.asarray(ids)]


class TestRowGroups(CustomTestCase):
    def _run(self, lengths, cap, n=131072, k=2048, long_rows=True):
        from sglang_tpu.dsv4 import sparsecore_topk as m
        from sglang_tpu.envs import envs as tpu_envs

        rng = np.random.default_rng(len(lengths) + cap)
        scores = jnp.asarray(rng.standard_normal((len(lengths), n)), jnp.float32)
        lengths = jnp.asarray(lengths, jnp.int32)
        calls = []

        def spy(scores, k, row_lengths, **kw):
            # lax.switch traces every branch: record only the executed calls.
            # (rows, scanned width): a narrower bucket reads the rows in place.
            shape = (scores.shape[0], kw.get("width") or scores.shape[1])
            p = kw.get("p", 1)
            jax.debug.callback(lambda: calls.append((shape, p)))
            return _reference(scores, k, row_lengths, **kw)

        jax.clear_caches()
        with (
            tpu_envs.SGLANG_TPU_SCTOPK_ROW_GROUPS.override(0),
            tpu_envs.SGLANG_TPU_SCTOPK_SHORT_ROWS.override(True),
            tpu_envs.SGLANG_TPU_SCTOPK_LONG_ROWS.override(long_rows),
            mock.patch.object(m, "_sc_topk_direct", _reference),
        ):
            baseline = np.asarray(m.sparsecore_topk(scores, k, lengths))
        jax.clear_caches()
        with (
            tpu_envs.SGLANG_TPU_SCTOPK_ROW_GROUPS.override(cap),
            tpu_envs.SGLANG_TPU_SCTOPK_SHORT_ROWS.override(True),
            tpu_envs.SGLANG_TPU_SCTOPK_LONG_ROWS.override(long_rows),
            mock.patch.object(m, "_sc_topk_direct", spy),
        ):
            got = (
                m.sparsecore_topk.__wrapped__(scores, k, lengths)
                if hasattr(m.sparsecore_topk, "__wrapped__")
                else m.sparsecore_topk(scores, k, lengths)
            )
        want = _reference(scores, k, lengths)
        jax.effects_barrier()
        self.assertEqual(_sets(got), _sets(want))
        # Rows keep their exact output (order and padding), as with the flag off.
        np.testing.assert_array_equal(np.asarray(got), baseline)
        return calls

    def test_one_deep_request_goes_grouped(self):
        lengths = [120000] * 6 + [9000] * 30 + [16000] * 60
        calls = self._run(lengths, cap=8)
        # Executed: short rows at the slice width + the long window, full width.
        self.assertEqual({c[0] for c in calls}, {(96, 32768), (8, 131072)})

    def test_no_long_rows_and_overflow_keep_their_branches(self):
        calls = self._run([9000] * 64, cap=8)
        self.assertEqual({c[0] for c in calls}, {(64, 12288)})  # short bucket only
        calls = self._run([120000] * 12 + [9000] * 52, cap=8)  # 12 long > cap
        self.assertEqual({c[0] for c in calls}, {(64, 131072)})  # full width only
        calls = self._run([120000] * 12 + [9000] * 52, cap=16)  # two adjacent deep
        self.assertEqual({c[0] for c in calls}, {(64, 32768), (16, 131072)})
        # Long rows spread past the window keep the full width.
        calls = self._run([120000] * 6 + [9000] * 52 + [120000] * 6, cap=16)
        self.assertEqual({c[0] for c in calls}, {(64, 131072)})
        self._run([9000] * 58 + [120000] * 6, cap=8)  # window clamped at the end
        self._run([33000, 32768, 32769] + [5] * 61, cap=4)  # boundary lengths

    def test_window_scans_the_long_row_bucket(self):
        # The longest row fits the 65536 long-row bucket: the window scans it
        # (partitioned for 8 rows), the other rows the widest slice.
        lengths = [60000] * 6 + [9000] * 58
        calls = self._run(lengths, cap=8)
        self.assertEqual({c[0] for c in calls}, {(64, 32768), (8, 65536)})
        calls = self._run(lengths, cap=8, long_rows=False)  # no long buckets
        self.assertEqual({c[0] for c in calls}, {(64, 32768), (8, 131072)})
        # Spread past the window: the per-width branch of the longest row.
        calls = self._run([60000] * 4 + [9000] * 56 + [60000] * 4, cap=16)
        self.assertEqual({c[0] for c in calls}, {(64, 65536)})
        self._run([98304, 98305] + [5] * 62, cap=4)  # last bucket edge, full row

    def test_small_batches_keep_the_full_width(self):
        calls = self._run([120000] * 6 + [9000] * 18, cap=8)  # b24 < 64 rows
        self.assertEqual({c[0] for c in calls}, {(24, 131072)})


if __name__ == "__main__":
    unittest.main()
