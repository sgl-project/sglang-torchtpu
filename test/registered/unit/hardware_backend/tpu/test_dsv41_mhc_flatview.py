# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT (DecoderTail.rows
gathers 3-D tensors on their flat view) and SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT
(the mhc_stream_mean hook): gating, values, engagement, and flag-off inertness.
The bitwise checks on TorchTPU are in
test/registered/tpu/unit/test_dsv41_mhc_flatview_insitu.py."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from unittest import mock

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs
from sglang_tpu.models.deepseek_v41 import decoder_replay, hooks
from sglang_tpu.models.deepseek_v41.decoder_replay import DecoderTail

D = 64


def _tail(rows=16):
    gather = torch.tensor([1, 4, 5, 9, 9], dtype=torch.int32)
    return DecoderTail(gather=gather, positions=None, num_tokens=rows), gather.long()


class TestTailGatherFlat(CustomTestCase):
    def _rows(self, flag, t):
        tail, _ = _tail(t.shape[0])
        with (
            envs.SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT.override(flag),
            mock.patch.object(decoder_replay, "_log_tail_gather_flat") as log,
        ):
            return tail.rows(t), log

    def test_same_rows_and_engagement(self):
        g = torch.Generator().manual_seed(0)
        flat = torch.randn(16, 4 * D, generator=g).bfloat16()
        residual = flat.view(16, 4, D)
        comb = torch.randn(16, 4, 4, generator=g)
        _, index = _tail()
        for t in (residual, comb):
            off, log_off = self._rows(False, t)
            on, log_on = self._rows(True, t)
            self.assertEqual(on.shape, (5, *t.shape[1:]))
            self.assertTrue(torch.equal(on, t[index]))
            self.assertTrue(torch.equal(off, on))
            log_off.assert_not_called()
            log_on.assert_called_once_with(5)

    def test_zero_width_trailing_dim(self):
        empty = torch.empty(16, 0, D, dtype=torch.bfloat16)
        on, log = self._rows(True, empty)
        self.assertEqual(on.shape, (5, 0, D))
        log.assert_called_once_with(5)

    def test_low_rank_tensors_keep_the_original_path(self):
        rows2d = torch.randn(16, D).bfloat16()
        ids = torch.arange(16, dtype=torch.int64)
        _, index = _tail()
        tail, _ = _tail()
        with (
            envs.SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT.override(True),
            mock.patch.object(decoder_replay, "_log_tail_gather_flat") as log,
        ):
            self.assertTrue(torch.equal(tail.rows(rows2d), rows2d[index]))
            self.assertTrue(torch.equal(tail.rows(ids), ids[index]))
            log.assert_not_called()
        # The 1-D ids still feed the DP-wide id gather.
        self.assertTrue(torch.equal(tail._last_ids, ids[index]))
        self.assertIsNone(tail.rows(None))

    def test_flag_off_is_the_3d_index_select(self):
        residual = torch.randn(16, 4, D).bfloat16()
        tail, index = _tail()
        with (
            envs.SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT.override(False),
            mock.patch.object(
                torch.Tensor, "flatten", side_effect=AssertionError("flattened")
            ),
        ):
            out = tail.rows(residual)
        self.assertTrue(torch.equal(out, residual.index_select(0, index)))


def _reference(x):
    s = [x[:, k].float() for k in range(4)]
    return (((s[0] + s[2]) + (s[1] + s[3])) / 4).to(x.dtype)


class TestStreamMeanFlat(CustomTestCase):
    def _call(self, flag, x, out=None):
        original = mock.Mock(return_value="original")
        with (
            envs.SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT.override(flag),
            mock.patch.object(hooks, "_log_stream_mean_flat") as log,
        ):
            return hooks.tpu_dsv41_mhc_stream_mean(original, x, out=out), original, log

    def test_flag_off_calls_the_original(self):
        x = torch.randn(8, 4, D).bfloat16()
        out = torch.empty(8, D, dtype=torch.bfloat16)
        got, original, log = self._call(False, x, out)
        self.assertEqual(got, "original")
        original.assert_called_once_with(x, out=out)
        log.assert_not_called()

    def test_gating(self):
        for x in (
            torch.randn(8, 4, D),  # FP32 streams
            torch.randn(8, 2, D).bfloat16(),  # not 4 streams
            torch.randn(8, 4 * D).bfloat16(),  # not 3-D
        ):
            got, original, log = self._call(True, x)
            self.assertEqual(got, "original")
            log.assert_not_called()

    def test_flat_mean_values(self):
        g = torch.Generator().manual_seed(1)
        flat = torch.randn(8, 4 * D, generator=g).bfloat16()
        x = flat.view(8, 4, D)
        got, original, log = self._call(True, x)
        original.assert_not_called()
        log.assert_called_once_with(8)
        self.assertTrue(torch.equal(got, _reference(x)))
        # Ordinary data: the same as the mean (exact up to the order).
        self.assertTrue(torch.allclose(got.float(), x.float().mean(1), atol=1e-2))

    def test_out_slot(self):
        x = torch.randn(8, 4, D).bfloat16()
        buffer = torch.zeros(8, 3 * D, dtype=torch.bfloat16)
        slot = buffer[:, D : 2 * D]
        got, _, _ = self._call(True, x, slot)
        self.assertIs(got, slot)
        self.assertTrue(torch.equal(buffer[:, D : 2 * D], _reference(x)))
        self.assertFalse(buffer[:, :D].any())

    def test_registered(self):
        targets = {spec[0]: spec[1] for spec in hooks.hook_specs()}
        self.assertIs(
            targets["sglang.kernels.ops.layernorm.mhc.mhc_stream_mean"],
            hooks.tpu_dsv41_mhc_stream_mean,
        )


if __name__ == "__main__":
    unittest.main()
