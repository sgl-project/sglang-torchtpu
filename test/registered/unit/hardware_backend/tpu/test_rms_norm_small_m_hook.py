"""CPU contract for the small-rows RMSNorm hook (sglang_tpu.rms_norm_small_m): it
takes only the norms its kernel computes exactly as forward_native does, and hands
every other call to the original unchanged."""

import unittest
from unittest import mock

import torch

from sglang.srt.layers.layernorm import RMSNorm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import rms_norm_small_m as hook
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HIDDEN = 256


class TestRmsNormSmallMHook(CustomTestCase):
    def _call(self, norm, x, residual=None, *, max_rows=64, **kwargs):
        original = mock.Mock(return_value="original")
        op = mock.Mock(return_value="kernel")
        with (
            tpu_envs.SGLANG_TPU_RMSNORM_SMALL_M_MAX_ROWS.override(max_rows),
            mock.patch.object(hook, "_op", return_value=op) as build,
        ):
            out = hook.rms_norm_forward_native_around(
                original, norm, x, residual, **kwargs
            )
        return out, original, build, op

    def _norm(self, **kwargs):
        return RMSNorm(HIDDEN, eps=1e-6, **kwargs)

    def test_takes_a_plain_and_a_residual_norm(self):
        x = torch.randn(3, HIDDEN, dtype=torch.bfloat16)
        out, original, build, _ = self._call(self._norm(), x)
        self.assertEqual(out, "kernel")
        build.assert_called_once_with(False, False)
        original.assert_not_called()
        out, original, build, op = self._call(self._norm(), x, x.clone())
        self.assertEqual(out, "kernel")
        build.assert_called_once_with(True, False)
        self.assertEqual(op.call_args.args[-1], 1e-6)

    def test_declines_what_the_kernel_does_not_compute(self):
        x = torch.randn(3, HIDDEN, dtype=torch.bfloat16)
        declined = [
            dict(norm=self._norm(), x=x, max_rows=0),  # knob off
            dict(norm=self._norm(), x=torch.randn(65, HIDDEN, dtype=torch.bfloat16)),
            dict(norm=RMSNorm(HIDDEN + 64), x=torch.randn(3, HIDDEN + 64).bfloat16()),
            dict(norm=self._norm(), x=x.float()),
            dict(norm=self._norm(), x=x.reshape(1, 3, HIDDEN)),
            dict(norm=self._norm(var_hidden_size=128), x=x),
            dict(norm=self._norm(fp32_residual=True), x=x, residual=x.clone()),
            dict(norm=self._norm(), x=x, residual=x.float()),
            dict(norm=self._norm(), x=x, post_residual_addition=x.clone()),
        ]
        for case in declined:
            with self.subTest(case=sorted(k for k in case if k != "norm")):
                out, original, build, _ = self._call(**case)
                self.assertEqual(out, "original")
                build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
