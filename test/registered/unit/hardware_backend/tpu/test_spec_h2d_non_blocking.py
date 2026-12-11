"""padded_h2d / padded_h2d_with_column upload without blocking on TPU, whose host
staging is pageable, and keep pageable uploads to other devices blocking."""

import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.experimental.speculative import spec_utils

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Recorder:
    """Records Tensor.to(device, non_blocking=...) and returns the host tensor."""

    def __init__(self):
        self.calls = []
        calls = self.calls
        real_to = torch.Tensor.to

        def to(tensor, *args, **kwargs):
            # Uploads pass non_blocking; host dtype casts (to_int32_checked) don't.
            if "non_blocking" in kwargs:
                calls.append((args[0], kwargs["non_blocking"]))
                return tensor
            return real_to(tensor, *args, **kwargs)

        self.to = to


class TestSpecH2dNonBlocking(unittest.TestCase):
    def _uploads(self, device, *, pinned=False):
        recorder = _Recorder()
        rows = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
        column = torch.tensor([5, 6], dtype=torch.int64)
        with (
            mock.patch.object(torch.Tensor, "to", recorder.to),
            # Real pinning needs an accelerator; report the staging as pinned.
            mock.patch.object(
                spec_utils, "is_pin_memory_available", return_value=False
            ),
            mock.patch.object(torch.Tensor, "is_pinned", return_value=pinned),
        ):
            spec_utils.padded_h2d(rows, 4, device)
            spec_utils.padded_h2d(rows, 4, device, torch.int32)
            spec_utils.padded_h2d_with_column(rows, column, 4, device)
        return recorder.calls

    def test_tpu_uploads_do_not_block_with_pageable_staging(self):
        for device in ("tpu", "tpu:0", mock.Mock(type="tpu")):
            with self.subTest(device=device):
                calls = self._uploads(device)
                self.assertEqual(len(calls), 3)
                self.assertTrue(all(non_blocking for _, non_blocking in calls))

    def test_pageable_uploads_elsewhere_stay_blocking(self):
        for device in ("cpu", "cuda:0", torch.device("cpu"), "tpux"):
            with self.subTest(device=device):
                calls = self._uploads(device)
                self.assertTrue(not any(non_blocking for _, non_blocking in calls))

    def test_pinned_uploads_do_not_block(self):
        calls = self._uploads("cuda:0", pinned=True)
        self.assertTrue(all(non_blocking for _, non_blocking in calls))

    def test_device_check_needs_no_tpu_backend(self):
        # "tpu" is not a registered torch device type without torch_tpu.
        self.assertTrue(spec_utils._is_tpu_device("tpu"))
        self.assertTrue(spec_utils._is_tpu_device("tpu:3"))
        self.assertFalse(spec_utils._is_tpu_device("cpu"))
        self.assertFalse(spec_utils._is_tpu_device(torch.device("cpu")))


if __name__ == "__main__":
    unittest.main()
