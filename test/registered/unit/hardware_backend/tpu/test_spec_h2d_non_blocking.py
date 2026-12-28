# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for speculative H2D non-blocking staging keepalive
(padded_h2d / padded_h2d_with_column) and lazy _host_metadata_cache."""

import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.experimental.speculative import base_spec_worker, spec_utils
from sglang_tpu.host_metadata_cache import HostMetadataCache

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
                calls.append((tensor, args[0], kwargs["non_blocking"]))
                return tensor
            return real_to(tensor, *args, **kwargs)

        self.to = to


class TestSpecH2dNonBlocking(unittest.TestCase):
    def setUp(self):
        spec_utils._H2D_KEEPALIVE.clear()

    def tearDown(self):
        spec_utils._H2D_KEEPALIVE.clear()

    def _run_uploads(self, device, *, pinned=False):
        recorder = _Recorder()
        rows = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
        column = torch.tensor([5, 6], dtype=torch.int64)
        with (
            mock.patch.object(torch.Tensor, "to", recorder.to),
            mock.patch.object(
                spec_utils, "is_pin_memory_available", return_value=False
            ),
            mock.patch.object(torch.Tensor, "is_pinned", return_value=pinned),
        ):
            spec_utils.padded_h2d(rows, 4, device)
            spec_utils.padded_h2d_with_column(rows, column, 4, device)
            spec_utils.padded_h2d_with_column(rows, column, 4, device, torch.int32)
        return recorder.calls

    def test_uploads_are_non_blocking_and_keep_pageable_buffers_alive(self):
        for device in ("tpu", "tpu:0", mock.Mock(type="tpu"), "cpu"):
            with self.subTest(device=device):
                spec_utils._H2D_KEEPALIVE.clear()
                calls = self._run_uploads(device, pinned=False)
                self.assertEqual(len(calls), 3)
                self.assertTrue(all(nb for _, _, nb in calls))
                # Every pageable staging buffer is retained in _H2D_KEEPALIVE.
                self.assertEqual(len(spec_utils._H2D_KEEPALIVE), 3)
                for (buf, _, _), kept in zip(calls, spec_utils._H2D_KEEPALIVE):
                    self.assertIs(buf, kept)

    def test_pinned_staging_is_non_blocking_without_keepalive_ring(self):
        calls = self._run_uploads("cuda:0", pinned=True)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(nb for _, _, nb in calls))
        self.assertEqual(len(spec_utils._H2D_KEEPALIVE), 0)

    def test_keepalive_ring_is_bounded(self):
        rows = torch.tensor([[1, 2]], dtype=torch.int64)
        column = torch.tensor([9], dtype=torch.int64)
        maxlen = spec_utils._H2D_KEEPALIVE.maxlen
        self.assertEqual(maxlen, 64)
        recorder = _Recorder()
        with (
            mock.patch.object(torch.Tensor, "to", recorder.to),
            mock.patch.object(
                spec_utils, "is_pin_memory_available", return_value=False
            ),
            mock.patch.object(torch.Tensor, "is_pinned", return_value=False),
        ):
            for _ in range(maxlen + 10):
                spec_utils.padded_h2d_with_column(rows, column, 2, "tpu:0")
        self.assertEqual(len(spec_utils._H2D_KEEPALIVE), maxlen)
        self.assertIs(spec_utils._H2D_KEEPALIVE[-1], recorder.calls[-1][0])

    def test_padded_h2d_with_column_values_and_dtypes(self):
        rows = torch.tensor([[10, 20], [30, 40]], dtype=torch.int64)
        column = torch.tensor([50, 60], dtype=torch.int64)
        for dtype in (torch.int64, torch.int32):
            with self.subTest(dtype=dtype):
                out = spec_utils.padded_h2d_with_column(rows, column, 4, "cpu", dtype)
                self.assertEqual(out.dtype, dtype)
                self.assertEqual(out.shape, (4, 3))
                expected = torch.tensor(
                    [[10, 20, 50], [30, 40, 60], [0, 0, 0], [0, 0, 0]], dtype=dtype
                )
                self.assertTrue(torch.equal(out, expected))

        # Empty live batch and exact-fit batch.
        empty = spec_utils.padded_h2d_with_column(
            torch.empty((0, 3), dtype=torch.int64),
            torch.empty((0,), dtype=torch.int64),
            2,
            "cpu",
        )
        self.assertTrue(torch.equal(empty, torch.zeros((2, 4), dtype=torch.int64)))
        exact = spec_utils.padded_h2d_with_column(rows, column, 2, "cpu")
        self.assertTrue(
            torch.equal(
                exact, torch.tensor([[10, 20, 50], [30, 40, 60]], dtype=torch.int64)
            )
        )

    def test_padded_h2d_with_column_checks_int32_range_and_shapes(self):
        overflow = spec_utils.INT32_MAX + 1
        underflow = spec_utils.INT32_MIN - 1
        with self.assertRaises(ValueError):
            spec_utils.padded_h2d_with_column(
                torch.tensor([[overflow, 1]], dtype=torch.int64),
                torch.tensor([0], dtype=torch.int64),
                2,
                "cpu",
                torch.int32,
            )
        with self.assertRaises(ValueError):
            spec_utils.padded_h2d_with_column(
                torch.tensor([[1, 2]], dtype=torch.int64),
                torch.tensor([underflow], dtype=torch.int64),
                2,
                "cpu",
                torch.int32,
            )
        with self.assertRaises(AssertionError):
            spec_utils.padded_h2d_with_column(
                torch.tensor([[1.0, 2.0]], dtype=torch.float32),
                torch.tensor([3], dtype=torch.int64),
                2,
                "cpu",
            )
        with self.assertRaises(AssertionError):
            spec_utils.padded_h2d_with_column(
                torch.tensor([[1, 2], [3, 4]], dtype=torch.int64),
                torch.tensor([5], dtype=torch.int64),
                2,
                "cpu",
            )
        with self.assertRaises(AssertionError):
            spec_utils.padded_h2d_with_column(
                torch.tensor([[1, 2], [3, 4]], dtype=torch.int64),
                torch.tensor([5, 6], dtype=torch.int64),
                1,
                "cpu",
            )

    def test_base_spec_worker_host_metadata_cache_lazy_per_instance(self):
        class _DummySpecWorker(base_spec_worker.TpuSpecWorker):
            def draft(self, *args, **kwargs):
                raise NotImplementedError

            def commit(self, *args, **kwargs):
                raise NotImplementedError

            def extend(self, *args, **kwargs):
                raise NotImplementedError

            def get_spec_state(self, *args, **kwargs):
                raise NotImplementedError

            def state_to_spec_info(self, *args, **kwargs):
                raise NotImplementedError

        worker_a = object.__new__(_DummySpecWorker)
        worker_b = object.__new__(_DummySpecWorker)
        cache_a = worker_a._host_metadata_cache
        self.assertIsInstance(cache_a, HostMetadataCache)
        self.assertIs(worker_a._host_metadata_cache, cache_a)
        cache_b = worker_b._host_metadata_cache
        self.assertIsInstance(cache_b, HostMetadataCache)
        self.assertIsNot(cache_a, cache_b)
        # Explicit assignment (as in __init__) still overrides the cached_property.
        explicit = HostMetadataCache()
        worker_a._host_metadata_cache = explicit
        self.assertIs(worker_a._host_metadata_cache, explicit)


if __name__ == "__main__":
    unittest.main()
