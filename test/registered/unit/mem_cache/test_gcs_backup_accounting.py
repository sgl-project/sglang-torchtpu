"""A storage backup counts a page only if every object it needs is in the bucket.

The controller's backup step is real, on a real ``HiCacheGCS`` with an in-memory
bucket. What it reports in ``completed_tokens`` is what the ack later settles: the
shortfall is logged and counted as failed backup tokens by the cache.
"""

import contextlib
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import test_gcs_storage_backend as gcs_tests
import torch

from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import StorageOperation
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_SIZE = 4
KEYS = ["p0", "p1", "p2", "p3"]
WINDOW = 2


class TestGcsBackupAccounting(CustomTestCase):
    def setUp(self):
        fixture = gcs_tests.TestGCSHiCache("test_prefixes_have_separate_namespaces")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.client = fixture.client
        self.write = self.client.batch_write_from_ptrs
        self.store, self.full, self.swa = fixture.store()
        self.full.rows[:] = torch.arange(48, dtype=torch.uint8).reshape(4, 12)
        self.swa.rows[:] = 100 + torch.arange(48, dtype=torch.uint8).reshape(4, 12)

        controller = TpuDMAHybridCacheController.__new__(TpuDMAHybridCacheController)
        controller.storage_stop_event = threading.Event()
        controller.storage_config = SimpleNamespace(is_storage_writer=True)
        controller.storage_backend = self.store
        controller.storage_host_pool = self.full
        controller.page_size = PAGE_SIZE
        controller.page_set_func = controller._generic_page_set
        controller.mem_pool_host = SimpleNamespace(layout_lease=contextlib.nullcontext)
        self.controller = controller

    def back_up(self, failing=()):
        """One node of four pages whose SWA backup is its last window."""
        failing = {self.name(key, pool) for key, pool in failing}

        def flaky(keys, ptrs, sizes):
            flags = []
            for key, ptr, size in zip(keys, ptrs, sizes):
                flags += [False] if key in failing else self.write([key], [ptr], [size])
            return flags

        self.client.batch_write_from_ptrs = flaky
        operation = StorageOperation(
            torch.arange(len(KEYS) * PAGE_SIZE),
            [],
            hash_value=list(KEYS),
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.SWA,
                    keys=KEYS[-WINDOW:],
                    host_indices=torch.arange(8, 16),
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ],
        )
        self.controller._page_backup(operation)
        return operation.completed_tokens

    def name(self, key, pool):
        return self.store._gcs_object_key(self.store._get_component_key(key, pool))

    def test_a_node_with_its_window_stored_counts_every_page(self):
        self.assertEqual(self.back_up(), len(KEYS) * PAGE_SIZE)
        expected = {
            self.name(key, PoolName.KV): self.full.rows[i] for i, key in enumerate(KEYS)
        }
        expected |= {
            self.name(key, PoolName.SWA): self.swa.rows[i]
            for i, key in enumerate(KEYS)
            if i >= len(KEYS) - WINDOW
        }
        self.assertEqual(
            self.client.objects,
            {name: bytes(row.tolist()) for name, row in expected.items()},
        )

    def test_a_window_page_that_is_not_stored_is_not_counted_as_backed_up(self):
        """Core counts the FULL pages alone, so a node whose window write failed used
        to be reported as fully backed up, although its end cannot be restored."""
        for failing, pages in (
            ([("p3", PoolName.SWA)], 3),
            ([("p2", PoolName.SWA)], 2),
            ([("p2", PoolName.SWA), ("p3", PoolName.SWA)], 2),
        ):
            with self.subTest(failing=failing):
                self.client.objects.clear()
                self.assertEqual(self.back_up(failing), pages * PAGE_SIZE)
                # The FULL pages are in the bucket either way; only the count changes.
                for key in KEYS:
                    self.assertIn(self.name(key, PoolName.KV), self.client.objects)

    def test_a_failed_full_page_counts_nothing_even_with_the_window_stored(self):
        self.assertEqual(self.back_up([("p1", PoolName.KV)]), 0)
        self.assertIn(self.name("p3", PoolName.SWA), self.client.objects)

    def test_a_stopping_controller_writes_nothing_and_counts_nothing(self):
        self.controller.storage_stop_event.set()
        self.assertEqual(self.back_up(), 0)
        self.assertEqual(self.client.objects, {})

    def test_another_backend_keeps_the_count_of_its_full_pages(self):
        backend = MagicMock()
        backend.batch_set_v2.return_value = {PoolName.SWA: [False, False]}
        backend.batch_set.return_value = True
        self.controller.storage_backend = backend
        self.assertEqual(self.back_up(), len(KEYS) * PAGE_SIZE)


if __name__ == "__main__":
    unittest.main()
