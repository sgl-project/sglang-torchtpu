"""The chunked GCS FULL read copies the leading run of valid pages and nothing else."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import test_gcs_storage_backend as gcs_tests
import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import tpu_dma_hybrid_cache_controller as hybrid_controller
from sglang_tpu.hicache.gcs.storage_backend import HiCacheGCS
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_SIZE = 4
CHUNK_PAGES = 4


class TestGcsReadPipeline(CustomTestCase):
    def controller(self, missing=(), terminated_after=None, in_place=False):
        """A controller whose backend misses the keys in `missing`; with `in_place` the
        backend reads into the host pool itself and the controller must not copy."""
        self.copied = []
        self.read_chunks = []
        lock = threading.Lock()

        def batch_get_direct(pool, keys, host_indices):
            if not in_place:
                return None
            self.assertEqual(len(host_indices), len(keys) * PAGE_SIZE)
            with lock:
                self.read_chunks.append(list(keys))
            return [key not in missing for key in keys]

        def batch_get(keys, targets):
            with lock:
                self.read_chunks.append(list(keys))
            return [
                None if key in missing else target for key, target in zip(keys, targets)
            ]

        backend = MagicMock(spec=HiCacheGCS)
        backend.staging_pages.side_effect = lambda pool, n: [
            torch.full((2,), i, dtype=torch.uint8) for i in range(n)
        ]
        backend.batch_get.side_effect = batch_get
        backend.batch_get_direct.side_effect = batch_get_direct
        pool = MagicMock()
        pool.set_from_flat_data_page.side_effect = lambda index, page: (
            self.copied.append((int(index), int(page[0])))
        )
        controller = TpuDMAHybridCacheController.__new__(TpuDMAHybridCacheController)
        controller.storage_backend = backend
        controller.storage_host_pool = pool
        controller.page_size = PAGE_SIZE
        self.operation = SimpleNamespace(
            request_id="r", is_terminated=lambda: len(self.copied) == terminated_after
        )
        return controller

    def get(self, controller, pages):
        keys = [f"k{i}" for i in range(pages)]
        host_indices = torch.arange(pages * PAGE_SIZE)
        with patch.object(hybrid_controller, "GCS_READ_PIPELINE_PAGES", CHUNK_PAGES):
            return controller._generic_page_get(self.operation, keys, host_indices)

    def test_every_page_is_copied_to_its_own_host_slot_in_order(self):
        controller = self.controller()
        self.assertEqual(self.get(controller, 10), 10)
        self.assertEqual(self.copied, [(i * PAGE_SIZE, i) for i in range(10)])
        self.assertEqual(len(self.read_chunks), 3)

    def test_only_the_leading_run_before_a_missing_page_is_copied(self):
        controller = self.controller(missing={"k5"})
        self.assertEqual(self.get(controller, 10), 5)
        self.assertEqual(
            [index for index, _ in self.copied], [i * PAGE_SIZE for i in range(5)]
        )

    def test_a_terminated_operation_stops_the_copy(self):
        controller = self.controller(terminated_after=6)
        self.assertEqual(self.get(controller, 10), 6)

    def test_a_missing_page_in_an_in_place_chunk_ends_the_leading_run(self):
        controller = self.controller(missing={"k5"}, in_place=True)
        self.assertEqual(self.get(controller, 10), 5)
        self.assertEqual(self.copied, [])


class TestGcsReadPipelineBytes(CustomTestCase):
    """The chunked read on a real HiCacheGCS and an in-memory bucket: a restored row
    holds exactly the bytes that were stored, and nothing after a bad page is used."""

    KEYS = ["a", "b", "c", "d"]

    def setUp(self):
        fixture = gcs_tests.TestGCSHiCache("test_prefixes_have_separate_namespaces")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.client = fixture.client
        writer, self.source, _ = fixture.store()
        self.reader, self.target, _ = fixture.store()
        self.source.rows[:] = torch.arange(48, dtype=torch.uint8).reshape(4, 12)
        self.target.rows[:] = 255
        stored = PoolTransfer(
            name=PoolName.KV, keys=self.KEYS, host_indices=torch.arange(16)
        )
        self.assertTrue(all(writer.batch_set_v2([stored])[PoolName.KV]))
        controller = TpuDMAHybridCacheController.__new__(TpuDMAHybridCacheController)
        controller.storage_backend = self.reader
        controller.storage_host_pool = self.target
        controller.page_size = PAGE_SIZE
        self.controller = controller

    def restore(self, slots):
        host_indices = torch.cat(
            [torch.arange(s * PAGE_SIZE, (s + 1) * PAGE_SIZE) for s in slots]
        )
        operation = SimpleNamespace(request_id="r", is_terminated=lambda: False)
        with patch.object(hybrid_controller, "GCS_READ_PIPELINE_PAGES", 2):
            return self.controller._generic_page_get(operation, self.KEYS, host_indices)

    def test_every_page_lands_in_its_slot_with_its_stored_bytes(self):
        self.assertEqual(self.restore([3, 2, 1, 0]), 4)
        self.assertEqual(self.target.rows.tolist(), self.source.rows.flip(0).tolist())

    def test_a_truncated_object_ends_the_restore_and_its_row_is_not_written(self):
        name = self.reader._gcs_object_key(self.reader._get_suffixed_key("c"))
        self.client.objects[name] = self.client.objects[name][:-1]
        self.assertEqual(self.restore([0, 1, 2, 3]), 2)
        self.assertEqual(self.target.rows[:2].tolist(), self.source.rows[:2].tolist())
        # "d" was read in the same chunk as "c" but is past the bad page.
        self.assertTrue((self.target.rows[2:] == 255).all())


class TestStagedSwaRead(CustomTestCase):
    def store(self, terminated):
        transfer = SimpleNamespace(keys=["s"], host_indices=torch.arange(4))
        pool = MagicMock()
        future = MagicMock()
        future.result.return_value = ({"swa": [True]}, [(pool, 0, "buf")])
        store = SimpleNamespace(
            staged_swa=(transfer, future, lambda: terminated),
            _gcs_batch_io_v2=MagicMock(),
        )
        return store, transfer, pool

    def test_the_staged_window_is_installed_and_not_read_again(self):
        store, transfer, pool = self.store(terminated=False)
        self.assertEqual(HiCacheGCS.batch_get_v2(store, [transfer]), {"swa": [True]})
        pool.set_from_flat_data_page.assert_called_once_with(0, "buf")
        store._gcs_batch_io_v2.assert_not_called()

    def test_a_terminated_operation_installs_nothing(self):
        store, transfer, pool = self.store(terminated=True)
        self.assertEqual(HiCacheGCS.batch_get_v2(store, [transfer]), {})
        pool.set_from_flat_data_page.assert_not_called()

    def test_another_transfer_is_read_normally(self):
        store, _, _ = self.store(terminated=False)
        other = SimpleNamespace(keys=["t"], host_indices=torch.arange(4))
        HiCacheGCS.batch_get_v2(store, [other])
        store._gcs_batch_io_v2.assert_called_once_with([other], write=False)


if __name__ == "__main__":
    unittest.main()
