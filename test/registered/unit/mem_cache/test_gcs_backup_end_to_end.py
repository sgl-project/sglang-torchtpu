"""GCS L3 through the real cache: every page a backup claims is in the bucket, byte for
byte, and every page that is not there is counted.

CPU only. The tree, the controller, its backup thread and ``HiCacheGCS`` are real. The
bucket is an in-memory object store, and the device-to-host copy is replaced by one
that fills each host page with bytes derived from its host slot.
"""

import contextlib
import json
import threading
import unittest
from unittest import mock

import test_gcs_storage_backend as gcs_tests
import test_hicache_backup_settlement as settlement
import torch

import sglang.test.kits.unified_radix_cache.fixtures as fixtures
from sglang.kernels.ops.attention.fla.chunk_delta_h import CHUNK_SIZE as FLA_CHUNK_SIZE
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.hicache_storage import STORAGE_BATCH_SIZE
from sglang.srt.mem_cache.l2_transfer import TransferCompletion
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    drop_hicache_atexit_pin,
    node_device_value,
    node_host_lock_ref,
    node_host_value,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hicache.gcs.storage_backend import HiCacheGCS
from sglang_tpu.hooks.hicache_gcs import register_gcs_hicache

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

PAGE_SIZE = 4
# Three write batches (128, 128 and 44 pages).
PAGES = 2 * STORAGE_BATCH_SIZE + 44
CFG = CacheConfig(
    page_size=PAGE_SIZE,
    components=(ComponentType.FULL,),
    kv_size=2048,
    max_context_len=2048,
)
GCS_LOGGER = "sglang_tpu.hicache.gcs.storage_backend"
CACHE_LOGGER = "sglang.srt.mem_cache.unified_radix_cache"


class FlakyStore(gcs_tests.ObjectStore):
    """An object store whose writes fail for the names in ``failing`` (a hole inside
    a batch), raise for every call while ``down`` is set, or wait for ``gate``."""

    def __init__(self):
        super().__init__()
        self.failing = set()
        self.down = False
        self.gate = None
        self.written_names = []

    def batch_write_from_ptrs(self, keys, ptrs, sizes):
        if self.gate is not None:
            self.gate.wait(30)
        if self.down:
            raise RuntimeError("bucket unavailable")
        self.written_names += keys
        flags = []
        for key, ptr, size in zip(keys, ptrs, sizes):
            ok = key not in self.failing
            if ok:
                super().batch_write_from_ptrs([key], [ptr], [size])
                self.write_calls -= 1
            flags.append(ok)
        self.write_calls += 1
        return flags


class PatternL2Engine:
    """Stands in for the device-to-host copy: fills each host page with bytes that
    depend only on its host slot, so a stored object can be checked against it."""

    def __init__(self, host_pool):
        self.host_pool = host_pool

    def submit_device_to_host(self, transfers):
        pool = self.host_pool
        sample = pool.get_dummy_flat_data_page()
        for transfer in transfers:
            for index in transfer.host_indices[::PAGE_SIZE].tolist():
                raw = torch.randint(
                    0,
                    256,
                    (sample.numel() * sample.element_size(),),
                    generator=torch.Generator().manual_seed(index),
                    dtype=torch.uint8,
                )
                pool.set_from_flat_data_page(
                    index, raw.view(sample.dtype).reshape(sample.shape)
                )
        return TransferCompletion(
            settlement._FakeEvent(), settlement._FakeEvent(), False
        )


def page_bytes(host_pool, index):
    page = host_pool.get_data_page(index, flat=True).contiguous()
    return bytes(page.view(torch.uint8).tolist())


class GcsBackupCase(unittest.TestCase):
    """Cache mode with write_through: one span of PAGES pages, backed up to host and
    then to the in-memory bucket by the real backup thread."""

    def setUp(self):
        import sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler as assembler

        cleanup = contextlib.ExitStack()
        self.addCleanup(cleanup.close)
        self.store = FlakyStore()
        register_gcs_hicache()
        with mock.patch.object(fixtures, "get_device", return_value="cpu"):
            self.cache, allocator, _ = build_fixture(CFG)
        pinned_cls = assembler.get_mha_host_pool_cls

        def tagged_unpinned_cls(device_pool):
            host_pool_cls = pinned_cls(device_pool)

            def make(*args, **kwargs):
                kwargs["pin_memory"] = False
                pool = host_pool_cls(*args, **kwargs)
                # TPU host pools name their layout; the core CPU pool does not.
                pool.storage_format_tag = "unit-layout"
                return pool

            return make

        for patch in (
            mock.patch.object(
                assembler, "get_mha_host_pool_cls", side_effect=tagged_unpinned_cls
            ),
            get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0, pp_size=1),
            mock.patch(
                "sglang_tpu.hicache.gcs.client.load_gcs_client_extension",
                return_value=object(),
            ),
            mock.patch(
                "sglang_tpu.hicache.gcs.client.get_gcs_client", return_value=self.store
            ),
            tpu_envs.SGLANG_TPU_HICACHE_GCS_MAX_GB.override(0),
        ):
            cleanup.enter_context(patch)
        server_args = ServerArgs(
            model_path="dummy",
            page_size=PAGE_SIZE,
            hicache_io_backend="direct",
            hicache_mem_layout="page_first_direct",
            hicache_write_policy="write_through",
            hicache_storage_backend="gcs",
            hicache_storage_backend_extra_config=json.dumps(
                {"gcs_uri": "gs://unit-test/e2e", "prefetch_threshold": PAGE_SIZE}
            ),
            hicache_storage_prefetch_policy="wait_complete",
            hicache_host_memory_mode="cache",
        )
        server_args._mamba_cache_chunk_size = max(FLA_CHUNK_SIZE, PAGE_SIZE)
        set_global_server_args_for_scheduler(server_args)
        self.cache.init_hicache(server_args, self.cache.cache_init_params)
        cleanup.callback(drop_hicache_atexit_pin, self.cache)
        cleanup.callback(self.cache.release_host_resources)
        self.cc = self.cache.cache_controller
        cleanup.callback(self.cc._stop_storage_threads)
        self.backend = self.cc.storage_backend
        self.assertIsInstance(self.backend, HiCacheGCS)
        self.cache.write_through_threshold = 1 << 30
        self.cache.load_back_threshold = 0
        self.host_pool = self.cc.storage_host_pool
        self.cc.l2_transfer_engine = PatternL2Engine(self.host_pool)
        self.collector = self.cache.storage_metrics_collector = mock.Mock()
        self.cache.enable_storage_metrics = True

        self.leaf = settlement._insert_span(self.cache, allocator, PAGES * PAGE_SIZE)
        self.chain = self.cache.tree_core.get_hash_values(self.leaf)
        self.assertEqual(len(self.chain), PAGES)

    def object_name(self, key):
        return self.backend._gcs_object_key(self.backend._get_suffixed_key(key))

    def back_up(self):
        """Host backup, then the storage write through to its ack."""
        settlement._backup_to_host(self.cache, self.leaf)
        settlement._tick_until(self.cache, lambda: not self.cache.ongoing_backup)
        host_value = node_host_value(self.cache, self.leaf, ComponentType.FULL)
        return host_value[::PAGE_SIZE].tolist()

    def failed_tokens(self):
        return [
            c.args[0]
            for c in self.collector.log_storage_backup_failed_tokens.call_args_list
        ]

    def backed_tokens(self):
        return [c.args[0] for c in self.collector.log_backuped_tokens.call_args_list]


class TestEveryBackedUpPageIsStored(GcsBackupCase):
    def test_each_page_is_one_object_holding_exactly_its_host_bytes(self):
        slots = self.back_up()
        self.assertEqual(self.failed_tokens(), [])
        self.assertEqual(self.backed_tokens(), [PAGES * PAGE_SIZE])
        self.assertEqual(
            node_host_lock_ref(self.cache, self.leaf, ComponentType.FULL), 0
        )
        # One object per page, nothing else, each written once.
        names = [self.object_name(key) for key in self.chain]
        self.assertEqual(sorted(self.store.objects), sorted(names))
        self.assertEqual(sorted(self.store.written_names), sorted(names))
        self.assertEqual(self.store.write_calls, 3)
        for key, name, slot in zip(self.chain, names, slots):
            self.assertEqual(
                self.store.objects[name], page_bytes(self.host_pool, slot), key
            )
        # Distinct pages hold distinct bytes, so a swapped page could not pass above.
        self.assertEqual(len(set(self.store.objects.values())), PAGES)
        self.assertEqual(self.backend.batch_exists(self.chain), PAGES)

    def test_a_restore_into_other_slots_returns_the_same_bytes(self):
        slots = self.back_up()
        expected = [page_bytes(self.host_pool, slot) for slot in slots]
        targets = [self.host_pool.get_dummy_flat_data_page() for _ in self.chain]
        writes_before = self.store.write_calls
        restored = self.backend.batch_get(self.chain, targets)
        self.assertEqual(
            [bytes(t.contiguous().view(torch.uint8).tolist()) for t in restored],
            expected,
        )
        # A restore reads; it never writes a page back.
        self.assertEqual(self.store.write_calls, writes_before)


class TestEveryMissingPageIsCounted(GcsBackupCase):
    def test_a_page_that_fails_inside_a_batch_ends_the_backed_up_prefix(self):
        """Page 130 fails inside the second batch. The pages after it in that batch
        are in the bucket, but the backup counts only the first batch, the lookup
        stops at the hole, and the rest is reported as failed."""
        hole = STORAGE_BATCH_SIZE + 2
        self.store.failing = {self.object_name(self.chain[hole])}
        with (
            self.assertLogs(GCS_LOGGER, level="WARNING") as gcs_logs,
            self.assertLogs(CACHE_LOGGER, level="WARNING") as cache_logs,
        ):
            self.back_up()
        self.assertTrue(
            any("wrote 127 of 128 pages" in line for line in gcs_logs.output)
        )
        self.assertEqual(
            sum("tail stays un-backed" in line for line in cache_logs.output), 1
        )
        self.assertEqual(self.backed_tokens(), [STORAGE_BATCH_SIZE * PAGE_SIZE])
        self.assertEqual(
            self.failed_tokens(), [(PAGES - STORAGE_BATCH_SIZE) * PAGE_SIZE]
        )
        self.assertEqual(self.backend.batch_exists(self.chain), hole)
        # The third batch was never sent after the failed one.
        self.assertEqual(self.store.write_calls, 2)
        self.assertNotIn(self.object_name(self.chain[-1]), self.store.objects)
        self.assertEqual(
            node_host_lock_ref(self.cache, self.leaf, ComponentType.FULL), 0
        )
        self.cache.sanity_check()

    def test_an_unreachable_bucket_counts_every_page_and_keeps_the_workers_alive(self):
        self.store.down = True
        with self.assertLogs(GCS_LOGGER, level="WARNING") as logs:
            self.back_up()
        self.assertTrue(any("write failed" in line for line in logs.output))
        self.assertEqual(self.store.objects, {})
        self.assertEqual(self.backed_tokens(), [0])
        self.assertEqual(self.failed_tokens(), [PAGES * PAGE_SIZE])
        self.assertEqual(self.backend.batch_exists(self.chain), 0)
        self.assertEqual(self.cc.dead_storage_workers(), [])
        self.assertEqual(
            node_host_lock_ref(self.cache, self.leaf, ComponentType.FULL), 0
        )
        # The host copy is still there, so nothing is lost while the bucket is down.
        self.assertIsNotNone(node_host_value(self.cache, self.leaf, ComponentType.FULL))
        self.cache.sanity_check()


class TestHostCopyOutlivesItsBackup(GcsBackupCase):
    def test_the_host_copy_cannot_be_evicted_until_its_backup_is_acked(self):
        """Under write_through the host copy is the only source of the bucket write.
        Host memory pressure while the write is in flight must not take it."""
        gate = self.store.gate = threading.Event()
        self.addCleanup(gate.set)
        settlement._backup_to_host(self.cache, self.leaf)
        self.assertEqual(
            node_host_lock_ref(self.cache, self.leaf, ComponentType.FULL), 1
        )
        # Drop the device copy, so the host copy is the next thing memory pressure takes.
        self.cache.evict(EvictParams(num_tokens=PAGES * PAGE_SIZE))
        self.assertIsNone(node_device_value(self.cache, self.leaf, ComponentType.FULL))
        self.assertEqual(self.cache.evict_host(PAGES * PAGE_SIZE), 0)
        self.assertIsNotNone(node_host_value(self.cache, self.leaf, ComponentType.FULL))
        self.assertEqual(self.store.objects, {})

        gate.set()
        settlement._tick_until(self.cache, lambda: not self.cache.ongoing_backup)
        self.assertEqual(self.failed_tokens(), [])
        # Acked: the host copy may go now, and every page is in the bucket.
        self.assertEqual(self.cache.evict_host(PAGES * PAGE_SIZE), PAGES * PAGE_SIZE)
        self.assertEqual(self.backend.batch_exists(self.chain), PAGES)
        self.cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
