"""Runtime HiCache attach/detach lands on the config bags.

The attach RPC used to mutate the scheduler's ServerArgs so the readback would
show the change; the namespace readers never saw it. Both now go through
get_context().override, so get_memory() and the resolved-config readback agree
and the published instance stays as the launcher left it.
"""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import (
    AttachHiCacheStorageReqInput,
    DetachHiCacheStorageReqInput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.runtime_context import get_context, get_memory
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestSchedulerHiCacheAttach(CustomTestCase):
    def _scheduler(self, **fields):
        override = get_context().override_server_args(
            enable_hierarchical_cache=True, **fields
        )
        self.server_args = override.install()
        self.addCleanup(override.restore)

        scheduler = Scheduler.__new__(Scheduler)
        scheduler.server_args = self.server_args
        scheduler.enable_hierarchical_cache = True
        scheduler.enable_hicache_storage = False
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.is_fully_idle = lambda: True
        scheduler.tree_cache = SimpleNamespace(
            attach_storage_backend=lambda **kwargs: (True, "attached"),
            detach_storage_backend=lambda: (True, "detached"),
        )
        return scheduler

    def test_attach_reaches_the_namespace_readers(self):
        scheduler = self._scheduler(hicache_storage_backend=None)
        out = scheduler.attach_hicache_storage_wrapped(
            AttachHiCacheStorageReqInput(
                hicache_storage_backend="file",
                hicache_write_policy="write_through",
            )
        )

        self.assertTrue(out.success)
        self.assertEqual(get_memory().hicache_storage_backend, "file")
        self.assertEqual(get_memory().hicache_write_policy, "write_through")
        self.assertEqual(
            get_context().resolved_server_args_dict()["hicache_storage_backend"],
            "file",
        )
        self.assertIsNone(self.server_args.hicache_storage_backend)

    def test_rejected_sidecar_stops_the_storage_workers(self):
        from sglang.srt.mem_cache.hicache_storage import PoolName
        from sglang_tpu.tpu_dma_hybrid_cache_controller import (
            TpuDMAHybridCacheController,
        )

        self._scheduler(hicache_storage_backend=None)
        cc = TpuDMAHybridCacheController.__new__(TpuDMAHybridCacheController)
        cc.enable_storage = False
        cc.host_memory_mode = "cache"
        cc.pp_prefetch_command_group = None
        cc.prefetch_hits_sync_groups = []
        cc.prefetch_completion_sync_groups = []
        cc.storage_host_pool = SimpleNamespace(layout="page_first_direct")
        cc.mem_pool_host = SimpleNamespace(entry_map={}, logical_size=1024)
        cc.page_size = 256
        cc.storage_stop_event = threading.Event()
        cc._create_sync_groups = Mock(return_value=[])
        cc.pp_prefetch_state_lock = threading.Lock()
        cc.pp_prefetch_states = {}
        cc.pp_prefetch_decisions = {}
        cc._stop_storage_threads = Mock()
        cc._destroy_sync_groups = Mock()
        cc._start_storage_threads = Mock()
        cc._generate_storage_config = Mock(
            return_value=SimpleNamespace(is_mla_model=False, extra_config={})
        )
        backend = Mock()
        backend.register_mem_host_pool_v2.side_effect = ValueError("invalid sidecar")
        entry = SimpleNamespace(host_pool=object(), name=PoolName.SWA)
        with patch(
            "sglang.srt.mem_cache.storage.StorageBackendFactory.create_backend",
            return_value=backend,
        ):
            with self.assertRaisesRegex(ValueError, "invalid sidecar"):
                cc.attach_storage_backend("dynamic", host_pools=[entry])
        self.assertFalse(cc.enable_storage)
        self.assertIsNone(cc.storage_backend)
        cc._start_storage_threads.assert_called_once()
        cc._stop_storage_threads.assert_called()

    def test_runtime_gcs_attach_reaches_the_scheduler(self):
        from sglang_tpu.hooks.hicache_gcs import attach_gcs_hicache

        scheduler = self._scheduler(hicache_storage_backend=None)
        scheduler.tree_cache.cache_controller = SimpleNamespace(storage_backend=None)
        request = AttachHiCacheStorageReqInput(
            hicache_storage_backend="gcs",
            hicache_storage_backend_extra_config_json='{"gcs_uri": "gs://example/kv"}',
        )
        result = attach_gcs_hicache(lambda _scheduler, req: req, scheduler, request)
        self.assertIs(result, request)

    def test_runtime_gcs_attach_keeps_a_different_active_backend(self):
        from sglang_tpu.hooks.hicache_gcs import attach_gcs_hicache

        scheduler = self._scheduler(hicache_storage_backend=None)
        scheduler.tree_cache.cache_controller = SimpleNamespace(
            storage_backend=object()
        )
        request = AttachHiCacheStorageReqInput(
            hicache_storage_backend="gcs",
            hicache_storage_backend_extra_config_json='{"gcs_uri": "gs://example/kv"}',
        )
        out = attach_gcs_hicache(
            lambda *_: self.fail("attach replaced the active backend"),
            scheduler,
            request,
        )
        self.assertFalse(out.success)

    def test_runtime_gcs_attach_is_rejected_on_decode(self):
        from sglang_tpu.hooks.hicache_gcs import attach_gcs_hicache

        scheduler = self._scheduler(hicache_storage_backend=None)
        scheduler.disaggregation_mode = DisaggregationMode.DECODE
        request = AttachHiCacheStorageReqInput(
            hicache_storage_backend="gcs",
            hicache_storage_backend_extra_config_json='{"gcs_uri": "gs://example/kv"}',
        )
        out = attach_gcs_hicache(
            lambda *_: self.fail("decode attach reached the scheduler"),
            scheduler,
            request,
        )
        self.assertFalse(out.success)

    def test_detach_clears_the_backend_for_the_same_readers(self):
        scheduler = self._scheduler(hicache_storage_backend="file")
        scheduler.enable_hicache_storage = True

        out = scheduler.detach_hicache_storage_wrapped(DetachHiCacheStorageReqInput())

        self.assertTrue(out.success)
        self.assertIsNone(get_memory().hicache_storage_backend)
        self.assertIsNone(
            get_context().resolved_server_args_dict()["hicache_storage_backend"]
        )
        # The record is not written any more: the attach is a declaration on
        # it and the detach is a bag override (asserted above), so the two are
        # meant to differ here.
        self.assertEqual(
            resolution_result(self.server_args, "hicache_storage_backend"), "file"
        )


if __name__ == "__main__":
    unittest.main()
