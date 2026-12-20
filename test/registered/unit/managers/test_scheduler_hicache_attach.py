"""Runtime HiCache attach/detach lands on the config bags.

The attach RPC used to mutate the scheduler's ServerArgs so the readback would
show the change; the namespace readers never saw it. Both now go through
get_context().override, so get_memory() and the resolved-config readback agree
and the published instance stays as the launcher left it.
"""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.managers.io_struct import (
    AttachHiCacheStorageReqInput,
    ClearHiCacheReqInput,
    ClearHiCacheReqOutput,
    DetachHiCacheStorageReqInput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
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
        scheduler.is_fully_idle = lambda: True
        scheduler.tree_cache = SimpleNamespace(
            attach_storage_backend=lambda **kwargs: (True, "attached"),
            detach_storage_backend=lambda: (True, "detached"),
        )
        return scheduler

    def test_clear_propagates_explicit_failure_and_legacy_success(self):
        scheduler = self._scheduler(hicache_storage_backend="dynamic")
        controller = object.__new__(HybridCacheController)
        controller.enable_storage = True
        controller.storage_backend = Mock()
        scheduler.tree_cache.clear_storage_backend = controller.clear_storage_backend

        controller.storage_backend.clear.return_value = False
        reply = scheduler.clear_hicache_storage_wrapped(ClearHiCacheReqInput())
        self.assertFalse(reply.success)

        controller.storage_backend.clear.return_value = None
        reply = scheduler.clear_hicache_storage_wrapped(ClearHiCacheReqInput())
        self.assertTrue(reply.success)

    def test_clear_rejects_partial_success_across_ranks(self):
        from sglang.srt.entrypoints import http_server

        manager = TokenizerControlMixin()
        manager.auto_create_handle_loop = Mock()
        manager.clear_hicache_storage_communicator = AsyncMock(
            return_value=[
                ClearHiCacheReqOutput(success=True),
                ClearHiCacheReqOutput(success=False),
            ]
        )
        with patch.object(
            http_server, "_global_state", SimpleNamespace(tokenizer_manager=manager)
        ):
            response = asyncio.run(http_server.clear_hicache_storage_backend())

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"failed", response.body)

        manager.clear_hicache_storage_communicator.return_value = [
            ClearHiCacheReqOutput(success=True)
        ]
        self.assertTrue(asyncio.run(manager.clear_hicache_storage()).success)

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
