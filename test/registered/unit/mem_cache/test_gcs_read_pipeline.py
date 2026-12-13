"""Check queued page lookups, batched FULL/SWA reads and acknowledgement order."""

import threading
import time
import unittest
from concurrent.futures import Future
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import gcs_test_utils as gcs_utils
import torch
from typing_extensions import override

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.hicache_storage import (
    STORAGE_BATCH_SIZE,
    PoolName,
    PoolTransfer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import tpu_dma_hybrid_cache_controller as hybrid_controller
from sglang_tpu.hicache.gcs import restore
from sglang_tpu.hicache.gcs.backend import HiCacheGCS
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PAGE_SIZE = 4


class TestQueuedExistenceCheck(gcs_utils.GcsStoreFixture, CustomTestCase):
    @override
    def setUp(self):
        super().setUp()
        self.controller = TpuDMAHybridCacheController.__new__(
            TpuDMAHybridCacheController
        )
        self.controller.storage_backend = self.store()[0]
        self.addCleanup(self.controller.storage_backend.close)
        self.controller.page_size = _PAGE_SIZE
        self.controller.prefetch_queue = Queue()
        self.handle = SimpleNamespace(rid="same-id")
        self.pools = [PoolTransfer(name=PoolName.SWA)]

    @patch(
        "sglang.srt.mem_cache.utils.get_native_hash",
        side_effect=lambda ids, *_: [str(ids[0])],
    )
    def test_each_prefetch_owns_and_consumes_its_exists_future_once(self, _hash):
        controller = self.controller
        for i in range(2):
            op = controller.prefetch(
                self.handle, [i] * _PAGE_SIZE, extra_pools=self.pools
            )
            op.exists_future.result(timeout=5)
        for _ in range(2):
            op = controller.prefetch_queue.get_nowait()
            self.assertEqual(controller._storage_hit_query(op), ([], 0))
            self.assertIsNone(op.exists_future)
        self.assertEqual(self.client.exists_calls, 2)

    def test_termination_cancels_queued_work_and_ineligible_requests_skip_it(self):
        controller = self.controller
        tokens = [1] * _PAGE_SIZE
        future = Future()
        with patch.object(
            controller.storage_backend, "batch_exists_async", return_value=future
        ) as start:
            controller.prefetch(self.handle, tokens)
            controller.prefetch(
                self.handle, tokens, extra_pools=self.pools, assume_stored=True
            )
            op = controller.prefetch(self.handle, tokens, extra_pools=self.pools)
            start.assert_called_once()
        op.mark_terminate()
        self.assertTrue(future.cancelled())
        self.assertIsNone(op.exists_future)


class TestWholePromptRead(CustomTestCase):
    """A prompt longer than one 128-page window is read with one native call."""

    def transfer(self, pages, read_success=None):
        """Collect cumulative page counts and native reads from the TPU restore path."""
        batch = STORAGE_BATCH_SIZE
        keys = [f"k{i}" for i in range(pages)]
        read_success = [True] * pages if read_success is None else read_success
        calls = []

        def batch_get_direct(pool, hash_values, host_indices):
            calls.append((len(hash_values), host_indices.numel()))
            return list(read_success)

        backend = MagicMock(spec=HiCacheGCS)
        backend.batch_get_direct.side_effect = batch_get_direct
        controller = TpuDMAHybridCacheController.__new__(TpuDMAHybridCacheController)
        controller.storage_backend = backend
        controller.storage_host_pool = MagicMock()
        controller.storage_stop_event = threading.Event()
        controller.page_size = _PAGE_SIZE
        acks = []
        controller.prefetch_sync_queue = SimpleNamespace(
            put=lambda ack: acks.append(ack.completed_tokens // _PAGE_SIZE)
        )
        operation = SimpleNamespace(
            request_id="r",
            hash_value=keys,
            host_indices=torch.arange(pages * _PAGE_SIZE),
            prefix_keys=None,
            pool_transfers=None,
            is_terminated=lambda: False,
            sidecar_hash_values=None,
        )
        controller._page_transfer_with_stable_layout(operation)
        self.assertEqual(len(acks), -(-pages // batch))
        return acks, calls

    def test_one_native_read_serves_every_window_with_the_same_acks(self):
        batch = STORAGE_BATCH_SIZE
        pages = batch * 2 + 5
        acks, calls = self.transfer(pages)
        self.assertEqual(calls, [(pages, pages * _PAGE_SIZE)])
        self.assertEqual(acks, [batch, 2 * batch, pages])

    def test_a_missing_page_ends_the_hit_in_its_window(self):
        batch = STORAGE_BATCH_SIZE
        pages = batch * 3
        read_success = [True] * pages
        read_success[batch + 7] = False
        acks, calls = self.transfer(pages, read_success=read_success)
        self.assertEqual(len(calls), 1)
        self.assertEqual(acks, [batch, batch + 7, batch + 7])


class TestGroupedRestore(CustomTestCase):
    def _prepare(self, result):
        from sglang.srt.mem_cache.hicache_storage import (
            PoolHitPolicy,
            PoolName,
            PoolTransfer,
        )

        backend = MagicMock(spec=HiCacheGCS)
        backend.registered_pools = {PoolName.SWA: MagicMock(page_size=_PAGE_SIZE)}
        backend.batch_read_full_and_swa.return_value = result
        transfer = PoolTransfer(
            name=PoolName.SWA,
            keys=["b"],
            host_indices=torch.arange(_PAGE_SIZE),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        operation = SimpleNamespace(
            pool_transfers=[transfer],
            hash_value=["a", "b"],
            host_indices=torch.arange(2 * _PAGE_SIZE),
            sidecar_hash_values=None,
            is_terminated=lambda: False,
        )
        operation.prefix_keys = None
        operation.request_id = "r"
        return backend, operation

    def _restore(self, backend, op):
        controller = TpuDMAHybridCacheController.__new__(TpuDMAHybridCacheController)
        controller.storage_backend = backend
        controller.storage_host_pool = object()
        controller.storage_stop_event = threading.Event()
        controller.page_size = _PAGE_SIZE
        controller.prefetch_sync_queue = Queue()
        with patch.object(
            hybrid_controller.HybridCacheController, "_page_transfer_with_stable_layout"
        ) as fallback:
            controller._page_transfer_with_stable_layout(op)
        return list(controller.prefetch_sync_queue.queue), fallback

    def test_one_read_supplies_full_and_swa_acks(self):
        for success in (True, False):
            backend, op = self._prepare(([True, True], [success]))
            op.pool_transfers[0].keys = ["stale"]
            acks, fallback = self._restore(backend, op)
            fallback.assert_not_called()
            backend.batch_read_full_and_swa.assert_called_once()
            backend.batch_get_direct.assert_not_called()
            backend.batch_get_v2.assert_not_called()
            self.assertEqual(op.pool_transfers[0].keys, ["b"])
            full, swa = acks
            self.assertEqual(full.completed_tokens, 2 * _PAGE_SIZE)
            self.assertEqual(swa.pool_hits, {PoolName.SWA: int(success)})

    def test_a_short_full_read_discards_successful_swa_pages(self):
        backend, op = self._prepare(([True, False], [True]))
        acks, fallback = self._restore(backend, op)
        fallback.assert_not_called()
        full, swa = acks
        self.assertEqual(full.completed_tokens, _PAGE_SIZE)
        self.assertEqual(swa.pool_hits, {})

    def test_cancelled_during_read_still_acknowledges_all_windows_and_swa(self):
        backend, op = self._prepare(None)
        op.hash_value = ["k"] * (STORAGE_BATCH_SIZE + 1)
        op.host_indices = torch.arange(len(op.hash_value) * _PAGE_SIZE)

        def cancel(*args):
            op.is_terminated = lambda: True
            return [True] * len(op.hash_value), [True]

        backend.batch_read_full_and_swa.side_effect = cancel
        acks, fallback = self._restore(backend, op)
        fallback.assert_not_called()
        first, second, swa = acks
        self.assertEqual((first.completed_tokens, second.completed_tokens), (0, 0))
        self.assertEqual(swa.pool_hits, {})

    def test_empty_pool_list_still_requires_a_sidecar_ack(self):
        backend, op = self._prepare(None)
        op.pool_transfers = []
        backend.batch_get_direct.return_value = [True, True]
        acks, fallback = self._restore(backend, op)
        fallback.assert_not_called()
        full, sidecar = acks
        self.assertEqual(full.completed_tokens, 2 * _PAGE_SIZE)
        self.assertEqual(sidecar.pool_hits, {})

    def test_fallback_never_publishes_duplicate_acks(self):
        for mode in ("declined", "failed", "unsupported", "full_only"):
            with self.subTest(mode):
                backend, op = self._prepare(None)
                if mode == "failed":
                    backend.batch_read_full_and_swa.side_effect = RuntimeError("read")
                elif mode == "unsupported":
                    op.is_pp_broadcast = True
                elif mode == "full_only":
                    op.pool_transfers = None
                    backend.batch_get_direct.return_value = None
                acks, fallback = self._restore(backend, op)
                self.assertEqual(acks, [])
                fallback.assert_called_once_with(op)


class TestSwaBatchGate(CustomTestCase):
    """The real gate: which restores read the SWA tail beside the FULL pages."""

    def gate(
        self,
        hash_value=("k0", "k1", "k2", "k3"),
        swa_pages=2,
        transfer_changes=None,
        **changes,
    ):
        from sglang.srt.mem_cache.hicache_storage import (
            PoolHitPolicy,
            PoolName,
            PoolTransfer,
        )

        transfer = PoolTransfer(
            name=PoolName.SWA,
            keys=["stale"] * swa_pages,
            host_indices=torch.arange(swa_pages * _PAGE_SIZE),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        for name, value in (transfer_changes or {}).items():
            setattr(transfer, name, value)
        operation = SimpleNamespace(
            pool_transfers=[transfer],
            hash_value=list(hash_value),
            sidecar_hash_values=None,
            is_terminated=lambda: False,
        )
        pool = SimpleNamespace(
            page_size=_PAGE_SIZE, size_per_token=1024, direct_read_target=object()
        )
        controller = TpuDMAHybridCacheController.__new__(TpuDMAHybridCacheController)
        controller.storage_backend = SimpleNamespace(
            registered_pools={transfer.name: pool}
        )
        controller.storage_stop_event = threading.Event()
        for name, value in changes.items():
            target = controller if hasattr(controller, name) else operation
            setattr(target, name, value)
        return (
            restore._swa_batch_transfer(
                operation, controller.storage_backend, controller.storage_stop_event
            ),
            transfer,
        )

    def test_an_eligible_restore_reads_the_last_keys_of_the_prompt(self):
        result, transfer = self.gate()
        self.assertEqual(result.keys, ["k2", "k3"])
        self.assertIs(result.host_indices, transfer.host_indices)

    def test_every_other_restore_reads_sequentially(self):
        from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName

        stopped = threading.Event()
        stopped.set()
        for reason, changes in {
            "terminated": {"is_terminated": lambda: True},
            "storage stopped": {"storage_stop_event": stopped},
            "pp broadcast": {"is_pp_broadcast": True},
            "sidecar keys": {"sidecar_hash_values": ["x"]},
            "no transfer": {"pool_transfers": []},
        }.items():
            with self.subTest(reason):
                self.assertIsNone(self.gate(**changes)[0])
        for reason, changes in {
            "not the SWA pool": {"name": PoolName.KV},
            "trimmed head": {"indices_from_pool": [0]},
            "not trailing": {"hit_policy": PoolHitPolicy.ALL_PAGES},
            "no keys": {"keys": []},
            "no host indices": {"host_indices": None},
            "index count mismatch": {"host_indices": torch.arange(_PAGE_SIZE)},
            "indices off the cpu": {
                "host_indices": torch.arange(2 * _PAGE_SIZE, device="meta")
            },
        }.items():
            with self.subTest(reason):
                self.assertIsNone(self.gate(transfer_changes=changes)[0])
        with self.subTest("no SWA pool registered"):
            self.assertIsNone(
                self.gate(storage_backend=SimpleNamespace(registered_pools={}))[0]
            )
        with self.subTest("pool cannot be read in place"):
            pool = SimpleNamespace(page_size=_PAGE_SIZE, size_per_token=1024)
            backend = SimpleNamespace(registered_pools={PoolName.SWA: pool})
            self.assertIsNone(self.gate(storage_backend=backend)[0])


class TestRestoreScheduler(CustomTestCase):
    """Parallel IO workers publish each operation's acks in dequeue order."""

    def run_io(self, ops, workers=4):
        """Runs the IO loop over `ops` = [(rid, pages, delay, fail, terminated)]; returns
        (acks as (rid, completed pages | "done"), the error that ended the loop)."""
        batch = STORAGE_BATCH_SIZE
        backend = MagicMock(spec=HiCacheGCS)
        backend.restore_workers = workers
        controller = TpuDMAHybridCacheController.__new__(TpuDMAHybridCacheController)
        controller.storage_backend = backend
        controller.storage_stop_event = threading.Event()
        controller.page_size = _PAGE_SIZE
        controller.prefetch_buffer = Queue()
        controller.prefetch_sync_queue = Queue()
        backend.metrics = None
        controller.pp_prefetch_command_thread = None
        running, peak = set(), [0]
        lock = threading.Lock()

        def page_get(operation, hash_values, host_indices, extra_info=None):
            with lock:
                running.add(operation.request_id)
                peak[0] = max(peak[0], len(running))
            time.sleep(operation.delay)
            with lock:
                running.discard(operation.request_id)
            if operation.fail:
                raise RuntimeError("backend down")
            return 0 if operation.is_terminated() else len(hash_values)

        controller.page_get_func = page_get
        controller._page_transfer = lambda op: HiCacheController._page_transfer(
            controller, op
        )
        with patch.object(
            hybrid_controller.HybridCacheController, "_start_storage_worker_threads"
        ):
            controller._start_storage_worker_threads()
        for rid, pages, delay, fail, terminated in ops:
            controller.prefetch_buffer.put(
                SimpleNamespace(
                    request_id=rid,
                    hash_value=[f"{rid}{i}" for i in range(pages)],
                    host_indices=torch.arange(pages * _PAGE_SIZE),
                    prefix_keys=None,
                    pool_transfers=[],
                    delay=delay,
                    fail=fail,
                    is_terminated=lambda t=terminated: t,
                )
            )
        error = []

        def io():
            try:
                controller.prefetch_io_aux_func()
            except Exception as exc:
                error.append(exc)

        thread = threading.Thread(target=io)
        thread.start()
        # The stop event ends backend reads, so stop only after every transfer is done.
        time.sleep(sum(op[2] * (1 + op[1] // batch) for op in ops) + 0.3)
        controller.storage_stop_event.set()
        thread.join(10)
        self.assertFalse(thread.is_alive())
        acks = []
        while not controller.prefetch_sync_queue.empty():
            ack = controller.prefetch_sync_queue.get()
            acks.append(
                (
                    ack.rid,
                    "done" if ack.completed_req else ack.completed_tokens // _PAGE_SIZE,
                )
            )
        self.batch, self.peak = batch, peak[0]
        return acks, error[0] if error else None

    def test_acks_follow_dequeue_order_while_transfers_overlap(self):
        batch = STORAGE_BATCH_SIZE
        acks, error = self.run_io(
            [
                ("a", batch + 1, 0.3, False, False),
                ("b", 1, 0.0, False, False),
                ("c", 2, 0.1, False, False),
            ]
        )
        self.assertIsNone(error)
        self.assertEqual(
            acks,
            [
                ("a", batch),
                ("a", batch + 1),
                ("a", "done"),
                ("b", 1),
                ("b", "done"),
                ("c", 2),
                ("c", "done"),
            ],
        )
        self.assertGreater(self.peak, 1)

    def test_an_aborted_operation_still_sends_every_ack(self):
        batch = STORAGE_BATCH_SIZE
        acks, error = self.run_io(
            [("a", batch + 1, 0.1, False, True), ("b", 1, 0.0, False, False)]
        )
        self.assertIsNone(error)
        self.assertEqual(
            acks, [("a", 0), ("a", 0), ("a", "done"), ("b", 1), ("b", "done")]
        )

    def test_a_backend_failure_counts_as_a_miss_and_the_worker_goes_on(self):
        acks, error = self.run_io(
            [("a", 2, 0.1, True, False), ("b", 1, 0.0, False, False)]
        )
        self.assertIsNone(error)
        self.assertEqual(acks, [("a", 0), ("a", "done"), ("b", 1), ("b", "done")])

    def test_one_worker_keeps_the_base_loop(self):
        acks, error = self.run_io(
            [("a", 2, 0.1, False, False), ("b", 1, 0.0, False, False)], workers=1
        )
        self.assertIsNone(error)
        self.assertEqual(acks, [("a", 2), ("a", "done"), ("b", 1), ("b", "done")])
        self.assertEqual(self.peak, 1)


if __name__ == "__main__":
    unittest.main()
