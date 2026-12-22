"""CPU lifecycle tests for immutable, rank-agreed HiCache publications."""

import threading
import unittest
from array import array
from contextlib import nullcontext
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from parameterized import parameterized

from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, InsertParams
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    WholePrefixStorage,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture, match_prefix

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 2
TOKENS = array("q", range(8))
GENERATION = bytes.fromhex("0000ffff123456789abcdef0ffffffff")


class TestWholePrefixStorage(unittest.TestCase):
    def setUp(self):
        self.backend = Mock(spec=WholePrefixStorage)
        cc = self.cc = HybridCacheController.__new__(HybridCacheController)
        cc.page_size = PAGE
        cc.storage_backend = self.backend
        cc.storage_stop_event = threading.Event()
        cc.prefetch_hits_sync_groups = []
        cc.prefetch_completion_sync_groups = []
        cc._host_pool_schemas = []
        cc.mem_pool_host = SimpleNamespace(
            entry_map={PoolName.KV: None, PoolName.SWA: None}, layout_lease=nullcontext
        )
        cc.prefetch_queue = Queue()
        cc.prefetch_hit_queue = Queue()
        cc.prefetch_sync_queue = Queue()
        cc.backup_queue = Queue()
        self.handle = CacheRequestHandle("request", 0)
        self.swa = PoolTransfer(
            PoolName.SWA,
            keys=["last"],
            host_indices=torch.arange(PAGE),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )

    def _query(self, publications, *, cancelled=False, peer=None):
        self.backend.query_publications.return_value = publications
        op = self.cc.prefetch(
            self.handle, RadixKey(TOKENS), extra_pools=[self.swa], assume_stored=True
        )
        if cancelled:
            op.mark_terminate()
        votes = []

        def reduce(vote, kind, groups):
            self.assertEqual(kind, torch.distributed.ReduceOp.MIN)
            votes.append(vote.clone())
            if peer is not None:
                torch.minimum(vote, peer, out=vote)

        self.cc._all_reduce = reduce
        self._run_query_worker()
        self.assertIs(self.cc.prefetch_hit_queue.get_nowait(), op)
        self.assertEqual(len(votes), 1)
        return op, votes[0]

    def _run_query_worker(self):
        # Stop the real worker after exactly one query, even if the vote regresses.
        enqueue = self.cc.prefetch_hit_queue.put

        def stop_after_query(op):
            enqueue(op)
            self.cc.storage_stop_event.set()

        with patch.object(self.cc.prefetch_hit_queue, "put", stop_after_query):
            self.cc.prefetch_thread_func()
        self.cc.storage_stop_event.clear()

    def test_longest_common_generation_and_trailing_window(self):
        peer = {2: GENERATION, 3: bytes(16), 4: b"A" * 16}
        _, peer_vote = self._query(peer)
        op, _ = self._query({1: bytes(16), 2: GENERATION, 4: b"B" * 16}, peer=peer_vote)
        self.assertEqual(op.publication_id, GENERATION)
        self.assertEqual(op.storage_hit_count, 2 * PAGE)
        self.assertEqual(op.hash_value, op.all_hash_values[:2])
        op.host_indices = torch.arange(2 * PAGE)
        self.backend.restore_prefix.return_value = True
        self.cc._page_transfer(op)
        generation, (full, swa) = self.backend.restore_prefix.call_args.args
        self.assertEqual(generation, GENERATION)
        self.assertEqual(full.keys, op.hash_value)
        self.assertEqual(swa.keys, op.hash_value[-1:])
        ack = self.cc.prefetch_sync_queue.get_nowait()
        self.assertEqual(
            (ack.completed_tokens, ack.pool_hits), (2 * PAGE, {PoolName.SWA: 1})
        )

    @parameterized.expand(["cancelled", "error", "malformed", "missing"])
    def test_missing_vote_cannot_match_zero_generation(self, reason):
        _, peer = self._query({4: bytes(16)})
        self.backend.query_publications.reset_mock()
        if reason == "error":
            self.backend.query_publications.side_effect = OSError("query failed")
        publications = {4: b"short"} if reason == "malformed" else {}
        op, _ = self._query(publications, cancelled=reason == "cancelled", peer=peer)
        if reason == "cancelled":
            self.backend.query_publications.assert_not_called()
        self.assertEqual(op.storage_hit_count, 0)
        self.assertIsNone(op.publication_id)
        self.assertEqual(op.hash_value, [])

    @parameterized.expand(["cancelled", "error", "missing", "peer_failed"])
    def test_failed_restore_keeps_both_ack_reductions(self, reason):
        op, _ = self._query({4: GENERATION})
        op.host_indices = torch.arange(len(TOKENS))
        self.backend.restore_prefix.return_value = reason == "peer_failed"
        if reason == "error":
            self.backend.restore_prefix.side_effect = OSError("missing SWA")
        if reason == "cancelled":
            op.mark_terminate()
        self.cc._page_transfer(op)
        ack = self.cc.prefetch_sync_queue.get_nowait()
        self.assertTrue(self.cc.prefetch_sync_queue.empty())
        self.assertEqual(
            ack.completed_tokens, len(TOKENS) if reason == "peer_failed" else 0
        )
        if reason == "cancelled":
            self.backend.restore_prefix.assert_not_called()

        def reduce(vote, kind, groups):
            self.assertEqual(kind, torch.distributed.ReduceOp.MIN)
            vote.zero_()

        self.cc._all_reduce = Mock(side_effect=reduce)
        self.cc._reduce_prefetch_ack(ack)
        self.assertEqual(self.cc._all_reduce.call_count, 2)
        self.assertEqual(ack.completed_tokens, 0)
        self.assertEqual(ack.pool_hits[PoolName.SWA], 0)

    @parameterized.expand([(True,), (False,)])
    def test_backup_only_credits_a_committed_generation(self, committed):
        self.backend.publish_prefix.return_value = committed
        self.swa.keys = ["b"]
        self.cc.write_storage(
            torch.arange(4),
            TOKENS[:4],
            ["a", "b"],
            extra_pools=[self.swa],
            publication_id=GENERATION,
        )
        self.backend.publish_prefix.assert_not_called()
        op = self.cc.backup_queue.get_nowait()
        self.cc._page_backup(op)
        generation, (full, swa) = self.backend.publish_prefix.call_args.args
        self.assertEqual(generation, GENERATION)
        self.assertEqual(full.keys, ["a", "b"])
        self.assertIs(swa, self.swa)
        self.assertEqual(op.completed_tokens, 4 if committed else 0)

    def _cache(self, **kwargs):
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            cache, allocator, _ = build_fixture(
                CacheConfig(page_size=PAGE, **kwargs), tree_core_backend="python"
            )
        cache.cache_controller = self.cc
        cache.enable_storage = True
        cache.prefetch_threshold = PAGE
        self.cc.pp_prefetch_command_group = None
        self.cc.prefetch_tokens_occupied = 0
        self.cc.prefetch_rate_limited = lambda: False
        return cache, allocator

    def test_failed_get_returns_full_and_swa_staging(self):
        cache, _ = self._cache(
            components=(ComponentType.FULL, ComponentType.SWA),
            sliding_window_size=2 * PAGE,
        )
        cc = self.cc
        cc.prefetch_buffer = Queue()
        cc.ack_prefetch_queue = Queue()
        cc.ack_backup_queue = Queue()
        cc.host_mem_release_queue = Queue()
        cc.extra_host_mem_release_queues = {PoolName.SWA: Queue()}
        released = []
        host = cc.mem_pool_host
        host.page_size = PAGE
        host.free = lambda rows, pool=PoolName.KV: released.append(
            (pool, rows.tolist())
        )
        swa_pool = SimpleNamespace(page_size=PAGE, alloc=lambda n: torch.arange(n) + 10)
        cache.components[ComponentType.SWA]._swa_kv_pool_host = swa_pool
        host.entry_map[PoolName.SWA] = SimpleNamespace(
            host_pool=swa_pool, is_primary_index_anchor=False
        )
        cc.allocate_storage_hit = lambda op, n, **kwargs: (torch.arange(n), n)

        def drain():
            cache._drain_storage_control_queues_impl(
                None, None, None, None, {PoolName.SWA: None}, log_metrics=False
            )

        cache.prefetch_from_storage(self.handle, cache.root_node_handle(), TOKENS)
        self.backend.query_publications.return_value = {3: GENERATION}
        self._run_query_worker()
        hashes, (swa,) = self.backend.query_publications.call_args.args
        self.assertEqual(swa.keys, ["__placeholder__"] * 2)
        self.assertIsNone(swa.host_indices)
        drain()
        self.backend.restore_prefix.side_effect = OSError("SWA missing")
        cc._io_thread_should_run = lambda: not cc.prefetch_buffer.empty()
        cc._sync_thread_should_run = lambda: not cc.prefetch_sync_queue.empty()
        cc.prefetch_io_aux_func()
        self.backend.restore_prefix.assert_called_once()
        self.assertEqual(swa.keys, hashes[1:3])
        cc.prefetch_sync_thread_func()
        drain()
        self.assertCountEqual(
            released,
            [(PoolName.KV, list(range(6))), (PoolName.SWA, list(range(10, 14)))],
        )
        self.assertNotIn(self.handle, cache.ongoing_prefetch)
        self.assertEqual(cc.prefetch_tokens_occupied, 0)
        self.assertEqual(match_prefix(cache, TOKENS).host_hit_length, 0)

    def test_prefill_never_extends_or_grafts_a_publication(self):
        cache, allocator = self._cache()
        self.cc.append_host_mem_release = Mock()
        root = cache.root_node_handle()
        cache.prefetch_from_storage(
            self.handle, root, TOKENS, matched_prefix_tokens=TOKENS[:2]
        )
        cache.prefetch_from_storage(self.handle, root, TOKENS, last_hash="prior")
        self.assertTrue(self.cc.prefetch_queue.empty())
        cache.prefetch_from_storage(self.handle, root, TOKENS, storage_hit_end=2)
        op = self.cc.prefetch_queue.get_nowait()
        self.assertFalse(op.assume_stored)
        self.assertEqual(len(op.token_ids), len(TOKENS))
        # Another request publishes a local prefix while the remote read runs.
        cache.insert(InsertParams(key=RadixKey(TOKENS[:4]), value=allocator.alloc(4)))
        match = match_prefix(cache, TOKENS)
        cache.prefetch_from_storage(
            CacheRequestHandle("suffix", 0), match.last_device_node, TOKENS[4:]
        )
        self.assertTrue(self.cc.prefetch_queue.empty())
        cache.write_backup_storage(match.last_device_node)
        self.assertTrue(self.cc.backup_queue.empty())
        self.assertFalse(cache.tree_core.can_insert_whole_prefix(RadixKey(TOKENS)))
        self.assertTrue(
            cache.tree_core.can_insert_whole_prefix(
                RadixKey(TOKENS, cache_salt="other")
            )
        )
        op.host_indices = torch.arange(len(TOKENS))
        op.hash_value = ["a", "b", "c", "d"]
        op.completed_tokens = len(TOKENS)
        cache.ongoing_prefetch[self.handle] = cache.ongoing_prefetch[
            self.handle
        ]._replace(host_indices=op.host_indices)
        cache._handle_prefetch_result(op)
        self.assertEqual(cache.pop_prefetch_loaded_tokens(self.handle), 0)
        self.cc.append_host_mem_release.assert_called_once()
        self.assertTrue(
            torch.equal(
                self.cc.append_host_mem_release.call_args.kwargs["host_indices"],
                op.host_indices,
            )
        )
        self.assertEqual(match_prefix(cache, TOKENS).host_hit_length, 0)


if __name__ == "__main__":
    unittest.main()
