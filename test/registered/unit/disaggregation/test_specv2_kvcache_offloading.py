"""
Unit tests for _release_finished_req in DecodeKVCacheOffloadManager.

Verifies that over-allocated KV cache slots (from speculative decoding v2)
are correctly freed when a request finishes, preventing GPU memory leaks.

Requires: torch, sglang (run in an environment with sglang installed)
"""

import struct
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from weakref import WeakKeyDictionary as WeakKeyDict

import torch
from parameterized import parameterized

from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
    DecodeKVCacheOffloadManager,
)
from sglang.srt.disaggregation.kv_events import OffloadedState
from sglang.srt.managers.cache_controller import HiCacheAck
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_hash_str, get_storage_hash_str
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=19, suite="base-a-test-cpu")


def _make_mock_req(
    req_pool_idx: int,
    kv_committed_len: int,
    kv_allocated_len: int,
    prefix_len: int = 0,
    rid: int = 0,
    origin_len: int = 0,
):
    """Create a mock Req with the KV cache state needed for testing."""
    req = MagicMock(rid=rid, owner_list=None)
    req.extra_key = None  # base traffic: storage hashes chain from tokens alone
    req.cache_salt = None
    req.origin_input_ids = list(range(origin_len))
    req.kv = ReqKvInfo(
        req_pool_idx=req_pool_idx,
        kv_committed_len=kv_committed_len,
        kv_allocated_len=kv_allocated_len,
    )
    req.prefix_len = prefix_len
    req.owned_kv_len = lambda: req.kv.kv_committed_len
    req.exit_via = None
    return req


class _RecordingAllocator(BaseTokenToKVPoolAllocator):
    """Single-pool double. Subclassing the base routes free_full / free_segment /
    free_segments into free(), so a new free API cannot slip past the recorder."""

    def __init__(self, page_size: int):
        super().__init__(
            size=1024,
            page_size=page_size,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        self.freed = []

    def clear(self):
        self.freed = []

    def alloc(self, need_size: int):
        raise NotImplementedError

    def free(self, free_index: torch.Tensor):
        self.freed.append(free_index.clone())


def _make_manager(pool_size: int, page_size: int = 1):
    """Create a DecodeKVCacheOffloadManager with mock pools for testing."""
    # Build a real req_to_token tensor so indexing works
    req_to_token = torch.arange(pool_size, dtype=torch.int64).unsqueeze(0)

    req_to_token_pool = MagicMock()
    req_to_token_pool.req_to_token = req_to_token

    allocator = _RecordingAllocator(page_size)
    freed_indices = allocator.freed

    tree_cache = MagicMock()
    tree_cache.protected_size_ = 0
    tree_cache.req_to_token_pool = req_to_token_pool
    tree_cache.token_to_kv_pool_allocator = allocator
    tree_cache.logical_page_size = allocator.page_size
    tree_cache.free_kv_row = lambda owner, ranges: BasePrefixCache.free_kv_row(
        tree_cache, owner, ranges
    )
    tree_cache.claim_kv_row.return_value = False

    # Bypass __init__ entirely and set attributes directly
    manager = object.__new__(DecodeKVCacheOffloadManager)
    manager.req_to_token_pool = req_to_token_pool
    manager.token_to_kv_pool_allocator = allocator
    manager.kv_cache = MagicMock()
    manager._unified_window = False
    manager.page_size = page_size
    manager.tree_cache = tree_cache
    manager.offloaded_state = WeakKeyDict()
    manager.ongoing_offload = {}
    manager.ongoing_backup = {}
    manager.offload_inflight = WeakKeyDict()
    manager.offloading_reqs = IndexedReqList(ListKind.PD_OFFLOADING)
    manager.request_retirer = release_only_retirer(tree_cache)

    return manager, freed_indices


class _FinishedEvent:
    def synchronize(self):
        pass


class TestReleaseFinishedReq(unittest.TestCase):
    """Tests for _release_finished_req overallocation cleanup."""

    def setUp(self):
        super().setUp()
        # The release reads the published spec and serving config.
        enter_scope(self, published_topology())

    def test_sharded_page_at_prompt_generation_boundary(self):
        # A 512-token rank-local shard belongs to a 1,024-token storage key.
        pool = MagicMock()
        pool.req_to_token = torch.arange(4096).unsqueeze(0)
        allocator = MagicMock(hands_out_virtual_ids=True)
        tree = MagicMock(page_size=1024)
        controller = MagicMock(get_hash_str=get_hash_str)
        controller.write.side_effect = lambda device_indices, **kw: device_indices
        stack = SimpleNamespace(
            host_pool_group=MagicMock(), cache_controller=controller
        )
        with (
            patch("torch.distributed.get_world_size", return_value=1),
            patch(
                "sglang.srt.disaggregation.decode_kvcache_offload_manager.build_unified_host_stack",
                return_value=stack,
            ) as build,
        ):
            manager = DecodeKVCacheOffloadManager(
                pool, allocator, MagicMock(), tree, MagicMock()
            )
        self.assertEqual(build.call_args.kwargs["params"].page_size, tree.page_size)
        manager._resolve_offload_transfers = lambda ids: (ids, [])

        req = _make_mock_req(0, 4096, 4096, origin_len=1536)
        req.output_ids = list(range(1536, 2048))
        self.assertFalse(manager.offload_kv_cache(req))
        controller.write.assert_not_called()
        req.output_ids.append(2048)
        self.assertTrue(manager.offload_kv_cache(req))
        controller.ack_write_queue = [HiCacheAck(None, _FinishedEvent(), [1])]
        manager._check_offload_progress(1)
        keys = get_storage_hash_str(RadixKey(list(range(2048))), page_size=1024)
        self.assertEqual(
            controller.write_storage.call_args.kwargs["hash_value"], keys[1:]
        )
        self.assertNotIn("publication_id", controller.write_storage.call_args.kwargs)
        self.assertEqual(
            controller.write_storage.call_args.args[1], list(range(1024, 2048))
        )
        req.output_ids.extend(range(2049, 3073))
        self.assertTrue(manager.offload_kv_cache(req))
        controller.ack_write_queue = [HiCacheAck(None, _FinishedEvent(), [2])]
        manager._check_offload_progress(1)
        keys = get_storage_hash_str(RadixKey(list(range(3072))), page_size=1024)
        self.assertEqual(
            controller.write_storage.call_args.kwargs["hash_value"], keys[2:]
        )

    def test_decode_offload_hash_chain_matches_prefill(self):
        """Decode pages must keep the prefill namespace across offload chunks."""
        manager, _ = _make_manager(pool_size=8, page_size=2)
        manager.cache_controller = MagicMock(get_hash_str=get_hash_str)
        tokens = [1, 2, 3, 4, 5, 6]
        for extra_key, cache_salt in [
            (None, None),
            ("lora-a", None),
            (None, "tenant-a"),
            ("lora-a", "tenant-a"),
        ]:
            with self.subTest(extra_key=extra_key, cache_salt=cache_salt):
                namespace = dict(extra_key=extra_key, cache_salt=cache_salt)
                req = SimpleNamespace(**namespace)
                prefix = manager._compute_prefix_hash(req, tokens[:4])
                tail = manager._compute_prefix_hash(req, tokens[4:], prefix[-1])
                self.assertEqual(
                    prefix + tail,
                    get_storage_hash_str(RadixKey(tokens, **namespace), page_size=2),
                )

    def test_reused_rid_does_not_share_offload_lifecycle(self):
        manager, _ = _make_manager(pool_size=32, page_size=4)
        manager.cache_controller = MagicMock()
        manager.cache_controller.get_hash_str.return_value = "prefill_hash"
        manager.cache_controller.write.return_value = torch.arange(
            4, 8, dtype=torch.int64
        )
        manager.decode_host_mem_pool = MagicMock()
        manager.request_counter = 0
        manager.offload_stride = 4

        old_req = _make_mock_req(
            req_pool_idx=0, kv_committed_len=20, kv_allocated_len=20, rid="reused"
        )
        new_req = _make_mock_req(
            req_pool_idx=0, kv_committed_len=20, kv_allocated_len=20, rid="reused"
        )
        for req in (old_req, new_req):
            req.origin_input_ids = [0, 1, 2, 3]
            req.output_ids = [4, 5, 6, 7, 8]
            req.finished.return_value = False

        self.assertTrue(manager.offload_kv_cache(old_req))
        old_req.finished.return_value = True
        manager.finalize_release_on_finish(old_req)

        # A completed request leaves the API before its asynchronous D2H copy
        # necessarily finishes, so a caller can reuse the same rid here.
        self.assertTrue(manager.offload_kv_cache(new_req))
        self.assertIsNot(old_req, new_req)
        self.assertIn(old_req, manager.offloaded_state)
        self.assertIn(new_req, manager.offloaded_state)
        self.assertEqual(manager.offload_inflight[old_req], 1)
        self.assertEqual(manager.offload_inflight[new_req], 1)

        manager.cache_controller.ack_write_queue = [
            HiCacheAck(None, _FinishedEvent(), [1])
        ]
        manager._trigger_backup = MagicMock(return_value="old_last_hash")
        manager._check_offload_progress(1)

        self.assertNotIn(old_req, manager.offloaded_state)
        self.assertNotIn(old_req, manager.offload_inflight)
        self.assertIn(new_req, manager.offloaded_state)
        self.assertEqual(manager.offloaded_state[new_req].inc_len, 4)
        self.assertEqual(manager.offload_inflight[new_req], 1)
        self.assertIn(2, manager.ongoing_offload)

    def test_finished_offload_ack_waits_for_other_inflight_writes(self):
        manager, freed = _make_manager(pool_size=32)
        req = _make_mock_req(
            req_pool_idx=0, kv_committed_len=20, kv_allocated_len=20, rid=3
        )
        req.finished.return_value = True
        manager.offloaded_state[req] = OffloadedState(inc_len=8)
        manager.offload_inflight[req] = 2
        manager.ongoing_offload[8] = (
            req,
            torch.arange(4, 8, dtype=torch.int64),
            [10, 11, 12, 13],
            0.0,
            [],
            None,
        )
        manager.cache_controller = MagicMock()
        manager.cache_controller.ack_write_queue = [
            HiCacheAck(None, _FinishedEvent(), [8])
        ]
        manager._trigger_backup = MagicMock(return_value="last_hash")
        manager.finalize_release_on_finish(req)

        manager._check_offload_progress(1)

        self.assertEqual(freed, [])
        manager.req_to_token_pool.free.assert_not_called()
        self.assertEqual(manager.offload_inflight[req], 1)
        self.assertIn(req, manager.offloading_reqs)

    def test_finished_request_releases_all_committed_slots_after_last_offload_ack(
        self,
    ):
        manager, freed = _make_manager(pool_size=32)
        req = _make_mock_req(
            req_pool_idx=0,
            kv_committed_len=20,
            kv_allocated_len=20,
            rid=4,
            origin_len=4,
        )
        req.finished.return_value = True
        manager.offloaded_state[req] = OffloadedState(inc_len=8)
        manager.offload_inflight[req] = 1
        manager.ongoing_offload[9] = (
            req,
            torch.arange(8, 12, dtype=torch.int64),
            [14, 15, 16, 17],
            0.0,
            [],
            None,
        )
        manager.cache_controller = MagicMock()
        manager.cache_controller.ack_write_queue = [
            HiCacheAck(None, _FinishedEvent(), [9])
        ]
        manager._trigger_backup = MagicMock(return_value="last_hash")
        manager.finalize_release_on_finish(req)

        manager._check_offload_progress(1)

        self.assertNotIn(req, manager.offloading_reqs)
        self.assertEqual(len(freed), 1)
        self.assertTrue(torch.equal(freed[0], torch.arange(0, 20, dtype=torch.int64)))
        manager.req_to_token_pool.free.assert_called_once_with(req)
        self.assertNotIn(req, manager.offloaded_state)
        self.assertNotIn(req, manager.offload_inflight)

    def test_streaming_session_keeps_the_row_of_a_finished_turn(self):
        """A finished offloaded turn is released through the session hook, so a
        streaming session keeps its KV row for the next turn."""
        manager, freed = _make_manager(pool_size=32)
        req = _make_mock_req(req_pool_idx=0, kv_committed_len=20, kv_allocated_len=20)
        req.finished.return_value = True

        def keep_row(req):
            req.kv = ReqKvInfo()  # `req.detach_kv()`: the session's slot keeps the row.
            return True

        manager.tree_cache.claim_kv_row.side_effect = keep_row

        manager.finalize_release_on_finish(req)

        manager.tree_cache.claim_kv_row.assert_called_once_with(req)
        self.assertEqual(freed, [])
        manager.req_to_token_pool.free.assert_not_called()


class TestFinishedPublication(CustomTestCase):
    def setUp(self):
        from sglang_tpu.decode_swa_l3 import TpuSwaDecodeOffloadManager

        super().setUp()
        enter_scope(self, published_topology())
        self.controller = MagicMock(get_hash_str=get_hash_str, ack_write_queue=[])
        self.controller.ack_backup_queue.qsize.return_value = 0
        self.controller.allocate_host_transfers.side_effect = lambda full, sides: (
            full,
            sides,
        )
        self.allocator = SimpleNamespace(
            size_full=32,
            size_swa=64,
            get_kvcache=lambda: None,
            translate_loc_from_full_to_swa=lambda rows: torch.where(
                rows < 12, 0, rows + 8
            ),
        )
        pool = SimpleNamespace(req_to_token=torch.arange(4, 36).reshape(2, 16))

        def init_pools(manager, config):
            manager.decode_host_mem_pool = MagicMock()
            manager.cache_controller = self.controller

        with (
            patch.object(TpuSwaDecodeOffloadManager, "_init_host_pools", init_pools),
            patch("torch.distributed.get_world_size", return_value=1),
        ):
            self.manager = TpuSwaDecodeOffloadManager(
                pool, self.allocator, None, SimpleNamespace(page_size=4), MagicMock()
            )

    def _request(self, row=0):
        req = _make_mock_req(row, 13, 16, origin_len=10)
        req.output_ids = list(range(10, 18))
        req.finished.return_value = True
        req.skip_radix_cache_insert = False
        return req

    def test_delayed_copies_keep_their_own_complete_prefix_publication(self):
        first, second = self._request(0), self._request(1)
        ids = [bytes(range(16)), bytes(range(16, 32))]
        with patch("sglang_tpu.decode_swa_l3.secrets.token_bytes", side_effect=ids):
            self.assertTrue(self.manager.offload_kv_cache(first))
            self.assertTrue(self.manager.offload_kv_cache(second))
        self.manager.finalize_release_on_finish(first)
        self.manager.finalize_release_on_finish(second)
        self.controller.write_storage.assert_not_called()
        first_copy, second_copy = MagicMock(), MagicMock()
        first_copy.query.return_value = False
        second_copy.query.return_value = True
        self.controller.ack_write_queue.extend(
            [HiCacheAck(None, first_copy, [1]), HiCacheAck(None, second_copy, [2])]
        )
        self.manager.check_offload_progress()
        self.controller.write_storage.assert_not_called()
        first_copy.query.return_value = True
        self.manager.check_offload_progress()
        saved = self.controller.write_storage.call_args_list
        self.assertEqual([c.kwargs["publication_id"] for c in saved], ids)
        keys = get_storage_hash_str(RadixKey(list(range(12))), page_size=4)
        self.assertEqual(saved[0].args[1], list(range(12)))
        self.assertEqual(saved[0].kwargs["hash_value"], keys)
        self.assertEqual(saved[0].kwargs["extra_pools"][0].keys, keys[-1:])
        self.assertEqual(self.manager.request_retirer.release.call_count, 2)

    def test_publication_ending_inside_the_prompt_never_appends_output(self):
        req = self._request()
        req.kv.kv_committed_len = 10
        self.allocator.translate_loc_from_full_to_swa = lambda rows: rows
        self.assertTrue(self.manager.offload_kv_cache(req))
        self.controller.ack_write_queue.append(HiCacheAck(None, _FinishedEvent(), [1]))
        self.manager._check_offload_progress(1)
        self.assertEqual(
            self.controller.write_storage.call_args.args[1], list(range(8))
        )

    @parameterized.expand(
        [
            ("full_length", 1, 8, 4),
            ("window_length", 1, 12, 8),
            ("peer_full", 0, 12, 4),
            ("peer_short", 0, 0, 0),
        ]
    )
    def test_any_rank_can_veto_publication(self, _, accepted, full, swa):
        self.manager.tp_world_size = 2

        def peer_vote(vote, op, group):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            peer = [accepted, full, -full, swa, -swa, *([65535] * 8)]
            torch.minimum(vote, torch.tensor(peer), out=vote)

        with (
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.all_reduce", side_effect=peer_vote),
        ):
            self.assertFalse(self.manager.offload_kv_cache(self._request()))
        self.manager.decode_host_mem_pool.free.assert_called_once()
        self.manager.decode_host_mem_pool.release_transfers.assert_called_once()
        self.controller.enqueue_host_write.assert_not_called()

    def test_rank_zero_supplies_the_publication_id(self):
        self.manager.tp_world_size = 2
        identity = bytes.fromhex("ffff0000123456789abcdef0ffeeddcc")

        def peer_vote(vote, op, group):
            self.assertEqual(vote.tolist(), [1, 12, -12, 4, -4] + [65535] * 8)
            vote[5:] = torch.tensor(struct.unpack("<8H", identity))

        with (
            patch("torch.distributed.get_rank", return_value=1),
            patch("torch.distributed.all_reduce", side_effect=peer_vote),
            patch("sglang_tpu.decode_swa_l3.secrets.token_bytes") as random_bytes,
        ):
            self.assertTrue(self.manager.offload_kv_cache(self._request()))
        random_bytes.assert_not_called()
        self.controller.ack_write_queue.append(HiCacheAck(None, _FinishedEvent(), [1]))
        self.manager._check_offload_progress(1)
        self.assertEqual(
            self.controller.write_storage.call_args.kwargs["publication_id"], identity
        )

    @parameterized.expand(
        [
            ("missing_row", 0),
            ("misaligned_page", 5),
            ("out_of_bounds", 36),
            ("duplicate_page", 8),
        ]
    )
    def test_full_row_validation_precedes_dma(self, _, start):
        self.manager.req_to_token_pool.req_to_token[0, :4] = torch.arange(
            start, start + 4
        )
        self.assertFalse(self.manager.offload_kv_cache(self._request()))
        self.controller.allocate_host_transfers.assert_not_called()

    def test_discontinuous_window_rows_veto_the_write(self):
        self.allocator.translate_loc_from_full_to_swa = lambda rows: torch.tensor(
            [0] * 8 + [12, 13, 42, 15]
        )
        self.assertFalse(self.manager.offload_kv_cache(self._request()))
        self.controller.allocate_host_transfers.assert_not_called()

    def test_short_local_request_still_participates_in_the_vote(self):
        self.manager.tp_world_size = 2
        req = self._request()
        req.kv.kv_committed_len = 3
        with (
            patch("torch.distributed.get_rank", return_value=1),
            patch("torch.distributed.all_reduce") as reduce,
        ):
            self.assertFalse(self.manager.offload_kv_cache(req))
        self.assertEqual(reduce.call_count, 1)
        self.assertEqual(reduce.call_args.args[0][0].item(), 0)
        self.controller.allocate_host_transfers.assert_not_called()


class TestSamplingMaskAbortOffload(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def test_abort_waits_for_existing_offload_before_reusing_slots(self):
        """An abort must not recycle slots while a previous D2H copy reads them."""
        for inflight in (False, True):
            with self.subTest(inflight=inflight):
                manager, freed = _make_manager(pool_size=32)
                req = _make_mock_req(0, 20, 20)
                req.multimodal_inputs = None
                req.finished.return_value = True
                manager.req_to_token_pool.free.side_effect = lambda req: setattr(
                    req.kv, "req_pool_idx", None
                )
                processor = SimpleNamespace(decode_offload_manager=manager)
                if inflight:
                    manager.offload_inflight[req] = 1
                    manager.ongoing_offload[1] = (
                        req,
                        torch.arange(4),
                        [1],
                        0.0,
                        [],
                        None,
                    )
                    manager.cache_controller = MagicMock()
                    manager.cache_controller.ack_write_queue = [
                        HiCacheAck(None, _FinishedEvent(), [1])
                    ]
                    manager._trigger_backup = MagicMock(return_value="hash")

                with get_context().override_server_args(
                    disaggregation_decode_enable_offload_kvcache=True,
                    enable_hisparse=False,
                ):
                    SchedulerBatchResultProcessor._handle_sampling_mask_abort(
                        processor, req
                    )

                if inflight:
                    self.assertEqual(freed, [])
                    self.assertEqual(req.kv.req_pool_idx, 0)
                    manager._check_offload_progress(1)
                self.assertEqual(len(freed), 1)
                self.assertTrue(torch.equal(freed[0], torch.arange(20)))
                self.assertIsNone(req.kv.req_pool_idx)


if __name__ == "__main__":
    unittest.main()
