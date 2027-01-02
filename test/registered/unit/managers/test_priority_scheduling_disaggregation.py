import json
import os
import subprocess
import sys
import threading
import unittest
from array import array
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import numpy as np
import torch

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.base import KVPoll  # noqa: E402
from sglang.srt.disaggregation.decode import (  # noqa: E402
    DecodePreallocQueue,
    DecodeRequest,
    SchedulerDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.prefill import (  # noqa: E402
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.transfer_slots import ServedPrefixes, TransferSlots
from sglang.srt.disaggregation.utils import pre_alloc_fill_len
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.lora.lora_manager import LoRAManager  # noqa: E402
from sglang.srt.managers.io_struct import AbortReq  # noqa: E402
from sglang.srt.managers.req_types import FINISH_ABORT  # noqa: E402
from sglang.srt.managers.schedule_batch import (  # noqa: E402
    Req,
    ReqKvInfo,
    ScheduleBatch,
)
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402
from sglang.srt.observability import req_time_stats
from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats
from sglang.srt.runtime_context import get_context, publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    FakeReq,
    decode_queue,
    empty_request_lists,
    leaving_retirer,
    release_only_retirer,
)
from sglang.test.separate_buffer_allocator_double import (
    bind_separate_buffer_capacity,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDisaggregationPriorityQueueing(unittest.TestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _new_scheduler(self, disaggregation_mode: DisaggregationMode) -> Scheduler:
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.disaggregation_mode = disaggregation_mode
        scheduler.enable_priority_scheduling = True
        scheduler.schedule_low_priority_values_first = False
        scheduler.abort_on_priority_when_disabled = False
        scheduler.enable_hierarchical_cache = False
        scheduler.enable_hicache_storage = False
        scheduler.enable_unified_cache_external_linker = False
        scheduler.processed_tokens_counter = 0
        scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        scheduler._prefetch_kvcache = MagicMock()
        scheduler.tree_cache = MagicMock()
        scheduler._abort_on_queued_limit = MagicMock(return_value=False)
        scheduler.invariant_checker = MagicMock()
        scheduler.model_config = SimpleNamespace(num_key_value_heads=8)
        scheduler.disagg_prefill_bootstrap_queue = MagicMock()
        scheduler.disagg_decode_prealloc_queue = MagicMock()
        scheduler.ipc_channels = MagicMock()
        scheduler.rust_server = None
        scheduler.output_streamer = MagicMock()
        scheduler.beam_coordinator = MagicMock()
        scheduler.hisparse_coordinator = None
        scheduler.init_request_retirer()
        return scheduler

    def _new_req(self, priority=None):
        req = MagicMock(owner_list=None)
        req.exit_via = req.send_via = None
        req.kv.holds_kv = req.kv.holds_mamba = False
        req.kv.retraction_backup = None
        req.finished_reason = None
        req.finish_outside_step.side_effect = lambda reason: setattr(
            req, "finished_reason", reason
        )
        req.priority = priority
        req.rid = "req"
        req.output_ids = []
        req.weight_version_events = []
        req.time_stats = MagicMock()
        req.time_stats.trace_ctx = MagicMock()
        return req

    def test_prefill_mode_assigns_default_priority_before_bootstrap_queue(self):
        scheduler = self._new_scheduler(DisaggregationMode.PREFILL)
        req = self._new_req(priority=None)

        scheduler._add_request_to_queue(req)

        self.assertEqual(req.priority, -sys.maxsize - 1)
        scheduler.disagg_prefill_bootstrap_queue.add.assert_called_once_with(req, 8)
        req.time_stats.set_prefill_bootstrap_queue_entry_time.assert_called_once()

    def test_decode_mode_assigns_default_priority_before_prealloc_queue(self):
        scheduler = self._new_scheduler(DisaggregationMode.DECODE)
        req = self._new_req(priority=None)

        scheduler._add_request_to_queue(req)

        self.assertEqual(req.priority, -sys.maxsize - 1)
        scheduler.disagg_decode_prealloc_queue.add.assert_called_once_with(
            req, is_retracted=False
        )
        req.time_stats.set_decode_prealloc_queue_entry_time.assert_called_once()

    def test_decode_probe_records_completion_at_admission_and_preserves_it_on_requeue(
        self,
    ):
        scheduler = self._new_scheduler(DisaggregationMode.DECODE)
        scheduler.health_monitor = SimpleNamespace(completion_seq=7)
        req = self._new_req(priority=0)
        req.rid = f"{HEALTH_CHECK_RID_PREFIX}_probe"
        req.health_check_admission_seq = None

        scheduler._add_request_to_queue(req)

        self.assertEqual(req.health_check_admission_seq, 7)
        scheduler.health_monitor.completion_seq = 8
        scheduler._add_request_to_queue(req, is_retracted=True)
        self.assertEqual(req.health_check_admission_seq, 7)
        self.assertEqual(scheduler.disagg_decode_prealloc_queue.add.call_count, 2)

    def test_decode_retraction_queue_time_excludes_decoding_before_it(self):
        """After a PD-decode retraction, queue_time counts waits, not earlier decoding."""
        scheduler = self._new_scheduler(DisaggregationMode.DECODE)
        req = self._new_req(priority=0)
        stats = SchedulerReqTimeStats(disagg_mode=DisaggregationMode.DECODE)
        req.time_stats = stats
        t0 = 1000.0
        stats.set_wait_queue_entry_time(t0)
        stats.set_forward_entry_time(t0 + 0.1)

        with patch.object(req_time_stats.time, "perf_counter", return_value=t0 + 10.0):
            scheduler._add_request_to_queue(req, is_retracted=True)
        stats.set_forward_entry_time(t0 + 12.0)

        self.assertAlmostEqual(stats.get_queueing_time(), 0.1 + 2.0)

    def test_priority_disabled_abort_validation_applies_to_decode_mode(self):
        scheduler = self._new_scheduler(DisaggregationMode.DECODE)
        scheduler.enable_priority_scheduling = False
        scheduler.abort_on_priority_when_disabled = True
        req = self._new_req(priority=10)

        with patch(
            "sglang.srt.managers.utils.get_serving",
            return_value=SimpleNamespace(weight_version="v0"),
        ):
            scheduler._add_request_to_queue(req)

        scheduler.disagg_decode_prealloc_queue.add.assert_not_called()
        scheduler.ipc_channels.send_to_tokenizer.send_output.assert_called_once()
        req.time_stats.trace_ctx.abort.assert_called_once()

    def test_priority_rejection_releases_early_prefetch(self):
        for mode in DisaggregationMode:
            with self.subTest(mode=mode):
                scheduler = self._new_scheduler(mode)
                scheduler.enable_priority_scheduling = False
                scheduler.abort_on_priority_when_disabled = True
                scheduler.enable_hicache_storage = True
                scheduler.tree_cache = MagicMock(spec=["finish"])
                scheduler.init_request_retirer()
                req = self._new_req(priority=10)

                with patch(
                    "sglang.srt.managers.utils.get_serving",
                    return_value=SimpleNamespace(weight_version="v0"),
                ):
                    scheduler._add_request_to_queue(req)

                scheduler.tree_cache.finish.assert_called_once_with(
                    req.cache_request_handle, CacheRequestOutcome.ABORT
                )
                scheduler._prefetch_kvcache.assert_not_called()
                self.assertEqual(list(scheduler.waiting_queue), [])
                scheduler.disagg_prefill_bootstrap_queue.add.assert_not_called()
                scheduler.disagg_decode_prealloc_queue.add.assert_not_called()

    def test_full_queue_releases_only_the_rejected_request(self):
        for priority in (0, 2):
            with self.subTest(incoming_priority=priority):
                scheduler = self._new_scheduler(DisaggregationMode.NULL)
                del scheduler._abort_on_queued_limit  # Exercise the real queue check.
                scheduler.max_queued_requests = 1
                scheduler.enable_hicache_storage = True
                scheduler.tree_cache = MagicMock(spec=["finish"])
                scheduler.init_request_retirer()
                queued = self._new_req(priority=1)
                queued.rid = "queued"
                move([queued], scheduler.waiting_queue)
                incoming = self._new_req(priority=priority)

                with patch(
                    "sglang.srt.managers.utils.get_serving",
                    return_value=SimpleNamespace(weight_version="v0"),
                ):
                    scheduler._add_request_to_queue(incoming)

                rejected = incoming if priority == 0 else queued
                scheduler.tree_cache.finish.assert_called_once_with(
                    rejected.cache_request_handle, CacheRequestOutcome.ABORT
                )
                if priority == 0:
                    self.assertEqual(list(scheduler.waiting_queue), [queued])
                    scheduler._prefetch_kvcache.assert_not_called()
                else:
                    self.assertEqual(list(scheduler.waiting_queue), [incoming])
                    scheduler._prefetch_kvcache.assert_called_once_with(incoming)

    def test_refused_request_is_finished_and_retires_its_beam_group(self):
        """A refused request has already counted its beam group live; left
        counted, every forward pays the beam hooks."""
        for refusal in ("priority", "queue_full"):
            with self.subTest(refusal=refusal):
                scheduler = self._new_scheduler(DisaggregationMode.NULL)
                scheduler.enable_priority_scheduling = False
                if refusal == "priority":
                    scheduler.abort_on_priority_when_disabled = True
                else:
                    del scheduler._abort_on_queued_limit
                    scheduler.max_queued_requests = 0
                req = self._new_req(priority=10)
                req.finished_reason = None

                with patch(
                    "sglang.srt.managers.utils.get_serving",
                    return_value=SimpleNamespace(weight_version="v0"),
                ):
                    scheduler._add_request_to_queue(req)

                req.finish_outside_step.assert_called_once()
                scheduler.beam_coordinator.retire_group.assert_called_once_with(req)
                self.assertEqual(list(scheduler.waiting_queue), [])


class TestOptimisticPrefillCacheOwnership(unittest.TestCase):
    def _new_unpublished_swa_state(self):
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.is_mamba_enabled = False
        cache.request_mamba_only = False
        cache.tree_core = SimpleNamespace(is_eagle=False)
        cache.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(16, dtype=torch.int64).reshape(2, 8)
        )
        component = MagicMock()
        component.prepare_for_caching_req.return_value = None
        cache._components_tuple = (component,)
        cache.insert = MagicMock()
        req = FakeReq(
            rid="req",
            get_fill_ids=lambda: [1, 2, 3, 4],
            kv=SimpleNamespace(
                req_pool_idx=1,
                cache_protected_len=2,
            ),
            prefix_len=2,
            priority=3,
            extra_key=None,
            cache_salt=None,
            kv_rotation_base=None,
            last_node=object(),
            swa_branching_seqlen=None,
        )
        return cache, component, req

    def _pop_bootstrapping_swa_branch(
        self, write_policy, *, queue_cls=PrefillBootstrapQueue, is_retracted=False
    ):
        queue = queue_cls.__new__(queue_cls)
        queue.scheduler_stage_metrics = None
        queue.pp_size = 1
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.cache_controller = SimpleNamespace(write_policy=write_policy)
        queue.scheduler = SimpleNamespace(
            attn_cp_cpu_group=None,
            attn_tp_cpu_group=None,
            tree_cache=cache,
            processed_tokens_counter=0,
        )
        queue.ensure_metadata_buffer = MagicMock(return_value=True)
        req = FakeReq(
            rid="req",
            disagg_kv_sender=object(),
            prefill_attempt_count=0,
            is_retracted=is_retracted,
            swa_branching_seqlen=4,
            kv=SimpleNamespace(cache_protected_len=2),
            time_stats=MagicMock(),
        )
        queue.queue = IndexedReqList(ListKind.PD_BOOTSTRAP)
        move([req], queue.queue)

        with (
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
                return_value=[KVPoll.Bootstrapping],
            ),
            patch(
                "sglang.srt.disaggregation.prefill.get_disagg",
                return_value=SimpleNamespace(optimistic_prefill_attempts=2),
            ),
        ):
            result = queue.move_bootstrapped(IndexedReqList(ListKind.WAITING))

        return queue, req, result

    def test_write_through_pending_swa_branch_waits_for_bootstrap(self):
        queue, req, result = self._pop_bootstrapping_swa_branch("write_through")

        self.assertEqual(result, [])
        self.assertEqual(list(queue.queue), [req])
        self.assertEqual(req.prefill_attempt_count, 0)
        queue.ensure_metadata_buffer.assert_not_called()

    def test_other_write_policies_stay_optimistic(self):
        for write_policy in ("write_back", "write_through_selective"):
            with self.subTest(write_policy=write_policy):
                queue, req, result = self._pop_bootstrapping_swa_branch(write_policy)

                self.assertEqual(result, [req])
                self.assertEqual(list(queue.queue), [])
                self.assertEqual(req.prefill_attempt_count, 1)
                queue.ensure_metadata_buffer.assert_called_once_with(req)

    def test_subclass_eligibility_admits_prefill_but_never_a_paused_request(self):
        """`can_prefill_before_bootstrap` is the override point; the pause check
        stays outside it, so a permissive subclass cannot resume a retracted req."""

        class _Eager(PrefillBootstrapQueue):
            def can_prefill_before_bootstrap(self, req):
                return True

        queue, req, result = self._pop_bootstrapping_swa_branch(
            "write_through", queue_cls=_Eager
        )
        self.assertEqual(result, [req])
        self.assertEqual(req.prefill_attempt_count, 1)

        queue, req, result = self._pop_bootstrapping_swa_branch(
            "write_through", queue_cls=_Eager, is_retracted=True
        )
        self.assertEqual(result, [])
        self.assertEqual(list(queue.queue), [req])
        queue.ensure_metadata_buffer.assert_not_called()

    def test_unpublished_advance_preserves_swa_frontier_and_ownership(self):
        cache, component, req = self._new_unpublished_swa_state()
        last_node = req.last_node

        with envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(True):
            cache.advance_unpublished_req(req)

        self.assertEqual(req.kv.cache_protected_len, 2)
        self.assertIs(req.last_node, last_node)
        prepare_params = component.prepare_for_caching_req.call_args.kwargs[
            "insert_params"
        ]
        self.assertEqual(prepare_params.prev_prefix_len, 2)
        component.free_out_of_window_slots.assert_called_once_with(
            req, 3, prepare_params
        )
        component.cleanup_after_caching_req.assert_called_once_with(
            req, is_finished=False, insert_params=prepare_params
        )
        cache.insert.assert_not_called()

    def test_bootstrap_failure_after_swa_eviction_releases_once(self):
        cache, component, req = self._new_unpublished_swa_state()
        req.bootstrap_room = 7
        req.disagg_kv_sender = MagicMock()
        req.time_stats = SimpleNamespace(trace_ctx=MagicMock())
        req.return_logprob = False
        req.pending_bootstrap = True
        req.metadata_buffer_index = -1
        req.cache_request_handle = object()
        req.session = None
        req.get_mm_token_counts = MagicMock()
        req.release_mm_inputs_on_abort = MagicMock()
        req.kv.holds_kv = True
        req.kv.holds_mamba = False
        req.kv.retraction_backup = None
        cache.finish = MagicMock()
        scheduler = SimpleNamespace(
            tree_cache=cache,
            request_retirer=release_only_retirer(cache),
            ps=SimpleNamespace(tp_rank=0),
            req_to_metadata_buffer_idx_allocator=MagicMock(),
            output_streamer=MagicMock(),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            enable_hicache_storage=False,
        )
        scheduler.release_prefill_sender = partial(
            SchedulerDisaggregationPrefillMixin.release_prefill_sender, scheduler
        )

        with (
            envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(True),
            patch(
                "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
            ) as release_kv_cache,
            patch(
                "sglang.srt.disaggregation.prefill.prepare_abort",
                side_effect=lambda req, *a, **kw: setattr(
                    req, "finished_reason", FINISH_ABORT()
                ),
            ),
            patch(
                "sglang.srt.disaggregation.prefill.get_parallel",
                return_value=SimpleNamespace(tp_rank=0),
            ),
        ):
            cache.advance_unpublished_req(req)
            SchedulerDisaggregationPrefillMixin.handle_bootstrap_failure(scheduler, req)

        component.free_out_of_window_slots.assert_called_once()
        cache.insert.assert_not_called()
        release_kv_cache.assert_called_once_with(req, cache, checkpoint=False)
        cache.finish.assert_called_once_with(
            req.cache_request_handle, CacheRequestOutcome.ABORT
        )
        self.assertFalse(req.pending_bootstrap)

    def test_write_through_pending_chunk_does_not_publish(self):
        scheduler = SimpleNamespace()
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.cache_controller = SimpleNamespace(write_policy="write_through")
        cache.advance_unpublished_req = MagicMock()
        cache.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(8, dtype=torch.int32).reshape(1, 8)
        )
        scheduler.tree_cache = cache
        req = SimpleNamespace(
            pending_bootstrap=True,
            kv=SimpleNamespace(req_pool_idx=0),
            extend_end=5,
        )

        SchedulerDisaggregationPrefillMixin.checkpoint_disagg_prefill(scheduler, req)

        cache.advance_unpublished_req.assert_called_once_with(req)
        # The next chunk still resumes after this one.
        self.assertEqual(req.prefix_len, 5)

    def test_bootstrap_success_publishes_once(self):
        scheduler = SimpleNamespace(
            disagg_prefill_bootstrap_queue=MagicMock(),
            checkpoint_disagg_prefill=MagicMock(),
        )
        scheduler.disagg_prefill_bootstrap_queue.finalize_bootstrap.return_value = True
        req = SimpleNamespace(rid="req")

        result = SchedulerDisaggregationPrefillMixin.handle_pending_bootstrap(
            scheduler, req, KVPoll.WaitingForInput
        )

        self.assertTrue(result)
        scheduler.disagg_prefill_bootstrap_queue.finalize_bootstrap.assert_called_once_with(
            req
        )
        scheduler.checkpoint_disagg_prefill.assert_called_once_with(req)

    def test_scheduler_waiting_abort_releases_once_without_insert(self):
        scheduler = Scheduler.__new__(Scheduler)
        empty_request_lists(scheduler)
        scheduler.mm_receiver = None
        req = MagicMock(
            rid="req", owner_list=None, metadata_buffer_index=3, pending_bootstrap=True
        )
        req.exit_via = req.send_via = None
        req.finished_reason = None
        req.finish_outside_step.side_effect = lambda reason: setattr(
            req, "finished_reason", reason
        )
        move([req], scheduler.waiting_queue)
        scheduler.beam_coordinator = MagicMock()
        scheduler.enable_hicache_storage = False
        scheduler.ipc_channels = MagicMock()
        scheduler.rust_server = None
        scheduler.output_streamer = MagicMock()
        scheduler.disaggregation_mode = DisaggregationMode.PREFILL
        scheduler.disagg_prefill_pending_chunk_rids = {"req"}
        scheduler.req_to_metadata_buffer_idx_allocator = MagicMock()
        scheduler.collect_inflight_reqs = MagicMock(return_value=set())
        scheduler.tree_cache = MagicMock()
        scheduler.hisparse_coordinator = None
        scheduler.init_request_retirer()

        with (
            patch("sglang.srt.managers.utils.get_serving") as get_serving,
            patch(
                "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
            ) as release,
        ):
            get_serving.return_value.weight_version = None
            scheduler.abort_request(AbortReq(rid="req"))

        req.disagg_kv_sender.abort.assert_called_once()
        self.assertFalse(req.pending_bootstrap)
        scheduler.tree_cache.finish.assert_called_once()
        release.assert_called_once_with(req, scheduler.tree_cache, checkpoint=False)


class TestDecodePreallocQueuePriority(CustomTestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _new_decode_req(self, rid: str, priority: int, *, failed: bool = False):
        req = FakeReq(
            rid=rid,
            priority=priority,
            origin_input_ids=[1, 2, 3],
            output_ids=[],
            finished_reason=FINISH_ABORT("failed") if failed else None,
            return_logprob=False,
            sampling_params=SimpleNamespace(max_new_tokens=8),
            kv=ReqKvInfo(req_pool_idx=int(priority) % 8, cache_protected_len=0),
            time_stats=MagicMock(),
        )
        return SimpleNamespace(
            req=req,
            waiting_for_input=True,
            kv_receiver=MagicMock(),
            metadata_buffer_index=-1,
            is_rebootstrap=False,
            host_staged=False,
        )

    def _new_queue(self, decode_reqs, *, low_priority_values_first: bool = False):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.pp_size = 1
        queue.queue = decode_queue(ListKind.PD_PREALLOC, decode_reqs)
        queue.retracted_queue = []
        queue.num_reserved_decode_tokens = 0
        queue.draft_kv_ring = None
        # `move_preallocated` credits this counter; `__new__` skips the __init__
        # that seeds it.
        queue._num_published_destinations = 0
        queue._transfers_begun = 0
        queue._resolve_pending_reqs = MagicMock()
        queue._update_handshake_waiters = MagicMock()
        queue._allocatable_tokens = MagicMock(return_value=1000)

        def pre_alloc_mock(req, prefix_indices=None, prefix_len=0, total_prefix_len=0):
            return torch.arange(
                len(req.origin_input_ids) - prefix_len, dtype=torch.int64
            )

        queue._pre_alloc = MagicMock(side_effect=pre_alloc_mock)

        queue.req_to_token_pool = MagicMock()
        queue.req_to_token_pool.available_size.return_value = 100
        # Non-hybrid pools have no mamba allocator; MagicMock would otherwise
        # auto-create one and break the `available_size() <= 0` comparison in
        # move_preallocated.
        queue.req_to_token_pool.mamba_allocator = None
        queue.req_to_token_pool.holds_state_slots = False
        queue.req_to_token_pool.req_to_token = torch.arange(
            8 * 16, dtype=torch.int64
        ).reshape(8, 16)

        queue.req_to_metadata_buffer_idx_allocator = MagicMock()
        queue.req_to_metadata_buffer_idx_allocator.available_size.return_value = 100
        queue.req_to_metadata_buffer_idx_allocator.alloc.side_effect = iter(range(100))

        queue.token_to_kv_pool_allocator = MagicMock()

        queue.token_to_kv_pool_allocator.sub_pool_roles.return_value = (
            "full",
            (),
            None,
        )
        bind_separate_buffer_capacity(queue.token_to_kv_pool_allocator)
        queue.token_to_kv_pool_allocator.page_size = 1
        queue.token_to_kv_pool_allocator.available_size.return_value = 1000
        queue.token_to_kv_pool = MagicMock()
        queue.transfer_queue = SimpleNamespace(
            queue=decode_queue(ListKind.PD_RECEIVING), enable_staging=False
        )
        queue.kv_manager = SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[]),
        )
        queue.tree_cache = MagicMock()

        scheduler = MagicMock(request_retirer=leaving_retirer())
        scheduler.enable_priority_scheduling = True
        scheduler.schedule_low_priority_values_first = low_priority_values_first
        scheduler.running_batch.reqs = []
        scheduler.server_args.disaggregation_decode_enable_radix_cache = False
        scheduler.enable_hisparse = False
        scheduler.enable_lora = False
        scheduler.waiting_queue = []
        scheduler.last_batch = None
        scheduler.output_streamer = MagicMock()
        queue.scheduler = scheduler
        return queue

    def test_hisparse_prealloc_reserves_scratch_for_pending_transfers(self):
        """Pending PD requests consume a full buffer and scratch, not just a buffer."""
        for available, pending, admitted in (
            (4160, 0, 0),
            (8320, 1, 0),
            (10368, 1, 1),
            (10368, 0, 2),
        ):
            with self.subTest(available=available, pending=pending):
                reqs = [self._new_decode_req(f"hisparse-{i}", i) for i in range(3)]
                queue = self._new_queue(reqs)
                queue.scheduler.enable_priority_scheduling = False
                queue.scheduler.enable_hisparse = True
                queue.scheduler.enable_decode_hicache = False
                queue.scheduler.hisparse_coordinator = SimpleNamespace(
                    padded_buffer_size=4160,
                    spec_swap=SimpleNamespace(scratch_capacity=1024),
                )
                queue.token_to_kv_pool_allocator.logical_attn_allocator = (
                    SimpleNamespace(available_size=lambda: 32768)
                )
                queue.token_to_kv_pool_allocator.hisparse_attn_allocator = (
                    SimpleNamespace(available_size=lambda: available)
                )
                queue.token_to_kv_pool_allocator.page_size = 64
                queue.token_to_kv_pool.page_size = 64
                queue.draft_token_to_kv_pool = None
                queue.transfer_queue.queue = decode_queue(
                    ListKind.PD_RECEIVING,
                    [
                        SimpleNamespace(req=FakeReq(), host_staged=False)
                        for _ in range(pending)
                    ],
                )
                queue._uses_swa_tail_prealloc = MagicMock(return_value=False)
                queue._uses_swa_reservation = MagicMock(return_value=False)
                queue._send_kv_metadata = MagicMock()

                preallocated, failed = queue.move_preallocated(
                    queue.transfer_queue.queue
                )

                self.assertEqual(failed, [])
                self.assertEqual(preallocated, reqs[:admitted])
                self.assertEqual(list(queue.queue.items()), reqs[admitted:])

    def test_prealloc_lora_slots_cover_inflight_microbatches_and_queues(self):
        """In-flight requests retain their adapter slots."""
        running, finished, transferring, waiting = [
            self._new_decode_req(rid, 0)
            for rid in ("running", "finished", "transferring", "waiting")
        ]
        reqs = [
            self._new_decode_req("new", 3),
            self._new_decode_req("blocked", 2),
            self._new_decode_req("same-adapter", 1),
        ]
        for entry in [running, finished, transferring, waiting, *reqs]:
            entry.req.lora_id = entry.req.rid
            entry.req.finished = MagicMock(return_value=entry is finished)
        reqs[2].req.lora_id = "running"

        queue = self._new_queue(reqs)
        queue.pp_size = 2
        queue.transfer_queue.queue = decode_queue(ListKind.PD_RECEIVING, [transferring])
        scheduler = queue.scheduler
        scheduler.running_batch.reqs = [finished.req]
        scheduler.running_mbs = [
            scheduler.running_batch,
            SimpleNamespace(reqs=[running.req]),
        ]
        scheduler.waiting_queue = [waiting.req]
        scheduler.enable_decode_hicache = False
        scheduler.enable_lora = True
        scheduler.enable_lora_overlap_loading = False
        scheduler.lora_drainer = None
        scheduler.can_schedule_lora_req = Scheduler.can_schedule_lora_req.__get__(
            scheduler
        )
        manager = LoRAManager.__new__(LoRAManager)
        manager.max_loras_per_batch = 5
        manager.num_pinned_loras = 0
        scheduler.tp_worker.model_runner.lora_manager = manager

        preallocated, failed = queue.move_preallocated(
            queue.transfer_queue.queue,
            pp_good_rids=[entry.req.rid for entry in reqs],
            pp_bad_rids=[],
        )

        self.assertEqual(preallocated, [reqs[0], reqs[2]])
        self.assertEqual(failed, [])
        self.assertEqual(list(queue.queue.items()), [reqs[1]])
        self.assertEqual(
            [call.args[0] for call in queue._pre_alloc.call_args_list],
            [reqs[0].req, reqs[2].req],
        )

    def test_prealloc_queue_schedules_higher_priority_values_first_by_default(self):
        reqs = [
            self._new_decode_req("low", 1),
            self._new_decode_req("high", 10),
            self._new_decode_req("mid", 5),
        ]
        queue = self._new_queue(reqs)

        with patch("sglang.srt.disaggregation.decode.CLIP_MAX_NEW_TOKEN", 4096):
            preallocated, failed = queue.move_preallocated(queue.transfer_queue.queue)

        self.assertEqual(
            [decode_req.req.rid for decode_req in preallocated],
            [
                "high",
                "mid",
                "low",
            ],
        )
        self.assertEqual(failed, [])

    def test_prealloc_queue_can_schedule_lower_priority_values_first(self):
        reqs = [
            self._new_decode_req("mid", 5),
            self._new_decode_req("high", 10),
            self._new_decode_req("low", 1),
        ]
        queue = self._new_queue(reqs, low_priority_values_first=True)

        with patch("sglang.srt.disaggregation.decode.CLIP_MAX_NEW_TOKEN", 4096):
            preallocated, failed = queue.move_preallocated(queue.transfer_queue.queue)

        self.assertEqual(
            [decode_req.req.rid for decode_req in preallocated],
            [
                "low",
                "mid",
                "high",
            ],
        )
        self.assertEqual(failed, [])

    def test_failed_request_indices_stay_valid_after_priority_sort(self):
        failed_low = self._new_decode_req("failed-low", 1, failed=True)
        healthy_high = self._new_decode_req("healthy-high", 10)
        queue = self._new_queue([failed_low, healthy_high])

        with patch("sglang.srt.disaggregation.decode.CLIP_MAX_NEW_TOKEN", 4096):
            preallocated, failed = queue.move_preallocated(queue.transfer_queue.queue)

        self.assertEqual(
            [decode_req.req.rid for decode_req in preallocated], ["healthy-high"]
        )
        self.assertEqual([decode_req.req.rid for decode_req in failed], ["failed-low"])
        self.assertEqual(list(queue.queue.items()), [])
        queue.scheduler.output_streamer.stream_output.assert_called_once_with(
            [failed_low.req], failed_low.req.return_logprob
        )

    # --- SGLANG_DECODE_MAX_TRANSFER_REQS: slots per kind of transfer ---

    def _transfer_req(
        self, rid: str, slot: int, prompt_tokens: int, served: int, on_decode: int = 0
    ):
        """A request of `prompt_tokens`, of which the prefill was sent the first
        `served` before and the decode still holds the first `on_decode`."""
        decode_req = self._new_decode_req(rid, slot)
        # No two requests share a token, so none shares a prefix by accident.
        decode_req.req.origin_input_ids = [
            slot * 1000 + i for i in range(prompt_tokens)
        ]
        decode_req.req.bootstrap_host = "prefill-a"
        decode_req.req.bootstrap_port = 8998
        decode_req.req.extra_key = None
        decode_req.req.priority = 0
        decode_req.short_transfer = None
        decode_req.prompt_chain = None
        decode_req.transfer_order = None
        decode_req.passed_by = 0
        decode_req.prefill_dp_rank = 0
        decode_req.is_rebootstrap = False
        decode_req.prefix_match = None
        decode_req.served = served
        decode_req.req.on_decode = on_decode
        return decode_req

    def _served(self, queue, decode_req, tokens=None):
        """Record the first `tokens` of a request's prompt (all of it unless
        given) as received from its prefill."""
        req = decode_req.req
        ids = req.origin_input_ids if tokens is None else req.origin_input_ids[:tokens]
        queue._served_prefixes.remember(
            queue._served_prefixes.chain(
                ids,
                cache=(
                    f"{req.bootstrap_host}:{req.bootstrap_port}",
                    decode_req.prefill_dp_rank,
                    req.extra_key,
                ),
            )
        )

    def _in_transfer(self, rid: str, short, passed_by: int = 0):
        decode_req = self._transfer_req(rid, 0, 1, 0)
        decode_req.short_transfer = short
        decode_req.passed_by = passed_by
        return decode_req

    def _new_slot_queue(self, decode_reqs, in_transfer=()):
        """A queue in arrival order that has served each request's `served`
        tokens, with a decode radix cache holding its `on_decode` tokens."""
        queue = self._new_queue(decode_reqs)
        queue.scheduler.enable_priority_scheduling = False
        queue.scheduler.enable_decode_hicache = False
        # Nothing evictable: the budget is the pool's free size.
        queue.tree_cache.evictable_size.return_value = 0
        queue.tree_cache.full_evictable_size.return_value = 0
        queue._reclaim_prealloc_capacity = MagicMock(return_value=None)
        queue._uses_swa_tail_prealloc = MagicMock(return_value=False)
        queue._uses_swa_reservation = MagicMock(return_value=False)
        # A block per token: a served prefix is known to the token.
        queue._served_prefixes = ServedPrefixes(block_tokens=1, max_tokens=1 << 20)
        for decode_req in decode_reqs:
            self._served(queue, decode_req, decode_req.served)

        def match(req):
            held = req.on_decode
            req.lock = f"lock-{req.rid}"
            return SimpleNamespace(
                prefix_indices=torch.arange(held, dtype=torch.int64),
                l1_prefix_len=held,
                decode_prefix_len=held,
                restore_token_count=0,
            )

        queue._match_prefix_and_lock = MagicMock(side_effect=match)
        move(list(in_transfer), queue.transfer_queue.queue)
        return queue

    @contextmanager
    def _slot_settings(self, *, limit, short_tokens=4, long_limit=0, **server_args):
        env = {
            "SGLANG_DECODE_MAX_TRANSFER_REQS": str(limit),
            "SGLANG_DECODE_MAX_LONG_TRANSFER_REQS": str(long_limit),
            "SGLANG_DECODE_SHORT_TRANSFER_TOKENS": str(short_tokens),
        }
        with (
            patch.dict(os.environ, env),
            patch("sglang.srt.disaggregation.decode.CLIP_MAX_NEW_TOKEN", 4096),
            get_context().override_server_args(
                disaggregation_decode_enable_radix_cache=True, **server_args
            ),
        ):
            yield

    def _run_slots(self, queue, **settings):
        with self._slot_settings(**settings):
            preallocated, failed = queue.move_preallocated(queue.transfer_queue.queue)
        self.assertEqual(failed, [])
        return [d.req.rid for d in preallocated]

    def test_short_transfers_are_admitted_past_long_ones_that_fill_their_slots(self):
        """A burst of long uncached prompts holds every long slot. A turn of a
        conversation the prefill has computed needs one pass and must not wait."""
        reqs = [
            self._transfer_req("cold-a", 1, 40, 0),
            self._transfer_req("turn-a", 2, 30, 28),
            self._transfer_req("cold-b", 3, 20, 0),
            self._transfer_req("turn-b", 4, 12, 9),
            self._transfer_req("turn-c", 5, 12, 10),
        ]
        queue = self._new_slot_queue(
            reqs, [self._in_transfer("x", False), self._in_transfer("y", False)]
        )

        admitted = self._run_slots(queue, limit=2)

        # Two long transfers were in flight: no long one is added, and the short
        # ones take their own two slots in queue order.
        self.assertEqual(admitted, ["turn-a", "turn-b"])
        self.assertEqual(
            [d.req.rid for d in queue.queue.items()], ["cold-a", "cold-b", "turn-c"]
        )
        # With both kinds full the pass ends: turn-c is not looked at.
        self.assertEqual(
            [d.short_transfer for d in reqs], [False, True, False, True, None]
        )
        # Only a request that is admitted is matched against the decode's cache.
        self.assertEqual(
            [c.args[0].rid for c in queue._match_prefix_and_lock.call_args_list],
            ["turn-a", "turn-b"],
        )
        queue.tree_cache.unlock.assert_not_called()

    def test_a_turn_the_decode_no_longer_holds_is_still_a_short_transfer(self):
        """A decode short of memory evicts the conversations that wait for their
        next turn. The prefill still has them cached and computes the new tokens
        only, so the turn is short whatever is left of it on the decode."""
        reqs = [
            self._transfer_req("cold-a", 1, 40, 0),
            self._transfer_req("evicted-turn", 2, 30, served=28, on_decode=0),
            self._transfer_req("held-turn", 3, 30, served=28, on_decode=28),
        ]
        queue = self._new_slot_queue(reqs, [self._in_transfer("x", False)])

        self.assertEqual(
            self._run_slots(queue, limit=2, long_limit=1),
            ["evicted-turn", "held-turn"],
        )
        self.assertEqual([d.short_transfer for d in reqs], [False, True, True])

    def test_a_prompt_the_decode_holds_but_the_prefill_never_computed_is_long(self):
        reqs = [self._transfer_req("cold-a", 1, 40, served=0, on_decode=36)]
        queue = self._new_slot_queue(reqs, [self._in_transfer("x", False)])

        self.assertEqual(self._run_slots(queue, limit=1), [])
        self.assertFalse(reqs[0].short_transfer)

    def test_long_transfers_keep_their_slots_when_short_ones_are_full(self):
        reqs = [
            self._transfer_req("turn-a", 1, 30, 28, on_decode=28),
            self._transfer_req("cold-a", 2, 20, 0),
            self._transfer_req("cold-b", 3, 18, 0),
            self._transfer_req("cold-c", 4, 16, 0),
        ]
        queue = self._new_slot_queue(
            reqs, [self._in_transfer("x", True), self._in_transfer("y", True)]
        )

        admitted = self._run_slots(queue, limit=2)

        self.assertEqual(admitted, ["cold-a", "cold-b"])
        self.assertEqual([d.req.rid for d in queue.queue.items()], ["turn-a", "cold-c"])
        # A request left in the queue was not matched: it holds no lock.
        self.assertEqual(queue._match_prefix_and_lock.call_count, 2)
        queue.tree_cache.unlock.assert_not_called()

    def test_long_transfers_can_have_fewer_slots_than_short_ones(self):
        """The prefill chunks one long prompt at a time: the others would only
        hold their decode memory early."""
        reqs = [
            self._transfer_req("cold-a", 1, 40, 0),
            self._transfer_req("cold-b", 2, 30, 0),
            self._transfer_req("turn-a", 3, 20, 18),
            self._transfer_req("turn-b", 4, 12, 9),
            self._transfer_req("turn-c", 5, 12, 9),
        ]
        queue = self._new_slot_queue(reqs)

        self.assertEqual(
            self._run_slots(queue, limit=2, long_limit=1),
            ["cold-a", "turn-a", "turn-b"],
        )
        self.assertEqual([d.req.rid for d in queue.queue.items()], ["cold-b", "turn-c"])

    def test_transfer_limit_stops_the_pass_when_both_kinds_are_full(self):
        reqs = [
            self._transfer_req("turn-a", 1, 30, 28),
            self._transfer_req("cold-a", 2, 20, 0),
        ]
        queue = self._new_slot_queue(
            reqs, [self._in_transfer("x", True), self._in_transfer("y", False)]
        )

        self.assertEqual(self._run_slots(queue, limit=1), [])

        queue._match_prefix_and_lock.assert_not_called()
        self.assertEqual([d.short_transfer for d in reqs], [None, None])
        self.assertEqual(len(queue.queue), 2)

    def test_a_waiting_request_keeps_its_kind_and_is_matched_once_admitted(self):
        reqs = [
            self._transfer_req("cold-a", 1, 40, 0),
            self._transfer_req("cold-b", 2, 30, 0),
        ]
        queue = self._new_slot_queue(reqs, [self._in_transfer("x", False)])
        queue._served_prefixes.chain = MagicMock(wraps=queue._served_prefixes.chain)

        self.assertEqual(self._run_slots(queue, limit=1), [])
        self.assertEqual(self._run_slots(queue, limit=1), [])
        # Each prompt was hashed once, and no request was matched while waiting.
        self.assertEqual(queue._served_prefixes.chain.call_count, 2)
        queue._match_prefix_and_lock.assert_not_called()

        # The long transfer lands: the first long request in the queue takes
        # the slot.
        queue.transfer_queue.queue = decode_queue(ListKind.PD_RECEIVING)
        self.assertEqual(self._run_slots(queue, limit=1), ["cold-a"])
        self.assertEqual(queue._match_prefix_and_lock.call_count, 1)
        self.assertEqual(queue._served_prefixes.chain.call_count, 2)

    def _next_turn(self, rid, slot, first):
        """The prompt of `first`, its answer and a new message."""
        turn = self._transfer_req(rid, slot, 0, 0)
        turn.req.origin_input_ids = first.req.origin_input_ids + [7, 8, 9]
        return turn

    def test_a_prompt_is_served_once_its_kv_has_arrived(self):
        first = self._transfer_req("first", 1, 40, 0)
        queue = self._new_slot_queue([first])
        self.assertEqual(self._run_slots(queue, limit=1), ["first"])
        self.assertFalse(first.short_transfer)
        # Admitted, not yet computed: nothing was recorded.
        self.assertEqual(len(queue._served_prefixes), 0)

        queue.transfer_arrived(first)
        self.assertEqual(len(queue._served_prefixes), 40)

        turn = self._next_turn("turn", 2, first)
        queue.queue = decode_queue(ListKind.PD_PREALLOC, [turn])
        queue.transfer_queue.queue = decode_queue(ListKind.PD_RECEIVING)
        self.assertEqual(self._run_slots(queue, limit=1), ["turn"])
        self.assertTrue(turn.short_transfer)

    def test_a_second_request_for_a_prompt_still_being_computed_is_long(self):
        """Requests that share an uncached prompt (samples of one prompt, a
        fan-out over one context) wait for the same prefill passes: the first
        one's admission must not make the others short."""
        first = self._transfer_req("first", 1, 40, 0)
        twin = self._transfer_req("twin", 2, 0, 0)
        twin.req.origin_input_ids = list(first.req.origin_input_ids)
        turn = self._transfer_req("turn", 3, 20, 18)
        queue = self._new_slot_queue([first, twin, turn])

        self.assertEqual(self._run_slots(queue, limit=1), ["first", "turn"])
        self.assertEqual(
            [d.short_transfer for d in (first, twin, turn)], [False, False, True]
        )

    def test_a_transfer_that_failed_leaves_its_prompt_unserved(self):
        first = self._transfer_req("first", 1, 40, 0)
        queue = self._new_slot_queue([first])
        self.assertEqual(self._run_slots(queue, limit=1), ["first"])

        # The transfer fails: nothing arrives, the request is sent again.
        again = self._transfer_req("again", 2, 0, 0)
        again.req.origin_input_ids = list(first.req.origin_input_ids)
        queue.queue = decode_queue(ListKind.PD_PREALLOC, [again])
        queue.transfer_queue.queue = decode_queue(ListKind.PD_RECEIVING)
        self.assertEqual(self._run_slots(queue, limit=1), ["again"])
        self.assertFalse(again.short_transfer)

    def test_a_prompt_served_by_another_prefill_or_namespace_is_long(self):
        first = self._transfer_req("first", 1, 40, 0)
        queue = self._new_slot_queue([first])
        self._served(queue, first)

        def turn_with(rid, slot, **changed):
            turn = self._next_turn(rid, slot, first)
            for name, value in changed.items():
                target = turn if name == "prefill_dp_rank" else turn.req
                setattr(target, name, value)
            return turn

        turns = [
            turn_with("same", 2),
            turn_with("other-prefill", 3, bootstrap_host="prefill-b"),
            turn_with("other-dp-rank", 4, prefill_dp_rank=1),
            turn_with("other-namespace", 5, extra_key="lora-x"),
        ]
        queue.queue = decode_queue(ListKind.PD_PREALLOC, turns)
        self._run_slots(queue, limit=4)
        self.assertEqual([d.short_transfer for d in turns], [True, False, False, False])

    def test_flushing_the_cache_forgets_the_served_prompts(self):
        first = self._transfer_req("first", 1, 40, 0)
        queue = self._new_slot_queue([first])
        self._served(queue, first)
        queue.forget_served_prompts()

        turn = self._next_turn("turn", 2, first)
        queue.queue = decode_queue(ListKind.PD_PREALLOC, [turn])
        self.assertEqual(self._run_slots(queue, limit=1), ["turn"])
        self.assertFalse(turn.short_transfer)

    def test_a_rebootstrap_is_a_long_transfer_whatever_was_served(self):
        """The prefill recomputes all of it, under the weights of the moment."""
        again = self._transfer_req("again", 1, 30, 30)
        again.is_rebootstrap = True
        queue = self._new_slot_queue([again], [self._in_transfer("x", True)])

        self.assertEqual(self._run_slots(queue, limit=1), ["again"])
        self.assertFalse(again.short_transfer)

    def test_under_priority_scheduling_only_equal_priority_passes(self):
        """A request that waits for a slot of its kind is passed by requests of
        its own priority, never by a lower one."""
        reqs = [
            self._transfer_req("high-cold", 1, 40, 0),
            self._transfer_req("high-turn", 2, 30, 28),
            self._transfer_req("low-turn", 3, 20, 18),
        ]
        reqs[2].req.priority = 1
        queue = self._new_slot_queue(reqs, [self._in_transfer("x", False)])
        queue.scheduler.enable_priority_scheduling = True
        queue.scheduler.schedule_low_priority_values_first = True

        self.assertEqual(self._run_slots(queue, limit=2, long_limit=1), ["high-turn"])
        self.assertEqual(
            [d.req.rid for d in queue.queue.items()], ["high-cold", "low-turn"]
        )

        # Without priorities the order is a preference, and the turn passes.
        queue.scheduler.enable_priority_scheduling = False
        self.assertEqual(self._run_slots(queue, limit=2, long_limit=1), ["low-turn"])

    def test_two_ranks_given_the_same_requests_decide_alike(self):
        def run():
            first = self._transfer_req("first", 1, 40, 0)
            queue = self._new_slot_queue([first])
            limits = dict(limit=1, long_limit=1)
            admitted = self._run_slots(queue, **limits)
            queue.transfer_arrived(first)
            later = [
                self._next_turn("turn", 2, first),
                self._transfer_req("cold-a", 3, 30, 0),
                self._transfer_req("cold-b", 4, 20, 0),
                self._transfer_req("turn-b", 5, 12, 9),
            ]
            queue.queue = decode_queue(ListKind.PD_PREALLOC, later)
            queue.transfer_queue.queue = decode_queue(ListKind.PD_RECEIVING)
            admitted += self._run_slots(queue, **limits)
            # The long prompt arrives before the turn admitted ahead of it:
            # the turn has outlasted its slot, and the next long prompt takes
            # the long slot that is free again.
            self._arrive(queue, later[1], **limits)
            admitted += self._run_slots(queue, **limits)
            return (
                admitted,
                [(d.short_transfer, d.transfer_order, d.passed_by) for d in later],
                list(queue._served_prefixes._blocks),
            )

        self.assertEqual(run(), run())
        self.assertEqual(run()[0], ["first", "turn", "cold-a", "cold-b"])

    def _arrive(self, queue, decode_req, **settings):
        """The KV of a request in transfer arrives and it leaves the queue."""
        with self._slot_settings(**settings):
            queue.transfer_arrived(decode_req)
        decode_req.req.owner_list._leave([decode_req.req])

    def _wait_for_slot(self, queue, decode_reqs):
        move(decode_reqs, queue.queue)

    def _outlasting(self, queue, **settings):
        with self._slot_settings(**settings):
            return queue.transfer_slots().outlasting

    def test_a_short_transfer_passed_by_later_ones_gives_its_slot_back(self):
        """The decode took a turn for cached; the prefill had dropped its prompt
        and computes it again. The turns admitted after it arrive first: once
        as many have as there are short slots, it is a long transfer."""
        first = self._transfer_req("first", 1, 40, 40)
        stuck = self._next_turn("stuck", 2, first)
        turns = [self._next_turn(f"turn-{i}", 3 + i, first) for i in range(4)]
        cold = self._transfer_req("cold", 9, 30, 0)
        queue = self._new_slot_queue([stuck, turns[0]])
        self._served(queue, first)
        limits = dict(limit=2, long_limit=1)
        run = partial(self._run_slots, queue, **limits)

        self.assertEqual(run(), ["stuck", "turn-0"])
        self.assertEqual((stuck.transfer_order, turns[0].transfer_order), (0, 1))

        # One later transfer arrived before it: it keeps its short slot, and
        # only one more turn is admitted.
        self._arrive(queue, turns[0], **limits)
        self._wait_for_slot(queue, turns[1:3])
        self.assertEqual(run(), ["turn-1"])
        self.assertEqual((stuck.passed_by, self._outlasting(queue, **limits)), (1, 0))

        # A second one: as many as there are short slots. It has outlasted
        # its slot and takes none of either kind: two turns have the short
        # slots and the long prompt the long one.
        self._arrive(queue, turns[1], **limits)
        self.assertEqual((stuck.passed_by, self._outlasting(queue, **limits)), (2, 1))
        self._wait_for_slot(queue, [cold, turns[3]])
        self.assertEqual(run(), ["turn-2", "cold", "turn-3"])

        # Its own arrival ends it like any transfer.
        self._arrive(queue, stuck, **limits)
        self.assertEqual(self._outlasting(queue, **limits), 0)
        self.assertEqual(len(queue.transfer_queue.queue), 3)

    def test_a_transfer_is_passed_only_by_those_that_began_after_it(self):
        first = self._transfer_req("first", 1, 40, 40)
        early = self._next_turn("early", 2, first)
        late = self._next_turn("late", 3, first)
        cold = self._transfer_req("cold", 4, 30, 0)
        queue = self._new_slot_queue([cold, early, late])
        self._served(queue, first)
        limits = dict(limit=1, long_limit=1)
        self.assertEqual(self._run_slots(queue, **limits), ["cold", "early"])
        self._arrive(queue, early, **limits)
        self.assertEqual(self._run_slots(queue, **limits), ["late"])

        # `early` began before `late`, and a long transfer keeps its slot
        # however many pass it.
        self.assertEqual((late.passed_by, cold.passed_by), (0, 0))
        self.assertEqual((late.short_transfer, cold.short_transfer), (True, False))

    def test_a_long_transfer_that_arrives_first_passes_a_short_one(self):
        first = self._transfer_req("first", 1, 40, 40)
        turn = self._next_turn("turn", 2, first)
        cold = self._transfer_req("cold", 3, 30, 0)
        queue = self._new_slot_queue([turn, cold])
        self._served(queue, first)
        limits = dict(limit=1, long_limit=1)
        self.assertEqual(self._run_slots(queue, **limits), ["turn", "cold"])

        self._arrive(queue, cold, **limits)
        self.assertEqual((turn.passed_by, self._outlasting(queue, **limits)), (1, 1))

    def test_only_its_own_prefill_worker_shows_a_transfer_to_be_long(self):
        """Another worker's transfers, and a health check no prefill serves,
        arrive without having been in the queue the turn waits in."""
        first = self._transfer_req("first", 1, 40, 40)
        turn = self._next_turn("turn", 2, first)
        queue = self._new_slot_queue([turn])
        self._served(queue, first)
        limits = dict(limit=2, long_limit=1)
        self.assertEqual(self._run_slots(queue, **limits), ["turn"])

        health = self._transfer_req("health", 3, 1, 0)
        health.req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        other_prefill = self._transfer_req("other-prefill", 4, 3, 0)
        other_prefill.req.bootstrap_host = "prefill-b"
        other_rank = self._transfer_req("other-rank", 5, 3, 0)
        other_rank.prefill_dp_rank = 1
        same_worker = self._transfer_req("same-worker", 6, 3, 0)
        for later, passes in (
            (health, 0),
            (other_prefill, 0),
            (other_rank, 0),
            (same_worker, 1),
        ):
            self._wait_for_slot(queue, [later])
            self.assertEqual(self._run_slots(queue, **limits), [later.req.rid])
            self._arrive(queue, later, **limits)
            self.assertEqual(turn.passed_by, passes, later.req.rid)

    def test_short_transfers_keep_going_beside_those_that_outlasted_their_slots(self):
        """The prefill works off a backlog of prompts the decode took for
        cached. They take no slot, so the turns it can serve beside them are
        admitted, with every long slot taken as well."""
        turns = [self._transfer_req(f"turn-{i}", 1 + i, 12, 10) for i in range(3)]
        queue = self._new_slot_queue(
            turns,
            [self._in_transfer("x", False)]
            + [self._in_transfer(rid, True, passed_by=2) for rid in "yz"],
        )
        limits = dict(limit=2, long_limit=1)
        self.assertEqual(self._run_slots(queue, **limits), ["turn-0", "turn-1"])
        self.assertEqual(self._outlasting(queue, **limits), 2)

    def test_only_as_many_outlast_their_slots_as_there_are_short_slots(self):
        """A prefill that serves nothing must not have the decode admit
        without end: a transfer passed beyond a lane's worth keeps its slot."""
        turn = self._transfer_req("turn", 1, 12, 10)
        stuck = [self._in_transfer(rid, True, passed_by=2) for rid in "wxyz"]
        queue = self._new_slot_queue([turn], stuck)
        limits = dict(limit=2, long_limit=1)
        self.assertEqual(self._run_slots(queue, **limits), [])
        self.assertEqual(self._outlasting(queue, **limits), 2)

        # One of those without a slot arrives: another takes its place among
        # them, which frees a short slot.
        self._arrive(queue, stuck[0], **limits)
        self.assertEqual(self._outlasting(queue, **limits), 2)
        self.assertEqual(self._run_slots(queue, **limits), ["turn"])

    def _pass_twice(self, queue, first, slot, **limits):
        """Two turns are admitted and arrive, one after the other: each passes
        every transfer of their prefill that began before it."""
        for i in range(2):
            turn = self._next_turn(f"pass-{slot + i}", slot + i, first)
            self._wait_for_slot(queue, [turn])
            self.assertEqual(self._run_slots(queue, **limits), [turn.req.rid])
            self._arrive(queue, turn, **limits)

    def test_arrivals_fill_the_bound_and_a_stuck_one_that_leaves_frees_a_slot(self):
        """Stuck transfers are found out one at a time, by the turns that
        arrive ahead of them. With as many outside the slots as the bound
        allows the next one keeps its slot, until one of them has gone."""
        first = self._transfer_req("first", 1, 40, 40)
        stuck = [self._next_turn(f"stuck-{i}", 2 + i, first) for i in range(3)]
        queue = self._new_slot_queue([])
        self._served(queue, first)
        limits = dict(limit=2, long_limit=1)

        for i, decode_req in enumerate(stuck):
            self._wait_for_slot(queue, [decode_req])
            self.assertEqual(self._run_slots(queue, **limits), [decode_req.req.rid])
            self._pass_twice(queue, first, 10 + 2 * i, **limits)
        self.assertEqual([d.passed_by for d in stuck], [6, 4, 2])
        # Two are outside the slots and the third holds one: one turn fits.
        self.assertEqual(self._outlasting(queue, **limits), 2)
        turns = [self._next_turn(f"turn-{i}", 20 + i, first) for i in range(2)]
        self._wait_for_slot(queue, turns)
        self.assertEqual(self._run_slots(queue, **limits), ["turn-0"])
        self.assertEqual(len(queue.transfer_queue.queue), 4)

        # The KV of a stuck one arrives (a failure leaves the queue the same
        # way): the one that held a slot is outside them now, and the turn
        # that waited has it.
        self._arrive(queue, stuck[0], **limits)
        self.assertEqual(self._outlasting(queue, **limits), 2)
        self.assertEqual(self._run_slots(queue, **limits), ["turn-1"])

    def test_a_transfer_is_passed_only_by_those_of_its_own_prefill(self):
        first = self._transfer_req("first", 1, 40, 40)
        mine = self._next_turn("mine", 2, first)
        other = self._next_turn("other", 3, first)
        other.req.bootstrap_host = "another-prefill"
        queue = self._new_slot_queue([mine, other])
        self._served(queue, first)
        limits = dict(limit=2, long_limit=1)
        self.assertEqual(self._run_slots(queue, **limits), ["mine", "other"])
        self._arrive(queue, other, **limits)
        self.assertEqual(mine.passed_by, 0)

    def test_a_long_request_does_not_wait_for_those_that_outlasted_their_slots(self):
        """The long slots are for requests known to be long when admitted. A
        short one found long came in ahead of them and must not keep them out
        as well: turns the prefill recomputes can keep arriving."""
        cold = self._transfer_req("cold", 1, 30, 0)
        queue = self._new_slot_queue(
            [cold], [self._in_transfer(rid, True, passed_by=3) for rid in "xy"]
        )
        self.assertEqual(self._run_slots(queue, limit=3, long_limit=1), ["cold"])

    def test_a_higher_priority_long_request_is_admitted_beside_an_outlasted_one(self):
        first = self._transfer_req("first", 1, 40, 40)
        high_cold = self._transfer_req("high-cold", 2, 30, 0)
        low_turns = [self._next_turn(f"low-{i}", 3 + i, first) for i in range(2)]
        for low_turn in low_turns:
            low_turn.req.priority = 1
        queue = self._new_slot_queue(
            [high_cold, *low_turns], [self._in_transfer("stuck", True, passed_by=2)]
        )
        self._served(queue, first)
        queue.scheduler.enable_priority_scheduling = True
        queue.scheduler.schedule_low_priority_values_first = True

        self.assertEqual(
            self._run_slots(queue, limit=2, long_limit=1),
            ["high-cold", "low-0", "low-1"],
        )

    def test_without_kinds_no_transfer_outlasts_its_slot(self):
        first = self._transfer_req("first", 1, 40, 40)
        turns = [self._next_turn(f"turn-{i}", 2 + i, first) for i in range(4)]
        queue = self._new_slot_queue(turns)
        self._served(queue, first)
        queue._counts_transfer_kinds = MagicMock(return_value=False)
        limits = dict(limit=2, long_limit=1)
        self.assertEqual(self._run_slots(queue, **limits), ["turn-0", "turn-1"])

        self._arrive(queue, turns[1], **limits)
        self.assertEqual(
            (turns[0].passed_by, self._outlasting(queue, **limits)), (0, 0)
        )
        self.assertEqual(self._run_slots(queue, **limits), ["turn-2"])

    def test_a_new_request_holds_no_slot_and_was_passed_by_none(self):
        decode_req = DecodeRequest(req=MagicMock(), kv_receiver=MagicMock())
        self.assertEqual(
            (
                decode_req.short_transfer,
                decode_req.transfer_order,
                decode_req.passed_by,
            ),
            (None, None, 0),
        )

    def test_a_request_resumed_after_retraction_computes_its_output_too(self):
        """Its prompt was served, but the prefill never computed the tokens the
        decode generated: they count as prefill work."""
        resumed = self._transfer_req("resumed", 1, 30, 30)
        resumed.req.output_ids = list(range(8))
        queue = self._new_slot_queue([resumed], [self._in_transfer("x", True)])

        # 7 tokens of output to compute against a bound of 4: a long transfer.
        self.assertEqual(self._run_slots(queue, limit=1), ["resumed"])
        self.assertFalse(resumed.short_transfer)

    def test_requests_admitted_in_one_pass_count_against_their_kind(self):
        reqs = [
            self._transfer_req("cold-a", 1, 40, 0),
            self._transfer_req("cold-b", 2, 30, 0),
            self._transfer_req("turn-a", 3, 20, 18),
            self._transfer_req("turn-b", 4, 12, 9),
        ]
        queue = self._new_slot_queue(reqs)

        self.assertEqual(self._run_slots(queue, limit=1), ["cold-a", "turn-a"])
        self.assertEqual([d.req.rid for d in queue.queue.items()], ["cold-b", "turn-b"])

    def test_without_a_transfer_limit_requests_are_admitted_in_order(self):
        reqs = [
            self._transfer_req("cold-a", 1, 40, 0),
            self._transfer_req("turn-a", 2, 30, 0),
            self._transfer_req("cold-b", 3, 20, 0),
        ]
        queue = self._new_slot_queue(reqs, [self._in_transfer("x", None)])

        self.assertEqual(
            self._run_slots(queue, limit=0), ["cold-a", "turn-a", "cold-b"]
        )
        # Without a limit nothing is classified and no prompt is recorded.
        self.assertEqual([d.short_transfer for d in reqs], [None, None, None])
        self.assertEqual(len(queue._served_prefixes), 0)

    def test_kinds_are_counted_only_where_admission_out_of_order_is_safe(self):
        queue = self._new_slot_queue([])
        self.assertTrue(queue._counts_transfer_kinds())

        # A stage that leaves a request waiting would part from the others.
        queue.pp_size = 2
        self.assertFalse(queue._counts_transfer_kinds())
        queue.pp_size = 1

        with get_context().override_server_args(
            disaggregation_decode_host_receive_threshold=0.9
        ):
            self.assertFalse(queue._counts_transfer_kinds())

        # Allocated once the prefill has finished, a transfer is only a copy.
        with get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_complete"
        ):
            self.assertFalse(queue._counts_transfer_kinds())
        self.assertTrue(queue._counts_transfer_kinds())

    def test_without_kinds_the_limit_is_one_count(self):
        reqs = [
            self._transfer_req("cold-a", 1, 40, 0),
            self._transfer_req("turn-a", 2, 30, 28),
            self._transfer_req("turn-b", 3, 12, 9),
        ]
        queue = self._new_slot_queue(reqs, [self._in_transfer("x", None)])
        queue._counts_transfer_kinds = MagicMock(return_value=False)
        remembered = len(queue._served_prefixes)

        # A long limit is not a second count: three slots, one of them taken.
        self.assertEqual(
            self._run_slots(queue, limit=3, long_limit=1), ["cold-a", "turn-a"]
        )
        self.assertEqual([d.short_transfer for d in reqs], [False, False, None])
        # No prompt is hashed or recorded.
        self.assertEqual([d.prompt_chain for d in reqs], [None, None, None])
        self.assertEqual(len(queue._served_prefixes), remembered)

    def test_with_host_receive_the_limit_stays_one_count(self):
        """Requests received into host memory wait in the transfer queue for
        device space. Short transfers admitted past them would keep taking it,
        so with host receive every request counts against the one limit."""
        reqs = [
            self._transfer_req("to-host", 1, 40, 0),
            self._transfer_req("turn-a", 2, 30, 28),
        ]
        queue = self._new_slot_queue(reqs, [self._in_transfer("x", False)])
        # Above the threshold for the first request, below it afterwards: the
        # turn would be received on the device.
        queue.scheduler.pool_stats_observer.get_pool_stats.side_effect = [
            SimpleNamespace(full_token_usage=0.95)
        ] + [SimpleNamespace(full_token_usage=0.5)] * 4
        queue._pre_alloc_host = MagicMock(return_value=True)
        for decode_req in reqs:
            decode_req.req.bootstrap_host = "prefill"
            decode_req.req.bootstrap_port = 8998
            decode_req.kv_receiver.supports_host_destination = True

        admitted = self._run_slots(
            queue, limit=2, disaggregation_decode_host_receive_threshold=0.9
        )

        # The host transfer takes the second and last slot; the turn, short by
        # its tokens, is not admitted past it.
        self.assertEqual(admitted, ["to-host"])
        queue._pre_alloc_host.assert_called_once_with(reqs[0])
        queue._match_prefix_and_lock.assert_not_called()
        self.assertEqual([d.short_transfer for d in reqs], [False, None])

    def test_a_request_that_does_not_fit_still_ends_the_pass(self):
        """Memory keeps its order: the first request whose kind has a slot but
        whose tokens do not fit stops the pass, so a smaller one cannot starve it."""
        reqs = [
            self._transfer_req("cold-a", 1, 40, 0),
            self._transfer_req("turn-a", 2, 30, 28, on_decode=28),
            self._transfer_req("turn-b", 3, 12, 9),
        ]
        queue = self._new_slot_queue(reqs, [self._in_transfer("x", False)])
        queue._prealloc_reservation_fits = MagicMock(return_value=False)

        self.assertEqual(self._run_slots(queue, limit=1), [])

        # cold-a waits for a slot and is passed over; turn-a has a slot but no
        # room, which ends the pass before turn-b is looked at.
        self.assertEqual(queue._match_prefix_and_lock.call_count, 1)
        queue.tree_cache.unlock.assert_called_once_with("lock-turn-a")
        self.assertIsNone(reqs[2].short_transfer)
        # A request that was not admitted is not recorded as served.
        self.assertEqual(queue._served_prefixes.served_tokens(reqs[1].prompt_chain), 28)

    def test_admission_without_radix_cache_charges_the_alloc_hook(self):
        """Bug regression: with the decode radix cache disabled, admission
        charged the raw fill length while ``_pre_alloc`` allocates the
        page-rounded ``_required_alloc_tokens``. On a paged pool a request
        could pass admission and then fail allocation; the radix-cache path
        already charged the rounded amount. Admission must charge what the
        pool will allocate, so the mocked charge decides whether the request
        fits."""
        for charge, fits in ((50, True), (200, False)):
            with self.subTest(charge=charge):
                decode_req = self._new_decode_req("req", 1)
                queue = self._new_queue([decode_req])
                queue.token_to_kv_pool_allocator.available_size.return_value = 100
                queue._required_alloc_tokens = MagicMock(return_value=charge)

                preallocated, failed = queue.move_preallocated(
                    queue.transfer_queue.queue
                )

                queue._required_alloc_tokens.assert_called_once_with(
                    fill_len=3, prefix_len=0
                )
                self.assertEqual(preallocated, [decode_req] if fits else [])
                self.assertEqual(
                    list(queue.queue.items()), [] if fits else [decode_req]
                )
                self.assertEqual(failed, [])


def _unpassed(*kinds):
    """Transfers of these kinds that none has passed, as TransferSlots counts them."""
    return [(kind, 0) for kind in kinds]


class TestTransferSlots(unittest.TestCase):
    def test_no_limit_always_has_room(self):
        slots = TransferSlots(limit=0, short_transfer_tokens=16)
        slots.count(_unpassed(*[True] * 5, *[False] * 5))
        self.assertFalse(slots.limited)
        self.assertTrue(slots.has_room(True) and slots.has_room(False))
        self.assertFalse(slots.none_left)

    def test_each_kind_has_the_limit_to_itself(self):
        slots = TransferSlots(limit=2, short_transfer_tokens=16)
        # A request never classified counts as a long transfer.
        slots.count(_unpassed(False, None, True))
        self.assertEqual((slots.taken(True), slots.taken(False)), (1, 2))
        self.assertTrue(slots.has_room(True))
        self.assertFalse(slots.has_room(False))
        self.assertFalse(slots.none_left)
        slots.take(True)
        self.assertFalse(slots.has_room(True))
        self.assertTrue(slots.none_left)

    def test_long_transfers_can_have_a_limit_of_their_own(self):
        slots = TransferSlots(limit=3, long_limit=1, short_transfer_tokens=16)
        slots.count(_unpassed(False, True))
        self.assertFalse(slots.has_room(False))
        self.assertTrue(slots.has_room(True))
        # Not given, it is the limit; and without kinds there is one count.
        for slots in (
            TransferSlots(limit=3, long_limit=0, short_transfer_tokens=16),
            TransferSlots(limit=3, long_limit=1, short_transfer_tokens=16, kinds=False),
        ):
            slots.count(_unpassed(False, False))
            self.assertTrue(slots.has_room(False))
            slots.take(False)
            self.assertFalse(slots.has_room(False))

    def test_a_transfer_that_outlasted_its_slot_takes_none(self):
        slots = TransferSlots(limit=2, long_limit=1, short_transfer_tokens=16)
        # Two short transfers outlasted their slots, beside a long one.
        slots.count([(False, 0), (True, 2), (True, 5)])
        self.assertEqual(
            (slots.taken(True), slots.taken(False), slots.outlasting), (0, 1, 2)
        )
        self.assertEqual(slots.in_transfer, 3)
        self.assertTrue(slots.has_room(True))
        self.assertFalse(slots.has_room(False))
        # They take no long slot either: the long one has gone, and a request
        # of either kind has room.
        slots.count([(True, 2), (True, 5)])
        self.assertTrue(slots.has_room(True))
        self.assertTrue(slots.has_room(False))

    def test_as_many_outlast_their_slots_as_there_are_short_slots(self):
        slots = TransferSlots(limit=2, long_limit=1, short_transfer_tokens=16)
        # The first two admitted leave their slots; the third keeps its own.
        slots.count([(True, 2), (True, 1), (True, 5), (True, 3)])
        self.assertEqual((slots.taken(True), slots.outlasting), (2, 2))
        self.assertFalse(slots.has_room(True))
        self.assertTrue(slots.has_room(False))
        slots.take(False)
        self.assertTrue(slots.none_left)
        self.assertEqual(slots.in_transfer, 5)

    def test_with_more_long_slots_as_many_outlast_as_there_are_long_slots(self):
        """Four stuck transfers and nothing else: both limits together allow
        seven in transfer, so the turns still have their two slots."""
        slots = TransferSlots(limit=2, long_limit=5, short_transfer_tokens=16)
        slots.count([(True, 2)] * 4)
        self.assertEqual((slots.taken(True), slots.outlasting), (0, 4))
        self.assertTrue(slots.has_room(True))
        slots.count([(True, 2)] * 6)
        self.assertEqual((slots.taken(True), slots.outlasting), (1, 5))

    def test_the_count_does_not_depend_on_the_order(self):
        slots = TransferSlots(limit=2, long_limit=1, short_transfer_tokens=16)
        in_transfer = [(True, 2), (True, 0), (False, 0), (True, 7), (True, 3)]
        counts = set()
        for shift in range(len(in_transfer)):
            slots.count(in_transfer[shift:] + in_transfer[:shift])
            counts.add((slots.taken(True), slots.taken(False), slots.outlasting))
        self.assertEqual(counts, {(2, 1, 2)})

    def test_a_short_transfer_passed_by_a_lanes_worth_is_a_long_one(self):
        slots = TransferSlots(limit=3, long_limit=1, short_transfer_tokens=16)
        self.assertEqual([slots.outlasted(n) for n in (0, 2, 3, 9)], [0, 0, 1, 1])
        # A long transfer, or one never classified, keeps its slot.
        slots.count([(False, 9), (None, 9), (True, 2)])
        self.assertEqual(
            (slots.taken(True), slots.taken(False), slots.outlasting), (1, 2, 0)
        )
        for slots in (
            TransferSlots(limit=0, short_transfer_tokens=16),
            TransferSlots(limit=3, short_transfer_tokens=16, kinds=False),
        ):
            self.assertFalse(slots.outlasted(9))

    def test_a_transfer_is_short_up_to_the_token_bound(self):
        slots = TransferSlots(limit=1, short_transfer_tokens=16)
        self.assertTrue(slots.is_short(0))
        self.assertTrue(slots.is_short(16))
        self.assertFalse(slots.is_short(17))

    def test_environment_sets_the_limits_and_the_bound(self):
        with patch.dict(
            os.environ,
            {
                "SGLANG_DECODE_MAX_TRANSFER_REQS": "12",
                "SGLANG_DECODE_MAX_LONG_TRANSFER_REQS": "3",
                "SGLANG_DECODE_SHORT_TRANSFER_TOKENS": "8192",
            },
        ):
            slots = TransferSlots.from_env()
            served = ServedPrefixes.from_env()
        self.assertEqual((slots.limit, slots.short_transfer_tokens), (12, 8192))
        slots.count(_unpassed(False, False, False))
        self.assertFalse(slots.has_room(False))
        # A served prefix is known to an eighth of the short bound.
        self.assertEqual(served.block_tokens, 1024)
        with patch.dict(os.environ, {"SGLANG_DECODE_MAX_TRANSFER_REQS": ""}):
            os.environ.pop("SGLANG_DECODE_SHORT_TRANSFER_TOKENS", None)
            os.environ.pop("SGLANG_DECODE_MAX_LONG_TRANSFER_REQS", None)
            slots = TransferSlots.from_env()
            served = ServedPrefixes.from_env()
        self.assertEqual((slots.limit, slots.short_transfer_tokens), (0, 16384))
        self.assertEqual(served.block_tokens, 2048)


class TestServedPrefixes(unittest.TestCase):
    def _served(self, prompt, *, block_tokens=4, max_tokens=1 << 20):
        served = ServedPrefixes(block_tokens=block_tokens, max_tokens=max_tokens)
        served.remember(served.chain(prompt))
        return served

    def test_nothing_is_served_before_a_prompt_is_remembered(self):
        served = ServedPrefixes(block_tokens=4, max_tokens=64)
        self.assertEqual(served.served_tokens(served.chain(list(range(20)))), 0)
        self.assertEqual(len(served), 0)

    def test_a_turn_is_served_up_to_the_last_whole_block_of_the_one_before(self):
        prompt = list(range(100, 118))  # 18 tokens: four whole blocks of 4
        served = self._served(prompt)
        turn = prompt + [1, 2, 3, 4, 5, 6, 7]
        self.assertEqual(served.served_tokens(served.chain(turn)), 16)
        self.assertEqual(served.served_tokens(served.chain(prompt)), 16)
        # A prompt shorter than a block has no block to know it by.
        self.assertEqual(served.chain(prompt[:3]), [])

    def test_a_prompt_is_served_only_as_far_as_it_agrees(self):
        prompt = list(range(40))
        served = self._served(prompt)
        other = prompt[:9] + [999] + prompt[10:]
        # The third block differs, and so does every block after it.
        self.assertEqual(served.served_tokens(served.chain(other)), 8)
        # The same blocks behind a different start are another prompt.
        self.assertEqual(served.served_tokens(served.chain([999] + prompt)), 0)

    def test_prompts_share_the_blocks_of_a_common_prefix(self):
        preamble = list(range(16))
        served = self._served(preamble + [50, 51, 52, 53])
        served.remember(served.chain(preamble + [60, 61, 62, 63]))
        self.assertEqual(len(served), 6)
        self.assertEqual(
            served.served_tokens(served.chain(preamble + [70, 71, 72, 73])), 16
        )

    def test_the_least_recently_used_prompt_is_forgotten_from_its_end(self):
        first, second = list(range(100, 116)), list(range(200, 216))
        served = self._served(first, max_tokens=24)
        served.remember(served.chain(second))
        # Six blocks are kept: the newer prompt whole, the older one's start.
        self.assertEqual(len(served), 6)
        self.assertEqual(served.served_tokens(served.chain(second)), 16)
        self.assertEqual(served.served_tokens(served.chain(first)), 8)

        # A look-up is a use: the prompt just asked for outlives the other.
        served.remember(served.chain(list(range(300, 316))))
        self.assertEqual(served.served_tokens(served.chain(first)), 8)
        self.assertEqual(served.served_tokens(served.chain(second)), 0)

    def test_token_ids_hash_alike_as_a_list_or_an_array(self):
        prompt = list(range(1000, 1040))
        served = self._served(prompt)
        self.assertEqual(served.chain(np.asarray(prompt)), served.chain(prompt))
        self.assertEqual(served.chain(array("q", prompt)), served.chain(prompt))

    def test_a_prompt_is_served_in_the_cache_it_was_computed_in(self):
        prompt = list(range(40))
        served = ServedPrefixes(block_tokens=4, max_tokens=1 << 20)
        served.remember(served.chain(prompt, cache=("prefill-a:8998", 0, None)))
        for cache, tokens in [
            (("prefill-a:8998", 0, None), 40),
            (("prefill-b:8998", 0, None), 0),
            (("prefill-a:8998", 1, None), 0),
            (("prefill-a:8998", 0, "lora-x"), 0),
        ]:
            self.assertEqual(
                served.served_tokens(served.chain(prompt, cache=cache)), tokens
            )

    def test_cleared_it_has_served_nothing(self):
        prompt = list(range(40))
        served = self._served(prompt)
        served.clear()
        self.assertEqual(len(served), 0)
        self.assertEqual(served.served_tokens(served.chain(prompt)), 0)

    def test_a_block_has_a_least_size_however_small_the_short_bound(self):
        with patch.dict(os.environ, {"SGLANG_DECODE_SHORT_TRANSFER_TOKENS": "8"}):
            self.assertEqual(ServedPrefixes.from_env().block_tokens, 64)
        with patch.dict(os.environ, {"SGLANG_DECODE_SHORT_TRANSFER_TOKENS": ""}):
            self.assertEqual(ServedPrefixes.from_env().block_tokens, 2048)

    def test_every_process_hashes_a_prompt_alike(self):
        """The ranks of an engine are processes that classify the same requests
        and must agree. String and bytes hashes differ from one process to the
        next; the chain must not."""
        script = (
            "import importlib.util, sys;"
            "spec = importlib.util.spec_from_file_location('transfer_slots', sys.argv[1]);"
            "module = importlib.util.module_from_spec(spec);"
            "sys.modules['transfer_slots'] = module;"
            "spec.loader.exec_module(module);"
            "served = module.ServedPrefixes(block_tokens=4, max_tokens=64);"
            "print(served.chain(list(range(-3, 37)), cache=('prefill-a:8998', 0, None)))"
        )
        module_file = sys.modules[ServedPrefixes.__module__].__file__
        chains = {
            subprocess.run(
                [sys.executable, "-c", script, module_file],
                env={**os.environ, "PYTHONHASHSEED": seed},
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            for seed in ("1", "2", "random")
        }
        self.assertEqual(
            chains,
            {
                str(
                    ServedPrefixes(block_tokens=4, max_tokens=64).chain(
                        list(range(-3, 37)), cache=("prefill-a:8998", 0, None)
                    )
                )
                + "\n"
            },
        )


class TestDecodePreallocQueueRebootstrapPayload(unittest.TestCase):
    """The decode scheduler builds the rebootstrap ``/generate`` payload; the
    dispatch itself now lives on the kv manager (see
    ``TestCommonKVManagerPrefillRecompute``)."""

    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _sampling_params(self):
        return SimpleNamespace(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            min_p=0.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            ignore_eos=False,
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
            no_stop_trim=False,
        )

    def _new_req(self):
        return SimpleNamespace(
            rid="rid-0",
            origin_input_ids=np.array([1, 2], dtype=np.int32),
            output_ids=[np.int32(3), np.int32(4)],
            sampling_params=self._sampling_params(),
            bootstrap_host="127.0.0.1",
            bootstrap_port=30000,
            bootstrap_room=7,
            priority=10,
            extra_key=None,
            cache_salt=None,
            routing_key=None,
            disagg_prefill_dp_rank=None,
        )

    def test_build_rebootstrap_payload_converts_numpy_ids_to_json_lists(self):
        req = self._new_req()

        # build_rebootstrap_payload lives on Req; exercise it unbound with a
        # namespace that carries the attributes it reads.
        payload = Req.build_rebootstrap_payload(req)

        # origin_input_ids + output_ids[:-1], coerced to plain python ints.
        self.assertEqual(payload["input_ids"], [1, 2, 3])
        self.assertTrue(all(type(x) is int for x in payload["input_ids"]))
        self.assertEqual(payload["sampling_params"]["max_new_tokens"], 1)
        self.assertEqual(payload["bootstrap_room"], 7)
        self.assertIsNone(payload["cache_salt"])
        # The prefill /generate URL is derived from bootstrap info on the decode
        # side, not sent in the payload.
        self.assertNotIn("pd_rebootstrap_prefill_url", payload)
        # Must be JSON-serializable (numpy scalars would raise here).
        json.dumps(payload)

    def test_rebootstrap_lengths_match_prefill_input(self):
        """The decode KV preallocation and admission length must equal the
        token count the prefill recomputes, with or without emitted output."""
        for output_ids in ([], [np.int32(3)], [np.int32(3), np.int32(4)]):
            with self.subTest(num_output_ids=len(output_ids)):
                req = self._new_req()
                req.output_ids = list(output_ids)

                prefill_len = len(Req.build_rebootstrap_payload(req)["input_ids"])

                self.assertEqual(pre_alloc_fill_len(req), prefill_len)
                self.assertEqual(req.output_ids, output_ids)


class TestCommonKVManagerPrefillRecompute(unittest.TestCase):
    """The kv manager owns the shared executor + HTTP session and routes any
    rebootstrap ``/generate`` failure through ``kv_receiver.abort()`` ->
    ``KVPoll.Failed`` so the scheduler's normal transfer-failure streaming runs.
    """

    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _new_manager(self):
        from sglang.srt.disaggregation.common.conn import CommonKVManager

        mgr = CommonKVManager.__new__(CommonKVManager)
        mgr._prefill_recompute_executor = None
        mgr._prefill_recompute_executor_lock = threading.Lock()
        mgr._prefill_recompute_sessions = threading.local()
        mgr.waiting_timeout = 300
        mgr.failure_records = {}
        mgr.failure_lock = threading.Lock()
        # Only the attn-tp/attn-cp group leader on the first PP stage issues the
        # single rebootstrap /generate; default the mock manager to that leader.
        mgr.attn_tp_rank = 0
        mgr.attn_cp_rank = 0
        mgr.pp_rank = 0
        # Decode-side prefill info cache; the rebootstrap /generate URL is derived
        # from here (bootstrap_addr host + self-registered prefill_http_port)
        # instead of a router-injected pd_rebootstrap_prefill_url.
        mgr.prefill_info_table = {}
        return mgr

    def _register_prefill_info(self, mgr, bootstrap_addr, http_port):
        from sglang.srt.disaggregation.common.conn import PrefillServerInfo

        mgr.prefill_info_table[bootstrap_addr] = PrefillServerInfo(
            attn_tp_size=1,
            attn_cp_size=1,
            dp_size=1,
            pp_size=1,
            page_size=1,
            kv_cache_dtype=None,
            follow_bootstrap_room=True,
            prefill_http_port=http_port,
        )

    def _payload(self):
        return {
            "input_ids": [1, 2, 3, 4],
            "rid": "rid-0",
        }

    def test_submit_dispatches_run_to_shared_executor(self):
        mgr = self._new_manager()
        mgr._prefill_recompute_executor = MagicMock()
        receiver = MagicMock(bootstrap_room=7, bootstrap_addr="127.0.0.1:8998")
        self._register_prefill_info(mgr, "127.0.0.1:8998", 30000)

        mgr.submit_prefill_recompute(receiver, self._payload())

        mgr._prefill_recompute_executor.submit.assert_called_once()
        args = mgr._prefill_recompute_executor.submit.call_args[0]
        self.assertEqual(args[0], mgr._run_prefill_recompute)
        self.assertIs(args[1], receiver)
        # URL derived from bootstrap_addr host + registered prefill_http_port.
        self.assertEqual(args[2], "http://127.0.0.1:30000")
        receiver.abort.assert_not_called()

    def test_submit_is_noop_on_non_leader_ranks(self):
        # A retracted request is replicated across every rank in its attention
        # TP/CP group and every PP stage; only the group/first-stage leader must
        # POST the single /generate, or the prefill recomputes it once per rank.
        for attn_tp_rank, attn_cp_rank, pp_rank in (
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
        ):
            with self.subTest(
                attn_tp_rank=attn_tp_rank,
                attn_cp_rank=attn_cp_rank,
                pp_rank=pp_rank,
            ):
                mgr = self._new_manager()
                mgr.attn_tp_rank = attn_tp_rank
                mgr.attn_cp_rank = attn_cp_rank
                mgr.pp_rank = pp_rank
                mgr._prefill_recompute_executor = MagicMock()
                receiver = MagicMock(bootstrap_room=7, bootstrap_addr="127.0.0.1:8998")
                self._register_prefill_info(mgr, "127.0.0.1:8998", 30000)

                mgr.submit_prefill_recompute(receiver, self._payload())

                mgr._prefill_recompute_executor.submit.assert_not_called()
                receiver.abort.assert_not_called()
                self.assertEqual(mgr.failure_records, {})

    def test_submit_unresolved_url_fails_via_abort(self):
        mgr = self._new_manager()
        mgr._prefill_recompute_executor = MagicMock()
        # No prefill_info registered for this bootstrap_addr -> URL unresolved.
        receiver = MagicMock(bootstrap_room=7, bootstrap_addr="127.0.0.1:8998")

        mgr.submit_prefill_recompute(receiver, self._payload())

        receiver.abort.assert_called_once()
        mgr._prefill_recompute_executor.submit.assert_not_called()
        self.assertIn(7, mgr.failure_records)

    def test_run_aborts_on_http_error(self):
        mgr = self._new_manager()
        session = MagicMock()
        session.post.return_value = SimpleNamespace(status_code=500, text="boom")
        mgr._prefill_recompute_sessions.session = session
        receiver = MagicMock(bootstrap_room=7)

        mgr._run_prefill_recompute(receiver, "http://prefill", self._payload())

        session.post.assert_called_once()
        receiver.abort.assert_called_once()
        self.assertIn(7, mgr.failure_records)

    def test_run_aborts_on_exception(self):
        mgr = self._new_manager()
        session = MagicMock()
        session.post.side_effect = RuntimeError("network down")
        mgr._prefill_recompute_sessions.session = session
        receiver = MagicMock(bootstrap_room=7)

        mgr._run_prefill_recompute(receiver, "http://prefill", self._payload())

        receiver.abort.assert_called_once()
        self.assertIn(7, mgr.failure_records)

    def test_run_success_does_not_abort(self):
        mgr = self._new_manager()
        session = MagicMock()
        session.post.return_value = SimpleNamespace(status_code=200, text="")
        mgr._prefill_recompute_sessions.session = session
        receiver = MagicMock(bootstrap_room=7)

        mgr._run_prefill_recompute(receiver, "http://prefill", self._payload())

        session.post.assert_called_once()
        receiver.abort.assert_not_called()
        self.assertEqual(mgr.failure_records, {})


class TestDecodePrebuilt(unittest.TestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _new_scheduler(
        self, *, enable_overlap: bool, use_overlap_streams: bool = True
    ) -> Scheduler:
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.grammar_manager = MagicMock()
        scheduler.grammar_manager.has_waiting_grammars.return_value = False
        scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        scheduler.enable_priority_scheduling = False
        scheduler.running_batch = MagicMock()
        scheduler.running_batch.batch_size.return_value = 0
        scheduler.req_to_token_pool = MagicMock(size=1)
        scheduler.token_to_kv_pool_allocator = MagicMock()
        scheduler.tree_cache = MagicMock()
        scheduler.model_config = MagicMock()
        scheduler.enable_overlap = enable_overlap
        # Single-stream overlap (TPU): init_overlap creates no schedule_stream.
        scheduler.use_overlap_streams = use_overlap_streams
        scheduler.spec_algorithm = MagicMock()
        scheduler.max_running_requests = 1
        scheduler.future_map = MagicMock()
        scheduler.policy = MagicMock()
        if use_overlap_streams:
            scheduler.schedule_stream = MagicMock()
        scheduler.forward_stream = MagicMock()
        scheduler.ngram_embedding_manager = MagicMock()
        scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        scheduler.running_reqs = KeyedReqList(ListKind.DECODING)
        return scheduler

    def test_waiting_queue_is_sorted_before_prebuilt_selection(self):
        scheduler = self._new_scheduler(enable_overlap=False)
        original_waiting_queue = [
            MagicMock(rid="low", owner_list=None),
            MagicMock(rid="high", owner_list=None),
        ]
        move(original_waiting_queue, scheduler.waiting_queue)
        scheduler.waiting_queue[0].priority = 1
        scheduler.waiting_queue[1].priority = 10
        scheduler.enable_priority_scheduling = True
        scheduler.policy.calc_priority.side_effect = lambda waiting_queue, _: sorted(
            waiting_queue, key=lambda req: -req.priority
        )

        new_batch = MagicMock()
        new_batch.is_empty.return_value = False
        # get_new_prebuilt_batch reads the published disagg config
        # (disaggregation_decode_enable_radix_cache).
        with (
            patch(
                "sglang.srt.disaggregation.decode.ScheduleBatch.init_new",
                return_value=new_batch,
            ) as init_new,
            get_context().override_server_args(
                disaggregation_decode_enable_radix_cache=False
            ),
        ):
            ret = SchedulerDisaggregationDecodeMixin.get_new_prebuilt_batch(
                scheduler, scheduler.running_batch
            )

        self.assertIs(ret, new_batch)
        scheduler.policy.calc_priority.assert_called_once_with(
            ANY, scheduler.running_batch
        )
        selected_reqs = init_new.call_args.args[0]
        self.assertEqual([req.rid for req in selected_reqs], ["high"])
        self.assertEqual([req.rid for req in scheduler.waiting_queue], ["low"])

    def test_overlap_waits_for_forward_before_processing_prebuilt(self):
        scheduler = self._new_scheduler(enable_overlap=True)
        move([MagicMock(rid="request", owner_list=None)], scheduler.waiting_queue)

        call_order = []
        new_batch = MagicMock()
        new_batch.is_empty.return_value = False
        new_batch.prepare_for_prebuilt.side_effect = lambda: call_order.append(
            "prepare"
        )
        scheduler.schedule_stream.wait_stream.side_effect = lambda _: call_order.append(
            "wait"
        )
        new_batch.process_prebuilt.side_effect = lambda *_: call_order.append("process")

        with (
            patch(
                "sglang.srt.disaggregation.decode.ScheduleBatch.init_new",
                return_value=new_batch,
            ),
            get_context().override_server_args(
                disaggregation_decode_enable_radix_cache=False
            ),
        ):
            ret = SchedulerDisaggregationDecodeMixin.get_new_prebuilt_batch(
                scheduler, scheduler.running_batch
            )

        self.assertIs(ret, new_batch)
        scheduler.schedule_stream.wait_stream.assert_called_once_with(
            scheduler.forward_stream
        )
        self.assertEqual(call_order, ["prepare", "wait", "process"])

    def test_single_stream_overlap_has_no_schedule_stream_to_wait_on(self):
        # TPU runs overlap on one stream and never creates schedule_stream.
        scheduler = self._new_scheduler(enable_overlap=True, use_overlap_streams=False)
        self.assertFalse(hasattr(scheduler, "schedule_stream"))
        move([MagicMock(rid="request", owner_list=None)], scheduler.waiting_queue)

        call_order = []
        new_batch = MagicMock()
        new_batch.is_empty.return_value = False
        new_batch.prepare_for_prebuilt.side_effect = lambda: call_order.append(
            "prepare"
        )
        new_batch.process_prebuilt.side_effect = lambda *_: call_order.append("process")

        with (
            patch(
                "sglang.srt.disaggregation.decode.ScheduleBatch.init_new",
                return_value=new_batch,
            ),
            get_context().override_server_args(
                disaggregation_decode_enable_radix_cache=False
            ),
        ):
            ret = SchedulerDisaggregationDecodeMixin.get_new_prebuilt_batch(
                scheduler, scheduler.running_batch
            )

        self.assertIs(ret, new_batch)
        self.assertEqual(call_order, ["prepare", "process"])

    def test_prebuilt_requests_run_from_their_admission(self):
        """Admission moves the requests from waiting into running."""
        scheduler = self._new_scheduler(enable_overlap=False)
        scheduler.req_to_token_pool = MagicMock(size=2)
        scheduler.max_running_requests = 2
        scheduler.kv_checksum_computer = None
        scheduler.enable_hisparse = False
        scheduler.scheduler_stage_metrics = None
        scheduler.update_running_batch = lambda batch: batch
        scheduler.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda batch: batch
        )
        kept = FakeReq(
            rid="kept",
            kv=SimpleNamespace(restore_done_event=None, kv_committed_len=None),
            init_next_round_input=lambda tree_cache: None,
            finished_reason=None,
        )
        kept.finished = lambda: kept.finished_reason is not None
        move([kept], scheduler.waiting_queue)

        def lists_of(req):
            return [
                reqs.kind
                for reqs in (scheduler.waiting_queue, scheduler.running_reqs)
                if req in reqs
            ]

        scheduler.batch_result_processor = SimpleNamespace(
            process_batch_result_prebuilt=lambda batch: None
        )

        class _Batch(SimpleNamespace):
            def is_empty(self):
                return not self.reqs

            def filter_batch(self):
                self.reqs = [req for req in self.reqs if not req.finished()]

        with (
            patch(
                "sglang.srt.disaggregation.decode.ScheduleBatch.init_new",
                side_effect=lambda reqs, *args: _Batch(
                    reqs=list(reqs),
                    prepare_for_prebuilt=lambda: None,
                    process_prebuilt=lambda future_map: None,
                ),
            ),
            patch("sglang.srt.disaggregation.decode.set_time_batch"),
            patch("sglang.srt.disaggregation.decode.set_schedule_time_batch"),
            get_context().override_server_args(
                disaggregation_decode_enable_radix_cache=False
            ),
        ):
            plan = (
                SchedulerDisaggregationDecodeMixin.get_next_disagg_decode_batch_to_run(
                    scheduler, ScheduleBatch(reqs=[])
                )
            )

        self.assertEqual(plan.running_batch.reqs, [kept])
        self.assertEqual(lists_of(kept), [ListKind.DECODING])


if __name__ == "__main__":
    unittest.main()
