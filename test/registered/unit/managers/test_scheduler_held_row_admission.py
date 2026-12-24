"""A request that already holds a req_to_token row is not counted twice at admission (#38118, #35537),
and a parked chunked request lets no one be admitted ahead of it."""

import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.backend_extension import (
    SchedulerExtension,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import get_context, get_parallel

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

NUM_ROWS = 4


class _Req:
    owner_list = None

    def __init__(self, holds_row):
        self.kv = SimpleNamespace(holds_kv=holds_row)
        self.beam_group = None
        self.token_indices_to_pool = None

    def init_next_round_input(self, tree_cache=None, **_):
        pass


class _Adder(PrefillAdder):
    """Admits whatever the gate lets through; the final chunk joins first."""

    def __init__(self, *args, **kwargs):
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.rem_chunk_tokens = 0

    def add_chunked_req(self, req):
        self.can_run_list.append(req)
        return None

    def budget_state(self):
        return AddReqResult.CONTINUE

    def add_one_req(
        self, req, has_chunked_req, truncation_align_size, chunk_tokens_cap=None
    ):
        self.can_run_list.append(req)
        return AddReqResult.CONTINUE


class _SharingAdder(_Adder):
    """The chunked request runs a mid-prefill chunk that leaves 1024 tokens of the
    pass; as in PrefillAdder, a request that would start a second chunked prefill
    beside it ends admission."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rem_chunk_tokens = 1024

    def add_chunked_req(self, req):
        self.can_run_list.append(req)
        return req

    def add_one_req(
        self, req, has_chunked_req, truncation_align_size, chunk_tokens_cap=None
    ):
        if len(req.origin_input_ids) > self.rem_chunk_tokens:
            return AddReqResult.OTHER
        self.rem_chunk_tokens -= len(req.origin_input_ids)
        self.can_run_list.append(req)
        return AddReqResult.CONTINUE


class _ParkingAdder(_Adder):
    """The chunked request finds no budget and stays out of the batch."""

    def add_chunked_req(self, req):
        return req


class _BatchBuilt(Exception):
    pass


class TestHeldRowAdmission(CustomTestCase):
    def _scheduler(
        self, disaggregation_mode, running, final_chunk, waiting, adder_class=_Adder
    ):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(waiting, s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        move([final_chunk], s.chunked_reqs)
        s.min_free_slots_delayer = None
        s.invariant_checker = Mock()
        s.policy = Mock(
            _bounded_active=False,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
            admission_candidates=lambda waiting: iter(waiting),
        )
        s.policy.shortest_prefill_chunk_limit.return_value = None
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = 8192
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: adder_class
        s.scheduler_extension = SchedulerExtension()
        s.request_retirer = None
        s.page_size = 1
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None, storage_prefetch_retries=None
        )
        s.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=None, pools_share_memory=False
        )
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = 1 << 20
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = NUM_ROWS
        s.pp_prefill_running_cap = None
        s.dllm_config = None
        s.enable_lora = False
        s.disaggregation_mode = disaggregation_mode
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = []
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s.model_config = None
        s.enable_overlap = False
        s.spec_algorithm = None
        # The final chunk and the running requests hold rows; one row is free.
        s.req_to_token_pool = SimpleNamespace(
            available_size=lambda: NUM_ROWS - len(running) - 1
        )
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        return s

    def _admitted(self, disaggregation_mode):
        running = [_Req(holds_row=True), _Req(holds_row=True)]
        final_chunk = _Req(holds_row=True)
        waiting = _Req(holds_row=False)
        running_batch = ScheduleBatch(reqs=running)
        s = self._scheduler(disaggregation_mode, running, final_chunk, [waiting])

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None, running_batch=running_batch
                )
        return (
            built.exception.args[0],
            running_batch.batch_is_full,
            final_chunk,
            waiting,
        )

    def test_final_chunk_leaves_the_free_row_to_a_waiting_request(self):
        for mode in (DisaggregationMode.NULL, DisaggregationMode.PREFILL):
            with self.subTest(mode=mode):
                can_run_list, batch_is_full, final_chunk, waiting = self._admitted(mode)
                self.assertEqual(can_run_list, [final_chunk, waiting])
                self.assertFalse(batch_is_full)

    def test_chunk_share_passes_over_a_request_too_long_to_join(self):
        """Under chunk sharing, a request too long for what the continuing chunk
        leaves keeps its queue place and no longer blocks a shorter one behind it."""
        from sglang.srt.managers.schedule_policy import SchedulePolicy
        from sglang.srt.mem_cache.radix_cache import RadixCache

        running = [_Req(holds_row=True), _Req(holds_row=True)]
        chunk = _Req(holds_row=True)
        cold, turn = _Req(holds_row=False), _Req(holds_row=False)
        for req, uncached in ((cold, 200000), (turn, 500)):
            req.origin_input_ids = [0] * uncached
            req.output_ids = []
            req.num_matched_prefix_tokens = 0
            req.cache_request_handle = None
        s = self._scheduler(
            DisaggregationMode.NULL, running, chunk, [cold, turn], _SharingAdder
        )
        s.policy = SchedulePolicy(
            "fcfs",
            RadixCache.create_simulated(),
            False,
            False,
            False,
            prefill_chunk_share_min_tokens=1024,
        )
        s.policy.calc_priority = lambda waiting, *args, **kwargs: list(waiting)
        s.policy.continuing_chunk_limit = Mock(return_value=3072)

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=running),
                )
        self.assertEqual(built.exception.args[0], [chunk, turn])
        self.assertEqual(list(s.waiting_queue), [cold])

    def test_parked_chunk_admits_no_waiting_request(self):
        running = [_Req(holds_row=True)]
        parked = _Req(holds_row=True)
        waiting = _Req(holds_row=False)
        running_batch = ScheduleBatch(reqs=running)
        s = self._scheduler(
            DisaggregationMode.NULL, running, parked, [waiting], _ParkingAdder
        )
        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=_BatchBuilt),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            new_batch, _ = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=running_batch
            )
        self.assertIsNone(new_batch)
        self.assertIs(s.chunked_req, parked)
        self.assertEqual(list(s.waiting_queue), [waiting])


class TestBoundedV2SkippedAdmission(TestHeldRowAdmission):
    def test_each_temporary_skip_can_use_fixed_next_batch(self):
        from sglang.srt.managers.schedule_policy import SchedulePolicy
        from sglang.srt.mem_cache.radix_cache import RadixCache

        for reason in ("lora", "pooling", "prefetch", "device_hit_loss", "staging"):
            with self.subTest(reason=reason):
                running = [_Req(True), _Req(True)]
                final_chunk = _Req(True)
                waiting = [_Req(False) for _ in range(130)]
                blocked = set(waiting[:64])
                for i, req in enumerate(running + [final_chunk] + waiting):
                    req.rid = str(i)
                    req.num_matched_prefix_tokens = 0
                    req.lora_id = "loaded"
                    req.finished = lambda: False
                    req.cache_request_handle = req
                    req.time_stats = Mock()
                s = self._scheduler(
                    DisaggregationMode.NULL, running, final_chunk, waiting
                )
                s.policy = SchedulePolicy(
                    "lpm", RadixCache.create_simulated(), False, False, False
                )
                s.policy._should_start_bounded_batch = Mock(return_value=True)
                s.policy._compute_prefix_matches = Mock(return_value=set())
                s.policy._touch_waiting_prefixes = Mock()
                s.policy.shortest_prefill_chunk_limit = Mock(return_value=None)
                if reason == "lora":
                    s.enable_lora = True
                    s.lora_drainer = None
                    s.can_schedule_lora_req = lambda req, _: req not in blocked
                elif reason == "pooling":
                    for req in blocked:
                        req.token_indices_to_pool = [0]
                else:
                    s.enable_hicache_storage = True
                    s.tree_cache.check_prefetch_progress = lambda req: (
                        reason != "prefetch" or req not in blocked
                    )
                    s.tree_cache.pop_prefetch_loaded_span = lambda _: (0, 0)
                    s._prefetch_after_device_hit_loss = lambda req: (
                        reason == "device_hit_loss" and req in blocked
                    )
                    if reason == "staging":
                        s.tree_cache.buffer_pipeline = SimpleNamespace(
                            prepare_staged_prefetch=lambda req: req not in blocked
                        )

                def capture(can_run_list, *args, **kwargs):
                    raise _BatchBuilt(list(can_run_list))

                with (
                    get_context().override_server_args(
                        pp_max_micro_batch_size=NUM_ROWS
                    ),
                    patch.object(ScheduleBatch, "init_new", side_effect=capture),
                    patch("sglang.srt.managers.scheduler.set_time_batch"),
                ):
                    with self.assertRaises(_BatchBuilt) as built:
                        s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=running))
                self.assertEqual(built.exception.args[0], [final_chunk, waiting[64]])
                self.assertTrue(s.policy._bounded_next_selected)
                self.assertTrue(
                    all(req not in blocked for req in built.exception.args[0])
                )


class TestPPPrefillRunningCap(CustomTestCase):
    """A PP disaggregated prefill has rows past max_running_requests for requests
    past their result; the cap counts only the rows of requests before it."""

    POOL_ROWS = 16
    CAP = 4

    def _allocatable(
        self,
        *,
        running_rows: int,
        transferring: int = 0,
        held_aborts: int = 0,
        num_held_rows: int = 0,
        pool_rows: int = POOL_ROWS,
        pre_alloc_rows: int = 0,
        cap: Optional[int] = CAP,
    ) -> int:
        s = Scheduler.__new__(Scheduler)
        s.pp_prefill_running_cap = cap
        s.disagg_prefill_transfer_queue = [object()] * transferring
        s._deferred_chunked_sender_aborts = [object()] * held_aborts
        used = running_rows + transferring + held_aborts
        # A plain pool has every row in size; a RequestTable keeps the reserve
        # in pre_alloc_size.
        s.req_to_token_pool = SimpleNamespace(
            size=pool_rows,
            pre_alloc_size=pre_alloc_rows,
            available_size=lambda: pool_rows + pre_alloc_rows - used,
        )
        s.running_batch = None
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        with get_context().override_server_args(pp_max_micro_batch_size=64):
            return s.get_num_allocatable_reqs(0, num_held_rows=num_held_rows)

    def test_cap_bounds_an_empty_pool(self):
        self.assertEqual(self._allocatable(running_rows=0), self.CAP)

    def test_running_rows_count_toward_the_cap(self):
        self.assertEqual(self._allocatable(running_rows=3), 1)
        self.assertEqual(self._allocatable(running_rows=self.CAP), 0)

    def test_transferring_and_held_rows_leave_the_cap(self):
        self.assertEqual(
            self._allocatable(running_rows=2, transferring=3, held_aborts=2), 2
        )
        self.assertEqual(
            self._allocatable(transferring=self.CAP, held_aborts=1, running_rows=0),
            self.CAP,
        )

    def test_continuing_chunk_is_not_counted_twice(self):
        # The chunk holds one of the cap's rows and is admitted again.
        self.assertEqual(self._allocatable(running_rows=self.CAP, num_held_rows=1), 1)

    def test_free_rows_still_bound_it(self):
        self.assertEqual(
            self._allocatable(
                running_rows=0, transferring=3, held_aborts=3, pool_rows=8
            ),
            2,
        )

    def test_reserve_kept_in_pre_alloc_size(self):
        table = dict(pool_rows=self.CAP, pre_alloc_rows=self.CAP)
        self.assertEqual(self._allocatable(running_rows=0, **table), self.CAP)
        self.assertEqual(self._allocatable(running_rows=2, transferring=3, **table), 2)
        self.assertEqual(
            self._allocatable(running_rows=1, transferring=self.CAP, **table), 3
        )
        self.assertEqual(
            self._allocatable(running_rows=3, transferring=self.CAP, **table), 1
        )

    def test_no_cap_leaves_the_free_rows(self):
        self.assertEqual(
            self._allocatable(running_rows=2, transferring=3, cap=None),
            self.POOL_ROWS - 5,
        )

    def test_no_cap_matches_the_base_budget(self):
        """Without extra slots (no cap) the budget is the base one: the free rows,
        whatever is transferring or held."""
        for transferring, held in ((0, 0), (3, 2)):
            with self.subTest(transferring=transferring, held=held):
                self.assertEqual(
                    self._allocatable(
                        running_rows=2,
                        transferring=transferring,
                        held_aborts=held,
                        cap=None,
                    ),
                    self.POOL_ROWS - 2 - transferring - held,
                )


class _MetadataSized(Exception):
    pass


class TestPPPrefillMetadataBuffers(CustomTestCase):
    """Transferring requests in extra slots still hold a metadata buffer."""

    def _buffer_size(self, *, extra_slots: int, pp_size: int) -> int:
        s = Scheduler.__new__(Scheduler)
        s.max_running_requests = 8
        s.draft_worker = None
        s.spec_algorithm = SimpleNamespace(carries_draft_hidden_states=lambda: False)
        s.model_config = SimpleNamespace(hf_config=SimpleNamespace())
        s._hosts_rust_server = lambda: False

        def sized(size):
            raise _MetadataSized(size)

        with (
            get_context().override_server_args(
                disaggregation_mode="prefill",
                disaggregation_transfer_backend="tpu-sync",
                disaggregation_prefill_extra_slots=extra_slots,
            ),
            get_parallel().override(pp_size=pp_size),
            patch.object(scheduler_module, "get_dsa_seed_metadata_dim", return_value=0),
            patch.object(
                scheduler_module, "ReqToMetadataIdxAllocator", side_effect=sized
            ),
            self.assertRaises(_MetadataSized) as built,
        ):
            s.init_disaggregation()
        return built.exception.args[0]

    def test_zero_extra_slots_keep_the_base_size(self):
        self.assertEqual(self._buffer_size(extra_slots=0, pp_size=2), 8 * 2)

    def test_extra_slots_add_their_buffers(self):
        self.assertEqual(self._buffer_size(extra_slots=4, pp_size=2), (8 + 4) * 2)
        self.assertEqual(self._buffer_size(extra_slots=4, pp_size=1), 8 * 2)


if __name__ == "__main__":
    unittest.main()
