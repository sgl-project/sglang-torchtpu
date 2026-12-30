"""A request that already holds a req_to_token row is not counted twice at admission (#38118, #35537),
and a parked chunked request lets no one be admitted ahead of it."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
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
from sglang.srt.runtime_context import get_context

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
        self.chunked_req_policy_parked = False
        self.skip_on_misfit_rids = set()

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


class _PolicyParkingAdder(_Adder):
    """A caller's policy holds the chunked request out (PrefillAdder.park_chunked_req)."""

    def add_chunked_req(self, req):
        self.chunked_req_policy_parked = True
        return req


class _SkippingAdder(_PolicyParkingAdder):
    """Refuses (OTHER) the requests in ``refuse``; passes over the ones a policy listed."""

    refuse = ()

    def add_one_req(
        self, req, has_chunked_req, truncation_align_size, chunk_tokens_cap=None
    ):
        if req in self.refuse:
            return AddReqResult.OTHER
        self.can_run_list.append(req)
        return AddReqResult.CONTINUE


class TestPolicyParkedChunk(TestHeldRowAdmission):
    """The dormant seams SRPT-style policies drive (SGLANG_TPU_SRPT_PREFILL):
    a chunked request a policy parks lets the waiting requests in and is not the
    built batch's chunked request; a policy's skip list passes over misfits."""

    def _built(self, adder_class, waiting, *, parked=None, running=None):
        running = running or [_Req(holds_row=True)]
        parked = parked or _Req(holds_row=True)
        for i, req in enumerate(waiting):
            req.rid = f"w{i}"
            # A refused request drops its unadmitted match.
            req.kv.holds_mamba = False
            req.session = None
        s = self._scheduler(
            DisaggregationMode.NULL, running, parked, waiting, adder_class
        )
        seen = {}

        def capture(can_run_list, *args, **kwargs):
            seen["chunked_req"] = kwargs.get("chunked_req", "missing")
            raise _BatchBuilt(list(can_run_list))

        with (
            get_context().override_server_args(pp_max_micro_batch_size=8),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            s.req_to_token_pool = SimpleNamespace(available_size=lambda: 8)
            s.max_running_requests = 16
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=running),
                )
        return s, parked, built.exception.args[0], seen["chunked_req"]

    def test_policy_parked_chunk_admits_waiting_requests(self):
        waiting = [_Req(holds_row=False), _Req(holds_row=False)]
        s, parked, can_run, chunked = self._built(_PolicyParkingAdder, waiting)
        self.assertEqual(can_run, waiting)
        # It runs no chunk: the batch does not carry it, and it stays the
        # scheduler's chunked request for the next pass.
        self.assertIsNone(chunked)
        self.assertIs(s.chunked_req, parked)

    def test_skip_list_passes_over_a_misfit(self):
        waiting = [_Req(holds_row=False) for _ in range(3)]
        _SkippingAdder.refuse = (waiting[0],)
        self.addCleanup(setattr, _SkippingAdder, "refuse", ())

        class Listed(_SkippingAdder):
            def add_chunked_req(self, req):
                self.skip_on_misfit_rids = {waiting[0].rid}
                return super().add_chunked_req(req)

        _, _, can_run, _ = self._built(Listed, waiting)
        self.assertEqual(can_run, waiting[1:])

    def test_misfit_not_listed_ends_the_pass(self):
        waiting = [_Req(holds_row=False) for _ in range(3)]
        _SkippingAdder.refuse = (waiting[1],)
        self.addCleanup(setattr, _SkippingAdder, "refuse", ())
        _, _, can_run, _ = self._built(_SkippingAdder, waiting)
        self.assertEqual(can_run, waiting[:1])

    def test_running_chunk_stays_the_batch_chunked_request(self):
        # Flag-off shape: a chunk that runs is the batch's chunked request.
        class Running(_Adder):
            def add_chunked_req(self, req):
                self.can_run_list.append(req)
                return req

        waiting = [_Req(holds_row=False)]
        s, chunk, can_run, chunked = self._built(Running, waiting)
        self.assertEqual(can_run, [chunk] + waiting)
        self.assertIs(chunked, chunk)


class TestRequeuePartialPrefill(CustomTestCase):
    """Scheduler.requeue_partial_prefill: the chunked request goes back to the
    waiting queue as the same request, not an out-of-memory retraction."""

    def test_requeue_keeps_identity_and_shows_the_retained_prefix(self):
        from array import array

        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        req = Req("p", "", array("q", range(4096)), SamplingParams(max_new_tokens=8))
        req.prefix_len = 2048
        req.retracted_stain = False
        req.retraction_count = 0
        req.already_computed = 2048
        req.kv.cache_protected_len = 1792  # the tree keys whole pages only
        req.time_stats.wait_queue_entry_time = 12.5
        req.arrival_processed_tokens = 77
        s = Scheduler.__new__(Scheduler)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move([req], s.chunked_reqs)
        s.tree_cache = Mock()
        s.request_retirer = Mock()
        s.request_retirer.retract.return_value = True

        def retain(r, tree):
            r.retained_prefix_lock = "lock"
            r.retained_prefix_depth = r.prefix_len

        with patch(
            "sglang.srt.managers.scheduler.retain_prefix_lock", side_effect=retain
        ):
            s.requeue_partial_prefill(req)
        s.request_retirer.retract.assert_called_once_with(req, offload_kv=False)
        self.assertIsNone(s.chunked_req)
        self.assertEqual(list(s.waiting_queue), [req])
        # Not an OOM retraction: not stained or counted; its watermark kept, and
        # the prefix it computed is recorded so re-admission logs no hit for it.
        self.assertFalse(req.retracted_stain)
        self.assertEqual(req.retraction_count, 0)
        # The cached-token watermark is kept (monotonic; increments clamp at 0).
        self.assertEqual(req.already_computed, 2048)
        self.assertEqual(req.requeued_computed_len, 2048)
        self.assertEqual(req.num_matched_prefix_tokens, 2048)
        self.assertEqual(req.time_stats.wait_queue_entry_time, 12.5)
        self.assertEqual(req.arrival_processed_tokens, 77)
        self.assertEqual(req.prefix_len, 0)

    def test_requeue_refuses_a_step_in_flight(self):
        s = Scheduler.__new__(Scheduler)
        req = _Req(holds_row=True)
        req.rid = "p"
        req.inflight_steps = 1
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        move([req], s.chunked_reqs)
        with self.assertRaises(AssertionError):
            s.requeue_partial_prefill(req)


if __name__ == "__main__":
    unittest.main()
