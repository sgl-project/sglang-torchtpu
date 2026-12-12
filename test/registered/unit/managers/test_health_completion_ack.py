"""Health probes are acknowledged only by completed inference.

A prefill engine whose model execution stalled kept passing /health_generate
because any scheduler message counted. Now every probe is registered with the
scheduler's health monitor and acknowledged, by rid, only after a batch with
real work has been fully processed: a positive prefill chunk, a decode step or
a verify step whose device results were synchronized. Control and abort
traffic, launches, idle housekeeping, aborted-only or zero-token batches and
failed result processing acknowledge nothing.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import HealthCheckOutput
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.health_monitor import (
    SchedulerHealthMonitor,
)
from sglang.srt.managers.scheduler_components.health_probe import retire_decode_probe
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    FakeReq,
    empty_request_lists,
    leaving_retirer,
)
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

PROBE_RID = f"{HEALTH_CHECK_RID_PREFIX}_probe"
PROBE_IPC = "ipc:///tmp/http_worker_0"


def _recv(rid, http_worker_ipc=None):
    return SimpleNamespace(rid=rid, http_worker_ipc=http_worker_ipc)


def _req(rid, http_worker_ipc=None, aborted=False, finished=False):
    return FakeReq(
        rid=rid,
        http_worker_ipc=http_worker_ipc,
        to_finish=FINISH_ABORT() if aborted else None,
        finished_reason=Mock() if finished else None,
        finished=lambda: finished,
        health_check_admission_seq=0,
        cache_request_handle=Mock(),
    )


def _batch(*reqs, forward_mode=ForwardMode.EXTEND, extend_num_tokens=512):
    return SimpleNamespace(
        reqs=list(reqs),
        forward_mode=forward_mode,
        extend_num_tokens=extend_num_tokens,
        is_dllm=lambda: False,
    )


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class _HostPrebuiltBatch:
    """Host queue/finish behavior without allocating device batch tensors."""

    def __init__(self, reqs):
        self.reqs = list(reqs)
        self.return_logprob = False
        self.prepare_for_prebuilt = Mock()
        self.process_prebuilt = Mock()

    def is_empty(self):
        return not self.reqs

    def batch_size(self):
        return len(self.reqs)

    def filter_batch(self):
        self.reqs = [req for req in self.reqs if not req.finished()]

    def merge_batch(self, other):
        self.reqs.extend(other.reqs)


class TestSchedulerHealthMonitor(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.sent = []
        self.clock = _Clock()
        self.monitor = SchedulerHealthMonitor(
            self.sent.append, dp_rank=3, max_pending=4, ttl_s=40.0, now=self.clock
        )

    def acks(self):
        for output in self.sent:
            self.assertIsInstance(output, HealthCheckOutput)
            self.assertEqual(output.incarnation, self.monitor.incarnation)
            self.assertEqual(output.dp_rank, 3)
        return [(o.rid, o.http_worker_ipc, o.completion_seq) for o in self.sent]

    def test_prefill_chunk_acks_every_pending_probe_once(self):
        self.monitor.register(_recv(PROBE_RID, PROBE_IPC), admitted=False)
        self.monitor.register(
            _recv(f"{PROBE_RID}2", "ipc:///tmp/http_worker_1"), admitted=True
        )

        self.assertTrue(self.monitor.on_batch_completed(_batch(_req("long"))))
        self.assertEqual(
            self.acks(),
            [
                (PROBE_RID, PROBE_IPC, 1),
                (f"{PROBE_RID}2", "ipc:///tmp/http_worker_1", 1),
            ],
        )
        self.assertEqual(self.monitor.pending_rids, [])

        # The rest of a 47-chunk chain does not repeat the acknowledgement.
        for _ in range(46):
            self.monitor.on_batch_completed(_batch(_req("long")))
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.monitor.completion_seq, 47)

    def test_decode_and_verify_steps_count_as_progress(self):
        self.monitor.register(_recv(PROBE_RID), admitted=False)
        self.assertTrue(
            self.monitor.on_batch_completed(
                _batch(
                    _req("r"), forward_mode=ForwardMode.DECODE, extend_num_tokens=None
                )
            )
        )
        self.monitor.register(_recv(PROBE_RID), admitted=False)
        self.assertTrue(
            self.monitor.on_batch_completed(
                _batch(_req("r"), forward_mode=ForwardMode.TARGET_VERIFY)
            )
        )
        self.assertEqual([seq for _, _, seq in self.acks()], [1, 2])

    def test_probe_only_forward_is_real_inference(self):
        self.monitor.register(_recv(PROBE_RID, PROBE_IPC), admitted=True)
        self.assertTrue(
            self.monitor.on_batch_completed(
                _batch(_req(PROBE_RID, PROBE_IPC), extend_num_tokens=1)
            )
        )
        self.assertEqual(self.acks(), [(PROBE_RID, PROBE_IPC, 1)])

    def test_batches_that_prove_nothing_do_not_ack(self):
        self.monitor.register(_recv(PROBE_RID), admitted=False)
        nothing = [
            _batch(),
            _batch(forward_mode=ForwardMode.IDLE, extend_num_tokens=None),
            _batch(
                _req("r"), forward_mode=ForwardMode.PREBUILT, extend_num_tokens=None
            ),
            _batch(_req("r"), forward_mode=ForwardMode.DRAFT_EXTEND_V2),
            _batch(_req("r"), extend_num_tokens=0),
            _batch(_req("r"), extend_num_tokens=None),
            _batch(_req("a", aborted=True), _req("b", aborted=True)),
        ]
        for batch in nothing:
            self.assertFalse(self.monitor.on_batch_completed(batch), batch)
        self.assertEqual(self.sent, [])
        self.assertEqual(self.monitor.completion_seq, 0)
        self.assertEqual(self.monitor.pending_rids, [PROBE_RID])

    def test_sequence_is_monotonic_across_probes(self):
        for i in range(3):
            self.monitor.on_batch_completed(_batch(_req("r")))
        self.monitor.register(_recv(PROBE_RID), admitted=False)
        self.monitor.on_batch_completed(_batch(_req("r")))
        self.assertEqual(self.acks(), [(PROBE_RID, None, 4)])

    def test_deferred_probes_are_handed_back_once(self):
        busy = _recv(PROBE_RID, PROBE_IPC)
        admitted = _recv(f"{PROBE_RID}2")
        self.monitor.register(busy, admitted=False)
        self.monitor.register(admitted, admitted=True)

        self.assertEqual(self.monitor.pop_deferred(), [busy])
        self.assertEqual(self.monitor.pop_deferred(), [])
        # Still pending: the admitted forward acknowledges it later.
        self.assertEqual(self.monitor.pending_rids, [PROBE_RID, f"{PROBE_RID}2"])
        self.monitor.on_batch_completed(_batch(_req(PROBE_RID, PROBE_IPC)))
        self.assertEqual(len(self.sent), 2)

    def test_expired_probes_are_dropped_not_acked(self):
        self.monitor.register(_recv(f"{PROBE_RID}_old"), admitted=False)
        self.clock.now += 39
        new = _recv(f"{PROBE_RID}_new")
        self.monitor.register(new, admitted=False)
        self.clock.now += 2

        self.assertEqual(self.monitor.pop_deferred(), [new])
        self.monitor.on_batch_completed(_batch(_req("r")))
        self.assertEqual(self.acks(), [(f"{PROBE_RID}_new", None, 1)])

    def test_pending_is_bounded(self):
        for i in range(6):
            self.monitor.register(_recv(f"{PROBE_RID}_{i}"), admitted=False)
        self.assertEqual(
            self.monitor.pending_rids, [f"{PROBE_RID}_{i}" for i in range(2, 6)]
        )

    def test_ack_wire_format_round_trips_and_reads_legacy_shape(self):
        import msgspec

        self.monitor.register(_recv(PROBE_RID, PROBE_IPC), admitted=False)
        self.monitor.on_batch_completed(_batch(_req("r")))
        encoder = msgspec.msgpack.Encoder()
        decoder = msgspec.msgpack.Decoder(HealthCheckOutput)
        self.assertEqual(decoder.decode(encoder.encode(self.sent[0])), self.sent[0])

        class Legacy(
            msgspec.Struct, tag="HealthCheckOutput", kw_only=True, array_like=True
        ):
            rid: str = None
            http_worker_ipc: str = None

        legacy = decoder.decode(encoder.encode(Legacy(rid=PROBE_RID)))
        self.assertIsNone(legacy.incarnation)
        self.assertIsNone(legacy.completion_seq)


class TestSchedulerHealthWiring(CustomTestCase):
    """The real Scheduler paths around the monitor."""

    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology(role="scheduler"))

    def _scheduler(self, mode=DisaggregationMode.PREFILL):
        scheduler = Scheduler.__new__(Scheduler)
        self.sent = []
        scheduler.scheduler_stage_metrics = None
        scheduler.disaggregation_mode = mode
        empty_request_lists(scheduler)
        # Plain lists: the test inspects them directly.
        scheduler.waiting_queue = []
        scheduler.disagg_prefill_bootstrap_queue = (
            SimpleNamespace(queue=[]) if mode == DisaggregationMode.PREFILL else None
        )
        # State read by the real is_fully_idle(for_health_check=True).
        scheduler.running_batch = SimpleNamespace(is_empty=lambda: True)
        scheduler.dllm_manager = SimpleNamespace(any_staging_reqs=lambda: False)
        scheduler.last_batch = None
        scheduler.enable_overlap = False
        scheduler.enable_hisparse = False
        scheduler._engine_paused = False
        scheduler.pause_state = SimpleNamespace(paused=False)
        scheduler._pp_microbatches_drained = lambda: True
        scheduler.health_monitor = SchedulerHealthMonitor(self.sent.append, dp_rank=0)
        # process_input_requests collaborators outside the code under test.
        scheduler.session_controller = SimpleNamespace(maybe_reap=lambda now: None)
        scheduler.rust_server = None
        scheduler.flush_wrapper = SimpleNamespace(check_pending=lambda: None)
        scheduler.external_corpus_manager = None
        scheduler._request_dispatcher = lambda recv_req: self._enqueue(
            scheduler, recv_req
        )
        # process_batch_result collaborators.
        scheduler.publish_load_snapshot = Mock(return_value=None)
        scheduler.load_publisher = Mock()
        scheduler.load_inquirer = SimpleNamespace(get_loads=Mock())
        scheduler.batch_result_processor = Mock()
        scheduler.process_batch_result_disagg_prefill = Mock()
        scheduler.tree_cache = Mock()
        scheduler.request_retirer = leaving_retirer()
        scheduler._record_step_counters = Mock()
        scheduler._on_step_processed = Mock()
        scheduler.metrics_reporter = Mock()
        scheduler.enable_fpm = False
        scheduler._maybe_clear_mm_inputs = Mock()
        scheduler.kv_free_fence = None
        return scheduler

    @staticmethod
    def _enqueue(scheduler, recv_req):
        # handle_generate_request -> _add_request_to_queue: a PD prefill parks
        # every new request in the bootstrap queue first.
        req = _req(recv_req.rid, recv_req.http_worker_ipc)
        if scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
            scheduler.disagg_prefill_bootstrap_queue.queue.append(req)
        else:
            scheduler.waiting_queue.append(req)

    def acks(self):
        for output in self.sent:
            self.assertIsInstance(output, HealthCheckOutput)
            self.assertIsNotNone(output.incarnation)
        return [(o.rid, o.http_worker_ipc, o.completion_seq) for o in self.sent]

    def test_busy_engine_acks_with_the_running_batch_not_a_forward(self):
        scheduler = self._scheduler()
        running = _req("running")
        scheduler.running_batch = SimpleNamespace(is_empty=lambda: False)

        scheduler.process_input_requests([_recv(PROBE_RID, PROBE_IPC)])
        self.assertEqual(scheduler.disagg_prefill_bootstrap_queue.queue, [])
        self.assertEqual(self.sent, [])  # registration alone proves nothing

        scheduler.process_batch_result(
            _batch(running, forward_mode=ForwardMode.DECODE, extend_num_tokens=None),
            Mock(),
        )
        self.assertEqual(self.acks(), [(PROBE_RID, PROBE_IPC, 1)])

    def test_control_abort_and_error_traffic_during_stall_acks_nothing(self):
        scheduler = self._scheduler()
        scheduler.running_batch = SimpleNamespace(is_empty=lambda: False)
        scheduler.process_input_requests([_recv(PROBE_RID, PROBE_IPC)])

        # Aborts, flushes and other control requests keep flowing while the
        # forward never completes; so do result-less idle ticks.
        scheduler._request_dispatcher = lambda recv_req: SimpleNamespace(ok=True)
        scheduler.ipc_channels = SimpleNamespace(
            send_to_tokenizer=SimpleNamespace(send_output=Mock())
        )
        scheduler.process_input_requests([_recv("abort-1"), _recv("flush")])
        scheduler.admit_deferred_health_probes()
        self.assertEqual(self.sent, [])
        self.assertEqual(scheduler.health_monitor.pending_rids, [PROBE_RID])

    def test_failed_result_processing_acks_nothing(self):
        scheduler = self._scheduler(mode=DisaggregationMode.NULL)
        scheduler.running_batch = SimpleNamespace(is_empty=lambda: False)
        scheduler.process_input_requests([_recv(PROBE_RID, PROBE_IPC)])
        # The launch happened; the device-to-host copy reports failure.
        scheduler.batch_result_processor.process_batch_result_prefill.side_effect = (
            RuntimeError("async copy failed")
        )

        with self.assertRaises(RuntimeError):
            scheduler.process_batch_result(_batch(_req("r")), Mock())
        self.assertEqual(self.sent, [])

    def test_probe_queued_behind_chunked_prompt_is_acked_by_first_chunk(self):
        scheduler = self._scheduler()
        scheduler.process_input_requests([_recv("long"), _recv(PROBE_RID, PROBE_IPC)])
        self.assertEqual(
            [r.rid for r in scheduler.disagg_prefill_bootstrap_queue.queue],
            ["long", PROBE_RID],
        )
        long_req = scheduler.disagg_prefill_bootstrap_queue.queue[0]

        scheduler.process_batch_result(_batch(long_req), Mock())
        self.assertEqual(self.acks(), [(PROBE_RID, PROBE_IPC, 1)])
        for _ in range(46):
            scheduler.process_batch_result(_batch(long_req), Mock())
        self.assertEqual(len(self.sent), 1)

    def test_probe_deferred_after_last_batch_runs_on_idle(self):
        scheduler = self._scheduler(mode=DisaggregationMode.NULL)
        # The iteration right after the last real batch: last_batch is still
        # set, so the probe is deferred, and no completion will follow.
        scheduler.last_batch = SimpleNamespace(is_empty=lambda: False)
        scheduler.process_input_requests([_recv(PROBE_RID, PROBE_IPC)])
        self.assertEqual(list(scheduler.waiting_queue), [])

        scheduler.admit_deferred_health_probes()  # what on_idle does
        self.assertEqual([r.rid for r in scheduler.waiting_queue], [PROBE_RID])
        scheduler.admit_deferred_health_probes()
        self.assertEqual(len(scheduler.waiting_queue), 1)  # admitted once
        self.assertEqual(self.sent, [])

        probe = scheduler.waiting_queue.pop()
        scheduler.process_batch_result(_batch(probe, extend_num_tokens=1), Mock())
        self.assertEqual(self.acks(), [(PROBE_RID, PROBE_IPC, 1)])

    def test_dp_rank_running_lockstep_idle_batches_admits_deferred_probe(self):
        # Under DP attention a rank with no work of its own still runs IDLE
        # forwards every iteration while a sibling is busy, so on_idle is
        # never reached; those passes prove nothing and must not ack.
        scheduler = self._scheduler(mode=DisaggregationMode.NULL)
        scheduler.last_batch = SimpleNamespace(is_empty=lambda: False)
        scheduler.process_input_requests([_recv(PROBE_RID, PROBE_IPC)])

        scheduler.process_batch_result(
            _batch(forward_mode=ForwardMode.IDLE, extend_num_tokens=None), Mock()
        )
        self.assertEqual(self.sent, [])
        self.assertEqual([r.rid for r in scheduler.waiting_queue], [PROBE_RID])

        probe = scheduler.waiting_queue.pop()
        scheduler.process_batch_result(_batch(probe, extend_num_tokens=1), Mock())
        self.assertEqual(self.acks(), [(PROBE_RID, PROBE_IPC, 1)])

    def test_idle_probe_is_admitted_and_acked_by_its_own_forward(self):
        scheduler = self._scheduler(mode=DisaggregationMode.NULL)
        scheduler.process_input_requests([_recv(PROBE_RID, PROBE_IPC)])
        (probe,) = scheduler.waiting_queue
        self.assertEqual(self.sent, [])

        scheduler.waiting_queue.clear()
        scheduler.process_batch_result(_batch(probe, extend_num_tokens=1), Mock())
        self.assertEqual(self.acks(), [(PROBE_RID, PROBE_IPC, 1)])

    def _prebuilt(self, scheduler, running=()):
        scheduler.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        scheduler.enable_priority_scheduling = False
        scheduler.req_to_token_pool = SimpleNamespace(size=2)
        scheduler.max_running_requests = 2
        scheduler.token_to_kv_pool_allocator = Mock()
        scheduler.model_config = Mock()
        scheduler.spec_algorithm = Mock()
        scheduler.tree_cache = Mock()
        batch = SimpleNamespace(
            reqs=list(running),
            batch_size=lambda: len(running),
            is_empty=lambda: not running,
        )
        if isinstance(scheduler.waiting_queue, list):
            reqs = scheduler.waiting_queue
            scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
            move(reqs, scheduler.waiting_queue)
        for req in scheduler.waiting_queue:
            req.last_node = Mock()
            req.kv = SimpleNamespace(kv_committed_len=None, restore_done_event=None)
            req.init_next_round_input = Mock()
        with (
            patch("sglang.srt.disaggregation.decode.ScheduleBatch.init_new") as build,
            patch("sglang.srt.disaggregation.decode.set_time_batch"),
        ):
            result = scheduler._get_new_prebuilt_batch(batch)
        selected = build.call_args.args[0] if build.called else []
        return result, selected

    def test_decode_probe_finishes_before_new_traffic_is_admitted(self):
        scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
        probe = _req(PROBE_RID, PROBE_IPC)
        user = _req("user")
        scheduler.waiting_queue = [user]
        result, selected = self._prebuilt(scheduler, running=[probe])
        self.assertIsNone(result)
        self.assertEqual(selected, [])
        self.assertEqual(list(scheduler.waiting_queue), [user])
        user.init_next_round_input.assert_not_called()

        # After the probe drains, the user's first decode stays a user-only batch.
        result, selected = self._prebuilt(scheduler)
        self.assertIsNotNone(result)
        self.assertEqual(selected, [user])
        self.assertEqual(list(scheduler.waiting_queue), [])

    def test_decode_queued_probe_does_not_take_a_users_batch_slot(self):
        scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
        probe = _req(PROBE_RID, PROBE_IPC)
        first, second = _req("first"), _req("second")
        scheduler.health_monitor.register(_recv(PROBE_RID, PROBE_IPC), admitted=True)
        scheduler.waiting_queue = [probe, first, second]
        result, selected = self._prebuilt(scheduler)
        self.assertIsNotNone(result)
        self.assertEqual(selected, [first, second])
        self.assertEqual(list(scheduler.waiting_queue), [probe])
        probe.init_next_round_input.assert_not_called()

    def test_decode_running_traffic_acknowledges_queued_probe_without_admitting_it(
        self,
    ):
        scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
        probe = _req(PROBE_RID, PROBE_IPC)
        user = _req("user")
        scheduler.health_monitor.register(_recv(PROBE_RID, PROBE_IPC), admitted=True)
        scheduler.waiting_queue = [probe]
        result, selected = self._prebuilt(scheduler, running=[user])
        self.assertIsNone(result)
        self.assertEqual(selected, [])
        self.assertEqual(list(scheduler.waiting_queue), [probe])
        probe.init_next_round_input.assert_not_called()
        scheduler.process_batch_result(
            _batch(user, forward_mode=ForwardMode.DECODE, extend_num_tokens=None),
            Mock(),
        )
        self.assertEqual(self.acks(), [(PROBE_RID, PROBE_IPC, 1)])
        with patch.object(
            scheduler.request_retirer, "abort", wraps=scheduler.request_retirer.abort
        ) as release:
            result, selected = self._prebuilt(scheduler, running=[user])
            self.assertIsNone(result)
            self.assertEqual(selected, [])
            self.assertEqual(list(scheduler.waiting_queue), [])
            release.assert_called_once_with(probe, checkpoint=False)
            probe.init_next_round_input.assert_not_called()
            self._prebuilt(scheduler, running=[user])
            self.assertEqual(release.call_count, 1)

    def test_decode_probe_acknowledged_during_transfer_releases_on_arrival(self):
        scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
        probe = _req(PROBE_RID, PROBE_IPC)
        user = _req("user")
        scheduler.health_monitor.register(_recv(PROBE_RID, PROBE_IPC), admitted=True)
        scheduler.process_batch_result(
            _batch(user, forward_mode=ForwardMode.DECODE, extend_num_tokens=None),
            Mock(),
        )
        self.assertEqual(self.acks(), [(PROBE_RID, PROBE_IPC, 1)])

        scheduler.waiting_queue = [probe, user]
        with patch.object(
            scheduler.request_retirer, "abort", wraps=scheduler.request_retirer.abort
        ) as release:
            result, selected = self._prebuilt(scheduler)
            self.assertIsNotNone(result)
            self.assertEqual(selected, [user])
            self.assertEqual(list(scheduler.waiting_queue), [])
            release.assert_called_once_with(probe, checkpoint=False)
            probe.init_next_round_input.assert_not_called()

    def test_decode_pending_probe_runs_when_user_traffic_drains_without_completion(
        self,
    ):
        scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
        probe = _req(PROBE_RID, PROBE_IPC)
        user = _req("user")
        scheduler.health_monitor.register(_recv(PROBE_RID, PROBE_IPC), admitted=True)
        scheduler.waiting_queue = [probe]
        with patch.object(
            scheduler.request_retirer, "abort", wraps=scheduler.request_retirer.abort
        ) as release:
            result, selected = self._prebuilt(scheduler, running=[user])
            self.assertIsNone(result)
            self.assertEqual(list(scheduler.waiting_queue), [probe])
            result, selected = self._prebuilt(scheduler)
            self.assertIsNotNone(result)
            self.assertEqual(selected, [probe])
            self.assertEqual(list(scheduler.waiting_queue), [])
            release.assert_not_called()

    def test_decode_acknowledged_probe_uses_normal_retirement(self):
        scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
        scheduler.health_monitor.completion_seq = 1
        probe = _req(PROBE_RID, PROBE_IPC)
        scheduler.waiting_queue = [probe]
        result, selected = self._prebuilt(scheduler)
        self.assertIsNone(result)
        self.assertEqual(selected, [])
        self.assertEqual(list(scheduler.waiting_queue), [])
        scheduler.request_retirer.abort.assert_called_once_with(probe, checkpoint=False)

    def test_retired_probe_releases_host_and_hisparse_state(self):
        scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
        probe = Req(
            rid=PROBE_RID,
            origin_input_text="",
            origin_input_ids=array("q", [0]),
            sampling_params=SamplingParams(max_new_tokens=2),
        )
        probe.kv.req_pool_idx = 1
        probe.kv.kv_allocated_len = probe.kv.kv_committed_len = 1
        hisparse = Mock()
        send = Mock()
        scheduler.request_retirer = RequestRetirer(
            tree_cache=scheduler.tree_cache,
            beam_coordinator=Mock(),
            hisparse_coordinator=hisparse,
            uocr_runtime=None,
            send_abort_output=send,
            stream_output=Mock(),
        )
        with (
            patch(
                "sglang.srt.managers.scheduler_components.request_retirer.discard_kv_cache_backup"
            ) as discard,
            patch(
                "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
            ) as release,
        ):
            retire_decode_probe(scheduler, probe)
        discard.assert_called_once_with(probe, scheduler.tree_cache)
        hisparse.release_request.assert_called_once_with(probe)
        release.assert_called_once_with(probe, scheduler.tree_cache, checkpoint=False)
        send.assert_called_once()
        self.assertTrue(probe.finished())

    def test_a_request_not_yet_admissible_waits_in_its_place(self):
        """A request the backend still holds (_decode_admission_ready) stays
        waiting, ahead of later arrivals, while those behind it are admitted."""
        scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
        held, user = _req("held"), _req("user")
        scheduler.waiting_queue = [held, user]
        scheduler._decode_admission_ready = lambda req: req is not held
        _, selected = self._prebuilt(scheduler)
        self.assertEqual(selected, [user])
        self.assertEqual(list(scheduler.waiting_queue), [held])
        scheduler._decode_admission_ready = lambda req: True
        _, selected = self._prebuilt(scheduler)
        self.assertEqual(selected, [held])

    def test_acknowledged_probe_waits_for_restore_before_retirement(self):
        scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
        self._prebuilt(scheduler)
        probe = _req(PROBE_RID)
        probe.kv = SimpleNamespace(kv_committed_len=None, restore_done_event=Mock())
        move([probe], scheduler.waiting_queue)
        scheduler.health_monitor.completion_seq = 1
        scheduler._start_host_restores = Mock()
        scheduler._host_restores_ready = Mock(return_value=set())
        running = SimpleNamespace(reqs=[], batch_size=lambda: 0, is_empty=lambda: True)
        with (
            get_context().override_server_args(
                disaggregation_decode_host_receive_threshold=0
            ),
            patch("sglang.srt.disaggregation.decode.finish_restore_kv_cache") as finish,
        ):
            self.assertIsNone(scheduler._get_new_prebuilt_batch(running))
            self.assertEqual(list(scheduler.waiting_queue), [probe])
            scheduler.request_retirer.abort.assert_not_called()
            finish.assert_not_called()
            scheduler._host_restores_ready.return_value = {id(probe)}
            leave = scheduler.request_retirer.abort.side_effect
            scheduler.request_retirer.abort.side_effect = lambda req, **kwargs: (
                finish.assert_called_once_with(req, scheduler.tree_cache),
                leave(req, **kwargs),
            )
            self.assertIsNone(scheduler._get_new_prebuilt_batch(running))
        self.assertFalse(scheduler.waiting_queue)
        scheduler.request_retirer.abort.assert_called_once_with(probe, checkpoint=False)

    def test_decode_probe_expiry_does_not_change_rank_admission(self):
        for completed in (False, True):
            with self.subTest(completed=completed):
                ranks = []
                for elapsed in (41, 39):
                    scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
                    clock = _Clock()
                    send = Mock()
                    scheduler.health_monitor = SchedulerHealthMonitor(
                        send, dp_rank=0, ttl_s=40, now=clock
                    )
                    scheduler.health_monitor.register(
                        _recv(PROBE_RID, PROBE_IPC), admitted=True
                    )
                    probe = _req(PROBE_RID, PROBE_IPC)
                    scheduler.waiting_queue = [probe]
                    clock.now += elapsed
                    scheduler.health_monitor.pop_deferred()
                    ranks.append((scheduler, probe, send))
                self.assertEqual(ranks[0][0].health_monitor.pending_rids, [])
                self.assertEqual(ranks[1][0].health_monitor.pending_rids, [PROBE_RID])

                user = _req("user")
                for scheduler, probe, send in ranks:
                    if completed:
                        scheduler.process_batch_result(
                            _batch(user, forward_mode=ForwardMode.DECODE), Mock()
                        )
                    with patch.object(
                        scheduler.request_retirer,
                        "abort",
                        wraps=scheduler.request_retirer.abort,
                    ) as release:
                        result, selected = self._prebuilt(scheduler)
                        if completed:
                            self.assertIsNone(result)
                            self.assertEqual(selected, [])
                            release.assert_called_once_with(probe, checkpoint=False)
                        else:
                            self.assertIsNotNone(result)
                            self.assertEqual(selected, [probe])
                            release.assert_not_called()
                if completed:
                    ranks[0][2].assert_not_called()
                    ranks[1][2].assert_called_once()

    def test_decode_finished_probe_does_not_delay_waiting_user(self):
        for running_user in ((), (_req("running"),)):
            with self.subTest(running_user=bool(running_user)):
                scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
                probe = _req(PROBE_RID, PROBE_IPC, finished=True)
                user = _req("user")
                scheduler.waiting_queue = [user]
                result, selected = self._prebuilt(
                    scheduler, running=(probe, *running_user)
                )
                self.assertIsNotNone(result)
                self.assertEqual(selected, [user])
                self.assertEqual(list(scheduler.waiting_queue), [])

    def test_decode_idle_probe_still_reaches_prebuilt(self):
        scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
        probe = _req(PROBE_RID, PROBE_IPC)
        scheduler.health_monitor.register(_recv(PROBE_RID, PROBE_IPC), admitted=True)
        scheduler.waiting_queue = [probe]
        result, selected = self._prebuilt(scheduler)
        self.assertIsNotNone(result)
        self.assertEqual(selected, [probe])
        self.assertEqual(list(scheduler.waiting_queue), [])
        result.prepare_for_prebuilt.assert_called_once_with()

    def test_decode_probe_runs_when_prebuilt_users_do_no_inference(self):
        for reason in ("one_token", "abort", "stop_token"):
            for capacity in (1, 2):
                with self.subTest(reason=reason, capacity=capacity):
                    scheduler = self._scheduler(mode=DisaggregationMode.DECODE)
                    self._prebuilt(scheduler)
                    scheduler.max_running_requests = capacity
                    scheduler.future_map = Mock()
                    scheduler.kv_checksum_computer = None
                    scheduler.ngram_embedding_manager = Mock()
                    scheduler.output_streamer = Mock()
                    scheduler.dp_attn_adapter = SimpleNamespace(
                        maybe_prepare_mlp_sync_batch=lambda batch: batch
                    )

                    def req(rid, *, probe=False):
                        params = SamplingParams(
                            max_new_tokens=2
                            if probe
                            else (1 if reason == "one_token" else 8),
                            stop_token_ids=[1]
                            if not probe and reason == "stop_token"
                            else None,
                            ignore_eos=probe or reason != "stop_token",
                        )
                        params.normalize(None)
                        request = Req(
                            rid=rid,
                            origin_input_text="",
                            origin_input_ids=array("q", [0]),
                            sampling_params=params,
                        )
                        request.output_ids.append(1)  # Arrived with prefill's token.
                        if reason == "abort" and not probe:
                            request.to_finish = FINISH_ABORT()
                        request.health_check_admission_seq = 0
                        request.last_node = Mock()
                        request.time_stats = Mock()
                        request.init_next_round_input = Mock()
                        return request

                    probe = req(PROBE_RID, probe=True)
                    users = [req(f"user-{i}") for i in range(3)]
                    scheduler.health_monitor.register(_recv(PROBE_RID), admitted=True)
                    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
                    move([probe, *users], scheduler.waiting_queue)
                    scheduler.batch_result_processor.process_batch_result_prebuilt.side_effect = (
                        lambda batch: (
                            SchedulerBatchResultProcessor.process_batch_result_prebuilt(
                                scheduler, batch
                            )
                        )
                    )

                    def update(batch):
                        batch.filter_batch()
                        return batch

                    scheduler.update_running_batch = Mock(side_effect=update)
                    admitted = []

                    def build(reqs, *args):
                        admitted.append(list(reqs))
                        return _HostPrebuiltBatch(reqs)

                    with (
                        get_context().override_server_args(
                            disaggregation_decode_enable_radix_cache=False,
                            enable_hisparse=False,
                        ),
                        patch(
                            "sglang.srt.disaggregation.decode.ScheduleBatch.init_new",
                            side_effect=build,
                        ),
                        patch("sglang.srt.disaggregation.decode.set_time_batch"),
                        patch(
                            "sglang.srt.disaggregation.decode.set_schedule_time_batch"
                        ),
                        patch.object(
                            scheduler.request_retirer,
                            "release",
                            wraps=scheduler.request_retirer.release,
                        ) as release,
                    ):
                        plan = scheduler.get_next_disagg_decode_batch_to_run(
                            _HostPrebuiltBatch([])
                        )
                    self.assertIsNotNone(plan.batch_to_run)
                    self.assertEqual(plan.batch_to_run.reqs, [probe])
                    self.assertEqual(admitted, [users[:capacity], [probe]])
                    self.assertEqual(list(scheduler.waiting_queue), users[capacity:])
                    self.assertTrue(all(user.finished() for user in users[:capacity]))
                    self.assertEqual(release.call_count, capacity)
                    self.assertEqual(
                        self.sent, []
                    )  # Prebuilt output proves no inference.

                    scheduler.process_batch_result(
                        _batch(probe, forward_mode=ForwardMode.DECODE), Mock()
                    )
                    self.assertEqual(
                        [(ack.rid, ack.completion_seq) for ack in self.sent],
                        [(PROBE_RID, 1)],
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
