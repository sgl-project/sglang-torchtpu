"""Exercise the real PD scheduler loops with CPU waves and mocked model work."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from parameterized import parameterized

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch  # noqa: E402

from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.managers import scheduler_pp_mixin  # noqa: E402
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang_tpu.pp_buffered import PPBufferedHandoff, Transport  # noqa: E402
from sglang_tpu.pp_scheduler import TpuPipelineTransport  # noqa: E402
from sglang_tpu.pp_wave import PPWave  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class EndSchedule(Exception):
    pass


def batch(mode):
    return SimpleNamespace(forward_mode=mode, reqs=[])


class _Done:
    def wait(self):
        return True


class _NullTransport(Transport):
    """Device primitives of the buffered hand-off that do nothing, for a loop
    that runs one stage on its own."""

    def landing_buffer(self, shape, dtype, device):
        return torch.zeros(shape, dtype=dtype, device=device)

    def recv_list(self, tensors, src, tag):
        return _Done()

    def send_list(self, tensors, dst, tag):
        return _Done()

    def wait_landed(self, tensor):
        pass

    def flush(self, tensors):
        list(tensors)

    def materialize(self, tensors):
        list(tensors)

    def flush_all(self):
        pass

    def fence(self):
        return SimpleNamespace(synchronize=lambda: None, query=lambda: True)


def run_loop(
    mode,
    schedule,
    rank,
    *,
    use_wave=True,
    depth=1,
    handoff="wave",
    trace=False,
    trace_release=False,
    size=4,
    unified=False,
    setup=None,
):
    """trace=True also records each hand-off and each processed result."""
    """Run every loop statement, stopping only at the next request-receive turn."""
    scheduler = SchedulerPPMixin()
    scheduler.pp_group = SimpleNamespace(
        rank_in_group=rank,
        world_size=size,
        is_first_rank=rank == 0,
        is_last_rank=rank == size - 1,
    )
    scheduler.pp_group.send_object = Mock(return_value=[])
    scheduler.pp_group.recv_object = Mock(return_value=[])
    scheduler.disaggregation_mode = mode
    scheduler.device_module = Mock()
    scheduler.token_to_kv_pool_allocator = Mock()
    scheduler.waiting_queue = []
    scheduler.disagg_prefill_transfer_queue = []
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(kv_manager=Mock())
    scheduler.disagg_decode_transfer_queue = SimpleNamespace(queue=[])
    scheduler.disagg_decode_prealloc_queue = SimpleNamespace(queue=[])
    scheduler.enable_staging = True
    scheduler.dp_attn_adapter = SimpleNamespace(
        maybe_prepare_mlp_sync_batch=lambda x: x
    )
    step = [-1]
    events = []

    def record(name, value=None):
        events.append((step[0], name, value))

    if handoff == "buffered":
        wave = PPBufferedHandoff(
            rank=rank,
            size=size,
            pp_ranks=tuple(range(size)),
            hidden=4,
            num_aux=0,
            dtype=torch.float32,
            device=torch.device("cpu"),
            max_rows=8,
            rows_of=lambda batch: 2,
            transport=_NullTransport(),
        )
    else:
        wave = PPWave(
            rank=rank,
            size=size,
            rows=8,
            hidden=4,
            dtype=torch.float32,
            device=torch.device("cpu"),
            launcher=lambda x: x,
        )
    wave.begin_iteration = Mock(wraps=wave.begin_iteration)
    wave.receive = Mock(wraps=wave.receive)
    end_iteration = wave.end_iteration

    def hand_off(tensors, **kwargs):
        if trace:
            record("hand-off", tensors is not None)
            if not kwargs.get("wait_for_room", True):
                record("defer")
        return end_iteration(tensors, **kwargs)

    if handoff == "buffered" and trace:
        wait_send_slot = wave.wait_send_slot

        def wait_for_slot():
            record("wait")
            wait_send_slot()

        wave.wait_send_slot = Mock(side_effect=wait_for_slot)
    wave.end_iteration = Mock(side_effect=hand_off)
    # Without a platform transport the stages keep the host channel.
    scheduler._pp_init_wave = Mock(
        return_value=TpuPipelineTransport(wave, size + depth) if use_wave else None
    )

    def recv_requests(**kwargs):
        step[0] += 1
        if step[0] == len(schedule):
            raise EndSchedule
        return [f"request-{step[0]}"]

    scheduler.ingest_requests = recv_requests
    scheduler._process_hicache_events = Mock()
    scheduler.process_pending_chunked_abort = Mock()
    scheduler.process_prefill_chunk = Mock()
    scheduler.maybe_prefetch_staging_for_batch = Mock()
    scheduler.on_idle = Mock()
    scheduler.increment_scheduler_iterations = Mock()
    scheduler.pause_state = SimpleNamespace(may_launch=lambda: True)
    scheduler.invariant_checker = Mock()
    scheduler._apply_war_barrier = Mock()
    scheduler._flush_staging_scatters = Mock()
    scheduler._on_step_processed = Mock()

    def plan(running_batch):
        if trace_release:
            record("admit")
        return SimpleNamespace(
            batch_to_run=schedule[step[0]], running_batch=running_batch
        )

    scheduler.get_next_batch_to_run = lambda running_batch, last_batch: plan(
        running_batch
    )
    scheduler.get_new_batch_prefill = plan
    scheduler.get_next_disagg_decode_batch_to_run = plan
    scheduler._pp_pd_stage_ready = Mock()
    scheduler._pp_pd_create_transfer_votes = Mock()
    scheduler._pp_pd_get_prefill_transferred_ids = Mock(return_value={})
    for name in (
        "_pp_pd_get_bootstrapped_ids",
        "_pp_pd_get_retract_ids",
        "_pp_pd_get_prealloc_ids",
        "_pp_pd_get_decode_transferred_ids",
    ):
        setattr(scheduler, name, Mock(return_value=[]))
    for name in (
        "process_bootstrapped_queue",
        "process_retract_queue",
        "process_prealloc_queue",
        "process_decode_transfer_queue",
        "process_disagg_prefill_transfer_queue",
    ):
        setattr(scheduler, name, Mock(return_value=[]))
    if trace_release:
        scheduler.process_disagg_prefill_transfer_queue.side_effect = lambda *a: (
            record("release") or []
        )
    scheduler._pp_recv_pyobj_from_prev_stage = Mock(return_value=[])
    scheduler._pp_send_pyobj_to_next_stage = Mock(return_value=[])
    scheduler._pp_recv_proxy_tensors = Mock(return_value=PPProxyTensors({}))
    scheduler._pp_send_dict_to_next_stage = Mock(return_value=[])
    copy_event = Mock()

    def preprocess(*args, before_forward=False):
        record("preprocess", before_forward)
        return None, "host-output", copy_event

    scheduler._pp_commit_send_output_work_and_preprocess_output_tensors = preprocess
    scheduler._pp_send_output_to_next_stage = Mock(
        side_effect=lambda *args: record("deferred") or []
    )

    def launch(mb_id, cur_batch, proxy, metadata, queue):
        record("launch", cur_batch)
        if callable(proxy):
            # As _pp_launch_batch: wait for the buffered hand-off's receive.
            proxy = PPProxyTensors(proxy())
        if cur_batch.forward_mode.is_prebuilt():
            assert proxy is None
        elif use_wave and rank != 0:
            assert set(proxy.tensors) == {"hidden_states", "residual"}
        result = SimpleNamespace(
            can_run_cuda_graph=False,
            pp_hidden_states_proxy_tensors=PPProxyTensors(
                {"hidden_states": torch.ones(2, 4), "residual": torch.zeros(2, 4)}
            ),
        )
        if rank == size - 1:
            queue.append((Mock(), PPProxyTensors({"next_token_ids": torch.zeros(2)})))
        return result, Mock()

    scheduler._pp_launch_batch = Mock(side_effect=launch)
    scheduler._pp_process_batch_result = Mock(
        side_effect=lambda *args: record("process") if trace else None
    )
    parallel = SimpleNamespace(
        pp_size=size,
        pp_rank=rank,
        pp_async_batch_depth=depth,
        enable_dsa_prefill_context_parallel=False,
        attn_tp_size=1,
        attn_cp_size=1,
    )
    with (
        # The PP loop fences on torch.accelerator.current_stream(); CPU CI has
        # no accelerator, so stub it like the mocked device_module events.
        patch.object(torch.accelerator, "current_stream"),
        patch.object(scheduler_pp_mixin, "get_parallel", return_value=parallel),
        patch.object(
            scheduler_pp_mixin,
            "get_disagg",
            return_value=SimpleNamespace(
                disaggregation_decode_enable_offload_kvcache=False
            ),
        ),
        patch.object(
            scheduler_pp_mixin,
            "ScheduleBatch",
            side_effect=lambda **kw: SimpleNamespace(**kw),
        ),
    ):
        loop = (
            scheduler.event_loop_pp_disagg_prefill
            if mode == DisaggregationMode.PREFILL
            else scheduler.event_loop_pp_disagg_decode
        )
        if unified:
            loop = scheduler.event_loop_pp
        if setup is not None:
            setup(scheduler, wave, record)
        try:
            loop()
        except EndSchedule:
            pass
    return scheduler, wave, copy_event, events


class TestDisaggregatedBufferedHandoff(unittest.TestCase):
    def _gate_send(self, wave, record, ordinal, error=None):
        """Hold the FIFO until the scheduler actually waits for capacity."""
        release = threading.Event()
        wait_for = wave._cv.wait_for
        scheduler_thread = threading.current_thread()

        def send_list(tensors, dst, tag):
            if wave.sent == ordinal - 1:
                if not release.wait(timeout=5):
                    raise TimeoutError("scheduler never waited for send capacity")
                if error is not None:
                    raise error
            return _Done()

        def wait(predicate):
            if (
                threading.current_thread() is scheduler_thread
                and wave.sent == ordinal - 1
            ):
                record("capacity", len(wave._sends))
                release.set()
            return wait_for(predicate)

        def close():
            release.set()
            if error is None:
                wave.close()
            else:
                with self.assertRaisesRegex(RuntimeError, "send thread failed"):
                    wave.close()

        self.addCleanup(close)
        wave._transport.send_list = send_list
        wave._cv.wait_for = wait

    @parameterized.expand([(2, 1), (2, 2), (8, 1), (8, 2)])
    def test_buffered_transport_tracks_sends_across_slot_reuse(self, size, depth):
        forwards = size + depth + 1
        schedule = [batch(ForwardMode.EXTEND)] * forwards + [None] * (size + depth)
        scheduler, wave, _, events = run_loop(
            DisaggregationMode.PREFILL,
            schedule,
            0,
            handoff="buffered",
            size=size,
            depth=depth,
            trace=True,
            unified=True,
        )
        wave.close()
        transport = scheduler._pp_wave
        self.assertIsInstance(transport, TpuPipelineTransport)
        self.assertEqual(transport.forwards, forwards)
        self.assertEqual(transport.sent, forwards)
        order = self._hand_off_before_results(events)
        self.assertTrue(order)
        self.assertTrue(all(order), order)

    def test_failed_send_precedes_dependent_output_receive(self):
        failure = RuntimeError("link down")
        recv = Mock(side_effect=AssertionError("cannot receive a failed forward"))

        def setup(scheduler, wave, record):
            self._gate_send(wave, record, ordinal=1, error=failure)
            # Exercise the real output exchange, including its blocking recv.
            del scheduler._pp_commit_send_output_work_and_preprocess_output_tensors
            scheduler.pp_group.recv_tensor_dict = recv

        final = batch(ForwardMode.EXTEND)
        final.contains_last_prefill_chunk = True
        for depth, schedule in ((1, [final] * 3), (2, [final, None, final, final])):
            with self.subTest(depth=depth):
                with self.assertRaisesRegex(
                    RuntimeError, "send thread failed"
                ) as raised:
                    run_loop(
                        DisaggregationMode.PREFILL,
                        schedule,
                        0,
                        handoff="buffered",
                        size=2,
                        depth=depth,
                        unified=True,
                        setup=setup,
                    )
                self.assertIs(raised.exception.__cause__, failure)
                recv.assert_not_called()

    def test_full_fifo_retires_completed_send_before_wait(self):
        def setup(scheduler, wave, record):
            # A has completed by C's enqueue. B and C occupy both slots.
            self._gate_send(wave, record, ordinal=2)

        for unified in (True, False):
            for rank in (0, 1):
                with self.subTest(unified=unified, rank=rank):
                    _, wave, _, events = run_loop(
                        DisaggregationMode.PREFILL,
                        [batch(ForwardMode.EXTEND)] * 5,
                        rank,
                        handoff="buffered",
                        size=2,
                        depth=2,
                        trace=True,
                        unified=unified,
                        setup=setup if rank == 0 else None,
                    )
                    if rank == 1:
                        wave.close()
                        wave.wait_send_slot.assert_not_called()
                        self.assertFalse(any(name == "defer" for _, name, _ in events))
                        continue
                    order = [
                        (name, value)
                        for step, name, value in events
                        if step == 3
                        and name in ("defer", "process", "wait", "capacity")
                    ]
                    self.assertEqual(
                        order,
                        [
                            ("defer", None),
                            ("process", None),
                            ("wait", None),
                            ("capacity", 3),
                        ],
                    )
                    self.assertIn(
                        (4, "launch"), [(step, name) for step, name, _ in events]
                    )

    @staticmethod
    def _hand_off_before_results(events):
        """For each step that launches a forward and processes an older
        micro-batch's results, whether its hand-off came first."""
        steps = {}
        for index, (step, name, value) in enumerate(events):
            if name == "hand-off" and not value:
                continue
            steps.setdefault(step, {}).setdefault(name, index)
        return [
            names["hand-off"] < names["process"]
            for names in steps.values()
            if {"launch", "process", "hand-off"} <= set(names)
        ]

    def test_buffered_handoff_sends_before_older_results_are_processed(self):
        """The buffered hand-off queues a forward's activations right after
        the launch, before the output relay and an older micro-batch's
        results; the wave keeps its place at the end of the iteration."""
        for mode, forward in (
            (DisaggregationMode.PREFILL, ForwardMode.EXTEND),
            (DisaggregationMode.DECODE, ForwardMode.DECODE),
        ):
            # Seven forwards in a row: from the fifth on (5 slots, depth 1),
            # a step also processes the results of the forward 4 steps back.
            schedule = [batch(forward)] * 7 + [None] * 10
            for rank in range(3):  # the last stage hands nothing on
                with self.subTest(mode=mode, rank=rank):
                    scheduler, handoff, _, events = run_loop(
                        mode, schedule, rank, handoff="buffered", trace=True
                    )
                    order = self._hand_off_before_results(events)
                    self.assertTrue(order)
                    self.assertTrue(all(order), order)
                    self.assertEqual(handoff.forwards, 7)
                    self.assertEqual(handoff.end_iteration.call_count, len(schedule))
                    if mode == DisaggregationMode.PREFILL:
                        waits = [step for step, name, _ in events if name == "wait"]
                        self.assertEqual(waits, [4, 5, 6])
                        for step in waits:
                            names = [name for i, name, _ in events if i == step]
                            self.assertLess(names.index("process"), names.index("wait"))
                    else:
                        handoff.wait_send_slot.assert_not_called()
                    handoff.close()
                    _, _, _, wave_events = run_loop(mode, schedule, rank, trace=True)
                    wave_order = self._hand_off_before_results(wave_events)
                    self.assertTrue(wave_order)
                    self.assertFalse(any(wave_order), wave_order)


class TestDisaggregatedWave(unittest.TestCase):
    def test_prefill_uses_ici_and_drains_while_processing_transfer_consensus(self):
        schedule = [batch(ForwardMode.EXTEND), None, batch(ForwardMode.EXTEND)] + [
            None
        ] * 17
        for rank in range(4):
            with self.subTest(rank=rank):
                scheduler, wave, copied, _ = run_loop(
                    DisaggregationMode.PREFILL, schedule, rank
                )
                scheduler._pp_init_wave.assert_called_once()
                self.assertEqual(wave.forwards, 2)
                self.assertEqual(wave.begin_iteration.call_count, len(schedule))
                self.assertEqual(wave.end_iteration.call_count, len(schedule))
                self.assertEqual(wave.receive.call_count, 2)
                self.assertEqual(wave.owed, 0)
                self.assertIsNone(wave.pending)
                self.assertEqual(wave.launches, wave.stage0_launches)
                scheduler._pp_recv_proxy_tensors.assert_not_called()
                scheduler._pp_send_dict_to_next_stage.assert_not_called()
                copied.synchronize.assert_called()
                self.assertEqual(scheduler._pp_process_batch_result.call_count, 2)
                self.assertEqual(
                    scheduler.process_pending_chunked_abort.call_count, len(schedule)
                )
                self.assertEqual(
                    scheduler._pp_pd_get_prefill_transferred_ids.call_count,
                    len(schedule),
                )
                scheduler.process_disagg_prefill_transfer_queue.assert_called()
                scheduler.process_bootstrapped_queue.assert_called()
                if rank != 3:
                    forwarded_requests = [
                        call.args[0]
                        for call in scheduler._pp_send_pyobj_to_next_stage.call_args_list
                        if call.args[0] and str(call.args[0][0]).startswith("request-")
                    ]
                    self.assertEqual(len(forwarded_requests), len(schedule))
                scheduler.on_idle.assert_called()

    def test_decode_prebuilt_does_not_exchange_activations_but_advances_drain(self):
        schedule = [
            batch(ForwardMode.PREBUILT),
            batch(ForwardMode.DECODE),
            batch(ForwardMode.PREBUILT),
            None,
            batch(ForwardMode.DECODE),
        ] + [None] * 15
        for rank in range(4):
            with self.subTest(rank=rank):
                scheduler, wave, copied, _ = run_loop(
                    DisaggregationMode.DECODE, schedule, rank
                )
                self.assertEqual(wave.forwards, 2)
                self.assertEqual(
                    [call.args[0] for call in wave.begin_iteration.call_args_list],
                    [False, True, False, False, True] + [False] * 15,
                )
                self.assertEqual(wave.receive.call_count, 2)
                self.assertEqual(wave.end_iteration.call_count, len(schedule))
                self.assertEqual(wave.owed, 0)
                self.assertIsNone(wave.pending)
                self.assertEqual(wave.launches, wave.stage0_launches)
                scheduler._pp_recv_proxy_tensors.assert_not_called()
                scheduler._pp_send_dict_to_next_stage.assert_not_called()
                copied.synchronize.assert_called()
                self.assertEqual(scheduler._pp_launch_batch.call_count, 4)
                self.assertEqual(scheduler._pp_process_batch_result.call_count, 2)
                self.assertEqual(
                    scheduler._pp_pd_get_decode_transferred_ids.call_count,
                    len(schedule),
                )
                scheduler.process_decode_transfer_queue.assert_called()
                scheduler.process_retract_queue.assert_called()
                scheduler.process_prealloc_queue.assert_called()
                scheduler.on_idle.assert_called()

    def test_last_stage_defers_output_until_after_current_forward_in_both_modes(self):
        for mode, forward in (
            (DisaggregationMode.PREFILL, ForwardMode.EXTEND),
            (DisaggregationMode.DECODE, ForwardMode.DECODE),
        ):
            with self.subTest(mode=mode):
                _, _, _, events = run_loop(mode, [batch(forward)] + [None] * 9, 3)
                first = [(name, value) for step, name, value in events if step == 0]
                self.assertEqual(
                    [name for name, _ in first], ["preprocess", "launch", "deferred"]
                )
                self.assertTrue(first[0][1])

    def test_depth_zero_sends_output_after_forward_without_deferred_send(self):
        for mode, forward in (
            (DisaggregationMode.PREFILL, ForwardMode.EXTEND),
            (DisaggregationMode.DECODE, ForwardMode.DECODE),
        ):
            with self.subTest(mode=mode):
                scheduler, _, _, events = run_loop(
                    mode, [batch(forward)] + [None] * 9, 3, depth=0
                )
                first = [name for step, name, _ in events if step == 0]
                self.assertEqual(first, ["launch", "preprocess"])
                scheduler._pp_send_output_to_next_stage.assert_not_called()

    def test_prefill_release_order_follows_the_channel(self):
        """Over the wave the release precedes admission, so rows this iteration's
        consensus frees can be admitted at once; on the host channel it stays
        after result processing."""
        schedule = [batch(ForwardMode.EXTEND)] * 3 + [None] * 9
        for use_wave in (True, False):
            with self.subTest(use_wave=use_wave):
                _, _, _, events = run_loop(
                    DisaggregationMode.PREFILL,
                    schedule,
                    1,
                    use_wave=use_wave,
                    trace=True,
                    trace_release=True,
                )
                steps = {}
                for index, (step, name, _) in enumerate(events):
                    if name in ("admit", "release", "process"):
                        steps.setdefault(step, {})[name] = index
                self.assertTrue(
                    all({"admit", "release"} <= set(s) for s in steps.values())
                )
                processed = [s for s in steps.values() if "process" in s]
                self.assertTrue(processed)
                for order in steps.values():
                    self.assertEqual(order["release"] < order["admit"], use_wave)
                for order in processed:
                    self.assertEqual(order["process"] < order["release"], not use_wave)

    def test_other_backends_retain_proxy_transport_and_output_copy_fence(self):
        for mode, forward in (
            (DisaggregationMode.PREFILL, ForwardMode.EXTEND),
            (DisaggregationMode.DECODE, ForwardMode.DECODE),
        ):
            with self.subTest(mode=mode):
                scheduler, _, copied, events = run_loop(
                    mode, [batch(forward)] + [None] * 9, 1, use_wave=False
                )
                scheduler._pp_init_wave.assert_called_once()
                scheduler._pp_recv_proxy_tensors.assert_called_once()
                scheduler._pp_send_dict_to_next_stage.assert_called_once()
                copied.synchronize.assert_called_once()
                self.assertNotIn("deferred", [name for _, name, _ in events])
                scheduler._pp_send_output_to_next_stage.assert_not_called()


if __name__ == "__main__":
    unittest.main()
