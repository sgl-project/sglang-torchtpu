"""PP8 PD loops with blocking host messages and asynchronously queued ICI work,
and PP2 with two TP ranks per stage over the buffered hand-off."""

import collections
import queue
import threading
import time
import unittest
from contextlib import contextmanager, nullcontext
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
from sglang.srt.managers.utils import GenerationBatchResult  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from sglang_tpu.pp_buffered import PPBufferedHandoff, Transport  # noqa: E402
from sglang_tpu.pp_scheduler import TpuPipelineTransport  # noqa: E402
from sglang_tpu.pp_wave import PPWave  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class Stopped(Exception):
    pass


class Fabric:
    """Separate FIFO host channels; device launches return before peers arrive."""

    def __init__(self, size):
        self.size = size
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.channels = {}
        self.counts = [0] * size
        self.launches = {}
        self.done = set()
        self.errors = []
        self.steps = [-1] * size
        self.waiting = {}
        self.control_sends = [0] * size
        self.control_waits = [0] * size
        self.max_pending_controls = [0] * size

    def describe(self):
        with self.lock:
            return {
                "steps": list(self.steps),
                "launches": list(self.counts),
                "waiting": dict(self.waiting),
                "queued": {
                    str(key): messages.qsize()
                    for key, messages in self.channels.items()
                    if not messages.empty()
                },
            }

    def channel(self, kind, dst):
        with self.lock:
            return self.channels.setdefault((kind, dst), queue.Queue())

    def send(self, rank, kind, value):
        is_control = kind != "output"
        if is_control:
            with self.lock:
                self.control_sends[rank] += 1
                pending = self.control_sends[rank] - self.control_waits[rank]
                self.max_pending_controls[rank] = max(
                    self.max_pending_controls[rank], pending
                )
        received = threading.Event()
        self.channel(kind, (rank + 1) % self.size).put((value, received))

        def wait():
            self.wait_for(received.is_set, rank, f"send {kind}: {value}")
            if is_control:
                with self.lock:
                    self.control_waits[rank] += 1

        return [SimpleNamespace(work=SimpleNamespace(wait=wait))]

    def receive(self, rank, kind):
        messages = self.channel(kind, rank)
        with self.lock:
            self.waiting[rank] = f"receive {kind}"
        try:
            while not self.stop.is_set():
                try:
                    value, received = messages.get(timeout=0.05)
                except queue.Empty:
                    continue
                received.set()
                return value
            raise Stopped
        finally:
            with self.lock:
                self.waiting.pop(rank, None)

    def wait_for(self, predicate, rank, reason):
        deadline = time.monotonic() + 10
        with self.lock:
            self.waiting[rank] = reason
        try:
            while not predicate():
                if self.stop.wait(0.01):
                    raise Stopped
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"PD control/device progress stalled: {self.describe()}"
                    )
        finally:
            with self.lock:
                self.waiting.pop(rank, None)

    def launch(self, rank, value):
        with self.lock:
            index = self.counts[rank]
            self.counts[rank] += 1
            self.launches[index, rank] = value.clone()

        def result():
            def ready():
                with self.lock:
                    return all(count > index for count in self.counts)

            self.wait_for(ready, rank, f"device launch {index}")
            with self.lock:
                return self.launches[index, (rank - 1) % self.size]

        return SimpleNamespace(result=result)


def mock_scheduler(size, rank, mode, depth):
    scheduler = SchedulerPPMixin()
    # Every stage shares this process, so each thread reads its own topology.
    scheduler.test_parallel = SimpleNamespace(
        pp_size=size,
        pp_rank=rank,
        pp_async_batch_depth=depth,
        enable_dsa_prefill_context_parallel=False,
    )
    scheduler.pp_group = SimpleNamespace(
        rank_in_group=rank,
        world_size=size,
        is_first_rank=rank == 0,
        is_last_rank=rank == size - 1,
    )
    scheduler.disaggregation_mode = mode
    scheduler.waiting_queue = []
    scheduler.disagg_prefill_transfer_queue = []
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(kv_manager=Mock())
    scheduler.disagg_decode_transfer_queue = SimpleNamespace(queue=[])
    scheduler.disagg_decode_prealloc_queue = SimpleNamespace(queue=[])
    scheduler.device_module = Mock()
    scheduler.token_to_kv_pool_allocator = Mock()
    scheduler.forward_stream_ctx = nullcontext()
    scheduler.copy_stream_ctx = nullcontext()
    scheduler.use_overlap_streams = False
    scheduler.enable_staging = False
    scheduler.process_pending_chunked_abort = Mock()
    scheduler.process_prefill_chunk = Mock()
    scheduler.increment_scheduler_iterations = Mock()
    scheduler.pause_state = SimpleNamespace(may_launch=lambda: True)
    scheduler.invariant_checker = Mock()
    scheduler._apply_war_barrier = Mock()
    scheduler._flush_staging_scatters = Mock()
    scheduler._on_step_processed = Mock()
    scheduler.dp_attn_adapter = SimpleNamespace(
        maybe_prepare_mlp_sync_batch=lambda x: x
    )
    scheduler._process_hicache_events = Mock()
    scheduler._pp_pd_stage_ready = Mock()
    # Bootstrap admission takes no cross-stage vote.
    scheduler.process_bootstrapped_queue = Mock()
    return scheduler


def stage(fabric, rank, mode, schedule, depth):
    scheduler = mock_scheduler(fabric.size, rank, mode, depth)
    step = [-1]
    processed = []
    wave = PPWave(
        rank=rank,
        size=fabric.size,
        rows=8,
        hidden=4,
        dtype=torch.float32,
        device=torch.device("cpu"),
        launcher=lambda x: fabric.launch(rank, x),
    )
    scheduler._pp_init_wave = lambda: TpuPipelineTransport(wave, fabric.size + depth)
    scheduler._pp_send_pyobj_to_next_stage = lambda data, async_send=False: fabric.send(
        rank, "raw", data
    )
    scheduler._pp_recv_pyobj_from_prev_stage = lambda: fabric.receive(rank, "raw")

    def send_consensus(data, *, dst, async_send, tag):
        assert dst == (rank + 1) % fabric.size
        assert tag != 0  # Tensor output metadata uses tag zero on this group.
        return fabric.send(rank, ("consensus", tag), data)

    def recv_consensus(*, src, tag):
        assert src == (rank - 1) % fabric.size
        return fabric.receive(rank, ("consensus", tag))

    scheduler.pp_group.send_object = send_consensus
    scheduler.pp_group.recv_object = recv_consensus

    def receive_requests(**kwargs):
        if fabric.stop.is_set():
            raise Stopped
        step[0] += 1
        with fabric.lock:
            fabric.steps[rank] = step[0]
        data = ["requests", step[0]] if rank == 0 else fabric.receive(rank, "raw")
        assert data == ["requests", step[0]], (rank, step[0], data)
        return data

    scheduler.ingest_requests = receive_requests

    def votes(kind):
        def get(*args):
            data = [kind, step[0]] if rank == 0 else fabric.receive(rank, "raw")
            assert data == [kind, step[0]], (rank, step[0], kind, data)
            return data

        return get

    scheduler._pp_pd_get_prefill_transferred_ids = votes("transfer")
    scheduler._pp_pd_get_retract_ids = votes("retract")
    scheduler._pp_pd_get_prealloc_ids = votes("prealloc")
    scheduler._pp_pd_get_decode_transferred_ids = votes("transfer")

    def released(kind):
        def process(data):
            assert data[0] == kind, (rank, kind, data)
            return data

        return process

    scheduler.process_disagg_prefill_transfer_queue = released("transfer")
    scheduler.process_retract_queue = released("retract")
    scheduler.process_prealloc_queue = released("prealloc")
    scheduler.process_decode_transfer_queue = released("transfer")

    def plan(running_batch):
        item = schedule[step[0]] if step[0] < len(schedule) else None
        current = (
            None
            if item is None
            else SimpleNamespace(
                forward_mode=item,
                reqs=[],
                return_logprob=False,
                ordinal=step[0],
                spec_algorithm=SpeculativeAlgorithm.NONE,
            )
        )
        return SimpleNamespace(batch_to_run=current, running_batch=running_batch)

    scheduler.get_new_batch_prefill = plan
    scheduler.get_next_disagg_decode_batch_to_run = plan

    def run_batch(current, proxy):
        if current.forward_mode.is_prebuilt():
            assert proxy is None
            hidden = torch.zeros(8, 4)
        elif rank == 0:
            hidden = torch.full((8, 4), 100.0 + current.ordinal)
        else:
            # A real host read of queued device work. Holding current controls
            # until after this point deadlocks: later ranks cannot queue ICI.
            hidden = proxy["hidden_states"].result()
            assert float(hidden[0, 0]) == 100 + current.ordinal + rank - 1
            hidden = hidden + 1
        return GenerationBatchResult(
            can_run_cuda_graph=False,
            next_token_ids=torch.tensor([current.ordinal]),
            pp_hidden_states_proxy_tensors=PPProxyTensors(
                {"hidden_states": hidden, "residual": torch.zeros_like(hidden)}
            ),
        )

    scheduler.run_batch = run_batch
    scheduler._pp_send_dict_to_next_stage = lambda data, **kwargs: fabric.send(
        rank, "output", data
    )
    scheduler._pp_recv_dict_from_prev_stage = lambda: (
        fabric.receive(rank, "output"),
        None,
    )
    scheduler._pp_prep_batch_result = lambda target, metadata, outputs: SimpleNamespace(
        logits_output=None,
        routed_experts_output=None,
        next_token_ids=outputs["next_token_ids"],
    )

    def process_batch(target, result):
        assert int(result.next_token_ids[0]) == target.ordinal
        processed.append(target.ordinal)

    scheduler._pp_process_batch_result = process_batch
    expected = [
        i
        for i, item in enumerate(schedule)
        if item is not None and not item.is_prebuilt()
    ]

    def idle():
        if processed == expected and wave.owed == 0 and wave.pending is None:
            with fabric.lock:
                fabric.done.add(rank)
                if len(fabric.done) == fabric.size:
                    fabric.stop.set()

    scheduler.on_idle = idle
    return scheduler, wave


@contextmanager
def patched_mixin(stage_parallel, **disagg):
    with (
        # The PP loop fences on torch.accelerator.current_stream();
        # CPU CI has no accelerator, so stub it like device_module.
        patch.object(torch.accelerator, "current_stream"),
        patch.object(
            scheduler_pp_mixin,
            "get_parallel",
            side_effect=lambda: stage_parallel.value,
        ),
        patch.object(
            scheduler_pp_mixin,
            "get_disagg",
            return_value=SimpleNamespace(
                disaggregation_decode_enable_offload_kvcache=False, **disagg
            ),
        ),
        patch.object(
            scheduler_pp_mixin,
            "ScheduleBatch",
            side_effect=lambda **kw: SimpleNamespace(**kw),
        ),
    ):
        yield


class TestMultiStageDisaggregatedWave(unittest.TestCase):
    @parameterized.expand([(1,), (2,)])
    def test_pp8_cold_start_lone_prompt_idle_restart_and_prebuilt(self, depth):
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.DECODE):
            with self.subTest(mode=mode):
                forward = (
                    ForwardMode.EXTEND
                    if mode == DisaggregationMode.PREFILL
                    else ForwardMode.DECODE
                )
                schedule = [forward] + [None] * 16 + [forward]
                if mode == DisaggregationMode.DECODE:
                    schedule = (
                        [ForwardMode.PREBUILT, forward, ForwardMode.PREBUILT]
                        + [None] * 16
                        + [forward]
                    )
                fabric = Fabric(8)
                stages = [
                    stage(fabric, rank, mode, schedule, depth) for rank in range(8)
                ]

                def run(scheduler):
                    stage_parallel.value = scheduler.test_parallel
                    try:
                        loop = (
                            scheduler.event_loop_pp_disagg_prefill
                            if mode == DisaggregationMode.PREFILL
                            else scheduler.event_loop_pp_disagg_decode
                        )
                        loop()
                    except Stopped:
                        pass
                    except Exception as exc:
                        with fabric.lock:
                            fabric.errors.append(exc)
                        fabric.stop.set()

                stage_parallel = threading.local()
                with patched_mixin(stage_parallel):
                    threads = [
                        threading.Thread(target=run, args=(scheduler,), daemon=True)
                        for scheduler, _ in stages
                    ]
                    for thread in threads:
                        thread.start()
                    if not fabric.stop.wait(15):
                        fabric.errors.append(
                            TimeoutError(f"PD loops stalled: {fabric.describe()}")
                        )
                    fabric.stop.set()
                    for thread in threads:
                        thread.join(timeout=2)
                self.assertFalse(any(thread.is_alive() for thread in threads))
                self.assertEqual(fabric.errors, [])
                self.assertEqual(fabric.done, set(range(8)))
                self.assertEqual(len(set(fabric.counts)), 1)
                packets_per_step = 5 if mode == DisaggregationMode.PREFILL else 7
                for rank, (scheduler, _) in enumerate(stages):
                    self.assertGreater(fabric.control_waits[rank], 0)
                    self.assertLessEqual(
                        fabric.max_pending_controls[rank],
                        scheduler.pp_loop_size * packets_per_step,
                    )
                for _, wave in stages:
                    self.assertEqual(wave.forwards, 2)
                    self.assertEqual(wave.owed, 0)


# ===== Stage 0 of PP2 with two TP ranks over the buffered hand-off =====

TP = 2


def _gate(held, force, arm_from=1):
    """Holds the sends `held(sent)` selects until the first decision that can
    defer; `force` makes the retiring send complete before that decision."""
    return SimpleNamespace(
        held=held, force=force, arm_from=arm_from, armed=False, sent=threading.Event()
    )


class TPStage:
    """Forward k completes once both ranks launched it. The last stage's
    outputs of forward k arrive once both ranks' send k landed."""

    def __init__(self, depth, gates):
        self.depth, self.gates = depth, gates
        self.cv = threading.Condition()
        self.stop = threading.Event()
        self.errors = []
        self.launched = [[] for _ in range(TP)]
        self.landed = [0] * TP
        self.retired = collections.defaultdict(dict)
        self.processed = [[] for _ in range(TP)]
        self.events = [[] for _ in range(TP)]

    def wait(self, predicate, why, timeout=8):
        deadline = time.monotonic() + timeout
        with self.cv:
            while not predicate():
                if self.stop.is_set():
                    raise Stopped
                if time.monotonic() > deadline:
                    raise TimeoutError(f"stalled at {why}")
                self.cv.wait(0.005)

    def forward_done(self, k):
        with self.cv:
            return min(map(len, self.launched)) >= k

    def wait_forward(self, k):
        self.wait(lambda: self.forward_done(k), f"forward {k}")


class TPTransport(Transport):
    def __init__(self, stage, t):
        super().__init__()
        self.s, self.t, self.gate, self.wave = stage, t, stage.gates[t], None

    def send_list(self, tensors, dst, tag):
        self.s.wait_forward(tag)
        if self.gate.held(self.wave.sent):
            self.s.wait(self.gate.sent.is_set, f"held send {self.t}.{tag}")
        with self.s.cv:
            self.s.landed[self.t] = tag
        return SimpleNamespace(wait=lambda: True)

    def fence(self):
        s, k = self.s, len(self.s.launched[self.t])
        return SimpleNamespace(
            synchronize=lambda: s.wait_forward(k), query=lambda: s.forward_done(k)
        )

    flush = materialize = flush_all = check_free = lambda self, *args: None


def _tp_gate_hooks(s, scheduler, wave, gate, events):
    """Arms the gate at the first decision that can defer and records the
    decision and the scheduler's capacity waits after it."""

    def release():
        if gate.armed:
            gate.sent.set()

    handoff = scheduler._pp_handoff_after_launch

    def recorded_handoff(mb_id, next_mb_id, result):
        ordinal = scheduler._pp_send_ordinals[next_mb_id]
        first = not gate.armed and result is not None and ordinal >= gate.arm_from
        first = first and scheduler.mbs[next_mb_id] is not None
        if first:
            if gate.force:
                s.wait(lambda: wave.sent >= ordinal, f"send {ordinal}")
            gate.armed = True
            events.append(("arm", None))
        defer = handoff(mb_id, next_mb_id, result)
        if first:
            events.append(("decide", defer))
            if not gate.force:
                release()
        return defer

    wait_for = wave._cv.wait_for

    def capacity_wait(predicate):
        # Releasing the held sends here shows a misplaced wait instead of hanging.
        on_scheduler = threading.current_thread().name == "scheduler"
        if on_scheduler and gate.armed and not gate.sent.is_set():
            events.append(("no-wait" if predicate() else "capacity", len(wave._sends)))
            release()
        return wait_for(predicate)

    scheduler._pp_handoff_after_launch = recorded_handoff
    wave._cv.wait_for = capacity_wait
    return release


def tp_rank(s, t, schedule):
    events, step = s.events[t], [-1]
    scheduler = mock_scheduler(2, 0, DisaggregationMode.PREFILL, s.depth)
    vars(scheduler.test_parallel).update(attn_tp_rank=t, attn_cp_rank=0, tp_size=TP)
    scheduler._pp_pd_get_bootstrapped_ids = Mock(return_value=[])
    scheduler._pp_pd_get_prefill_transferred_ids = Mock(return_value=[])
    scheduler.process_disagg_prefill_transfer_queue = lambda data: data
    scheduler._pp_send_pyobj_to_next_stage = Mock(return_value=[])
    scheduler._pp_send_dict_to_next_stage = Mock(return_value=[])
    transport = TPTransport(s, t)
    wave = transport.wave = PPBufferedHandoff(
        rank=0,
        size=2,
        pp_ranks=(0, 1),
        hidden=4,
        num_aux=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
        max_rows=8,
        depth=s.depth,
        rows_of=lambda batch: 8,
        transport=transport,
    )
    scheduler._pp_init_wave = lambda: TpuPipelineTransport(wave, 2 + s.depth)
    release = _tp_gate_hooks(s, scheduler, wave, s.gates[t], events)

    def ingest(**kwargs):
        if s.stop.is_set():
            raise Stopped
        step[0] += 1
        return []

    def plan(running_batch, last_batch=None):
        item = schedule[step[0]] if step[0] < len(schedule) else None
        current = None
        if item is not None:
            current = SimpleNamespace(
                forward_mode=item,
                reqs=[],
                return_logprob=False,
                ordinal=step[0],
                spec_algorithm=SpeculativeAlgorithm.NONE,
            )
        return SimpleNamespace(batch_to_run=current, running_batch=running_batch)

    def run_batch(current, proxy):
        with wave._cv:
            queued = len(wave._sends)
        events.append(("launch", queued))
        release()
        with s.cv:
            s.launched[t].append(current.ordinal)
        hidden = torch.zeros(8, 4)
        return GenerationBatchResult(
            can_run_cuda_graph=False,
            next_token_ids=torch.tensor([current.ordinal]),
            pp_hidden_states_proxy_tensors=PPProxyTensors(
                {"hidden_states": hidden, "residual": hidden}
            ),
        )

    def recv_outputs():
        k = len(s.processed[t]) + 1
        s.wait(lambda: min(s.landed) >= k, f"outputs of forward {k}")
        return {"next_token_ids": torch.tensor([s.launched[t][k - 1]])}, None

    def process(target, result):
        assert int(result.next_token_ids[0]) == target.ordinal, (t, target.ordinal)
        # The ranks' retirements meet in a TP collective.
        with s.cv:
            slot = s.retired[len(s.processed[t])]
            slot[t] = target.ordinal
        s.wait(lambda: len(slot) == TP, f"retirement {target.ordinal}")
        assert len(set(slot.values())) == 1, slot
        events.append(("process", target.ordinal))
        s.processed[t].append(target.ordinal)

    scheduler.ingest_requests = ingest
    scheduler.get_new_batch_prefill = scheduler.get_next_batch_to_run = plan
    scheduler.run_batch = run_batch
    scheduler._pp_recv_dict_from_prev_stage = recv_outputs
    scheduler._pp_prep_batch_result = lambda target, metadata, outputs: SimpleNamespace(
        logits_output=None,
        routed_experts_output=None,
        next_token_ids=outputs["next_token_ids"],
    )
    scheduler._pp_process_batch_result = process
    scheduler.on_idle = Mock()
    return scheduler, wave


class TestTPRanksSplitOnSendCapacityDeferral(unittest.TestCase):
    """The two TP ranks of a stage may decide the send-capacity deferral
    differently; both must still retire the same micro-batches in the same order,
    and a deferred send must be bounded again before the next launch."""

    def _run(self, depth, schedule, gates):
        s = TPStage(depth, gates)
        padded = schedule + [None] * (2 * (2 + depth) + 2)
        ranks = [tp_rank(s, t, padded) for t in range(TP)]
        stage_parallel = threading.local()

        def run(scheduler):
            stage_parallel.value = scheduler.test_parallel
            try:
                scheduler.event_loop_pp()
            except Stopped:
                pass
            except BaseException as exc:  # noqa: BLE001
                s.errors.append(repr(exc)[:600])
                s.stop.set()

        with patched_mixin(stage_parallel, disaggregation_mode="prefill"):
            threads = [
                threading.Thread(
                    target=run, args=(r[0],), name="scheduler", daemon=True
                )
                for r in ranks
            ]
            for thread in threads:
                thread.start()
            expected = [i for i, item in enumerate(schedule) if item is not None]
            try:
                done = lambda: (
                    s.processed == [expected] * TP
                    and not any(wave._sends for _, wave in ranks)
                )
                s.wait(done, "the end of the schedule", timeout=16)
            except (Stopped, TimeoutError) as exc:
                s.errors.append(repr(exc))
            s.stop.set()
            for thread in threads:
                thread.join(timeout=5)
        for gate in gates:
            gate.sent.set()
        for _, wave in ranks:
            wave.close()
        self.assertEqual(s.errors, [])
        self.assertFalse(any(thread.is_alive() for thread in threads))
        for t, (_, wave) in enumerate(ranks):
            self.assertEqual(s.processed[t], expected, t)
            launches = [n for kind, n in s.events[t] if kind == "launch"]
            self.assertLessEqual(max(launches), depth, t)
            self.assertEqual(wave.sent, wave.forwards, t)
        return s

    @staticmethod
    def _after_arm(s, t):
        names = ("decide", "process", "capacity", "no-wait", "launch")
        window = s.events[t][s.events[t].index(("arm", None)) + 1 :]
        return [e for e in window if e[0] in names]

    @parameterized.expand([(1,), (2,)])
    def test_split_decision(self, depth):
        # At the retirement of send 2, tp0 has finished it and tp1 only send 1;
        # idle steps keep tp1's queue below the depth until that decision.
        forward = ForwardMode.EXTEND
        s = self._run(
            depth,
            [forward, None, forward, None] + [forward] * depth,
            [
                _gate(lambda sent: False, force=True, arm_from=2),
                _gate(lambda sent: sent == 1, force=False, arm_from=2),
            ],
        )
        self.assertEqual(self._after_arm(s, 0)[:2], [("decide", True), ("process", 2)])
        self.assertEqual(
            self._after_arm(s, 1)[:2], [("capacity", depth), ("decide", False)]
        )

    @parameterized.expand([(1,), (2,)])
    def test_deferred_send_waits_after_retirement(self, depth):
        # Both ranks finish the retiring send and hold the later ones, so the
        # deferred send overshoots the depth until the wait after retirement.
        gates = [_gate(lambda sent: sent >= 1, force=True) for _ in range(TP)]
        s = self._run(depth, [ForwardMode.EXTEND] * (depth + 3), gates)
        for t in range(TP):
            window = self._after_arm(s, t)
            self.assertEqual(
                window[:3], [("decide", True), ("process", 0), ("capacity", depth + 1)]
            )
            self.assertEqual(window[3][0], "launch")
            self.assertLessEqual(window[3][1], depth)


if __name__ == "__main__":
    unittest.main()
