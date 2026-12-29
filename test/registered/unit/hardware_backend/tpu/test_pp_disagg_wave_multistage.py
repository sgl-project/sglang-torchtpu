"""PP8 PD loops with blocking host messages and asynchronously queued ICI work,
and two TP ranks per stage over the buffered hand-off."""

import collections
import queue
import threading
import time
import unittest
from contextlib import nullcontext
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


def stage(fabric, rank, mode, schedule, depth):
    scheduler = SchedulerPPMixin()
    # Every stage shares this process, so each thread reads its own topology.
    scheduler.test_parallel = SimpleNamespace(
        pp_size=fabric.size,
        pp_rank=rank,
        pp_async_batch_depth=depth,
        enable_dsa_prefill_context_parallel=False,
    )
    scheduler.pp_group = SimpleNamespace(
        rank_in_group=rank,
        world_size=fabric.size,
        is_first_rank=rank == 0,
        is_last_rank=rank == fabric.size - 1,
    )
    step = [-1]
    processed = []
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
    scheduler._process_hicache_events = Mock()

    def votes(kind):
        def get(*args):
            data = [kind, step[0]] if rank == 0 else fabric.receive(rank, "raw")
            assert data == [kind, step[0]], (rank, step[0], kind, data)
            return data

        return get

    scheduler._pp_pd_stage_ready = Mock()
    scheduler._pp_pd_get_prefill_transferred_ids = votes("transfer")
    scheduler._pp_pd_get_retract_ids = votes("retract")
    scheduler._pp_pd_get_prealloc_ids = votes("prealloc")
    scheduler._pp_pd_get_decode_transferred_ids = votes("transfer")

    def released(kind):
        def process(data):
            assert data[0] == kind, (rank, kind, data)
            return data

        return process

    # Bootstrap admission takes no cross-stage vote.
    scheduler.process_bootstrapped_queue = Mock()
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
                            disaggregation_decode_enable_offload_kvcache=False
                        ),
                    ),
                    patch.object(
                        scheduler_pp_mixin,
                        "ScheduleBatch",
                        side_effect=lambda **kw: SimpleNamespace(**kw),
                    ),
                ):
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


# ===== Two TP ranks per stage over the buffered hand-off =====

TP = 2
# A rank that waits this long for any one event is reported as stalled.
TP_STALL_S = 8.0


class _Done:
    def wait(self):
        return True


class TPGate:
    """Holds the sends of one stage-0 rank that `held(sent)` selects until the
    first decision that can defer, then releases them."""

    def __init__(self, held, force, arm_from=1):
        self.held = held
        # The send ordinal of the earliest retirement the gate arms at.
        self.arm_from = arm_from
        # Make the retiring forward's send complete before that decision.
        self.force = force
        self.armed = False
        self.release = threading.Event()


class TPWorld:
    """Device model for two TP ranks per stage: forward k of stage p completes
    once both of its ranks launched it and, past stage 0, its activation landed
    on both. Host TP collectives are two-rank rendezvous."""

    def __init__(self, pp, depth, gates):
        self.pp, self.depth, self.gates = pp, depth, gates
        self.cv = threading.Condition()
        self.stop = threading.Event()
        self.errors = []
        self.launched = collections.Counter()
        self.landed = collections.defaultdict(set)
        self.stage_done = collections.Counter()
        self.posted = {}
        self.channels = {}
        self.exchanges = {}
        self.exchange_seq = collections.Counter()
        self.ord2k = collections.defaultdict(dict)
        self.processed = collections.defaultdict(list)
        self.queue_at_launch = collections.defaultdict(int)
        self.events = collections.defaultdict(list)
        self.done = set()
        self.waiting = {}

    def describe(self):
        return {
            "launched": dict(self.launched),
            "stage_done": dict(self.stage_done),
            "waiting": dict(self.waiting),
            "events": dict(self.events),
        }

    def _advance(self, p):
        while True:
            k = self.stage_done[p] + 1
            ranks = [(p, t) for t in range(TP)]
            if not all(self.launched[r] >= k for r in ranks):
                return
            if p > 0 and not all(k in self.landed[r] for r in ranks):
                return
            self.stage_done[p] = k

    def forward_done(self, p, k):
        with self.cv:
            self._advance(p)
            return self.stage_done[p] >= k

    def wait_until(self, predicate, who, why):
        """predicate runs with self.cv held."""
        deadline = time.monotonic() + TP_STALL_S
        with self.cv:
            self.waiting[who] = why
            try:
                while not predicate():
                    if self.stop.is_set():
                        raise Stopped
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"stalled at {who} {why}: {self.describe()}")
                    self.cv.wait(0.005)
            finally:
                self.waiting.pop(who, None)

    def wait_forward(self, p, k, who, why):
        def ready():
            self._advance(p)
            return self.stage_done[p] >= k

        self.wait_until(ready, who, why)

    def release(self, gate):
        gate.release.set()
        with self.cv:
            self.cv.notify_all()

    def put(self, key, value):
        received = threading.Event()
        with self.cv:
            self.channels.setdefault(key, queue.Queue()).put((value, received))
        return received

    def get(self, key, who):
        with self.cv:
            messages = self.channels.setdefault(key, queue.Queue())
            self.waiting[who] = f"receive {key}"
        try:
            deadline = time.monotonic() + TP_STALL_S
            while not self.stop.is_set():
                try:
                    value, received = messages.get(timeout=0.01)
                except queue.Empty:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"stalled at {who} receive {key}")
                    continue
                received.set()
                return value
            raise Stopped
        finally:
            with self.cv:
                self.waiting.pop(who, None)

    def tp_exchange(self, p, t, kind, value, who):
        """A TP collective of stage p: returns tp0's value and fails when the
        ranks' values differ."""
        with self.cv:
            seq = self.exchange_seq[(p, kind, t)]
            self.exchange_seq[(p, kind, t)] += 1
            slot = self.exchanges.setdefault((p, kind, seq), {})
            slot[t] = value
            self.cv.notify_all()
        self.wait_until(lambda: len(slot) == TP, who, f"TP {kind} #{seq}")
        values = [slot[r] for r in range(TP) if slot[r] is not None]
        if any(v != values[0] for v in values):
            raise AssertionError(f"stage {p} TP {kind} #{seq} disagrees: {slot}")
        return slot[0]


class TPDeviceTransport(Transport):
    """The buffered hand-off's device primitives for rank (p, t). Transfers go
    only between the same TP index of adjacent stages."""

    def __init__(self, world, p, t):
        super().__init__()
        self.w, self.p, self.t = world, p, t
        self.gate = world.gates.get((p, t))
        self.wave = None
        self.who = f"send{p}.{t}"

    def recv_list(self, tensors, src, tag):
        with self.w.cv:
            key = (self.t, src, self.p, tag)
            assert key not in self.w.posted, key
            self.w.posted[key] = list(tensors)
            self.w.cv.notify_all()
        return _Done()

    def send_list(self, tensors, dst, tag):
        w = self.w
        w.wait_forward(self.p, tag, self.who, f"forward {tag} for send")
        if self.gate is not None and self.gate.held(self.wave.sent):
            w.wait_until(self.gate.release.is_set, self.who, f"held send {tag}")
        key = (self.t, self.p, dst, tag)
        w.wait_until(lambda: key in w.posted, self.who, f"receiver post {key}")
        with w.cv:
            for target, tensor in zip(w.posted.pop(key), tensors):
                target.copy_(tensor)
            w.landed[(dst, self.t)].add(tag)
            w.cv.notify_all()
        return _Done()

    def landing_buffer(self, shape, dtype, device):
        return torch.zeros(shape, dtype=dtype, device=device)

    def wait_landed(self, tensor):
        pass

    def flush(self, tensors):
        list(tensors)

    def materialize(self, tensors):
        list(tensors)

    def flush_all(self):
        pass

    def fence(self):
        w, p = self.w, self.p
        k = w.launched[(p, self.t)]
        who = f"fence{p}.{self.t}"
        return SimpleNamespace(
            synchronize=lambda: w.wait_forward(p, k, who, f"fence {k}"),
            query=lambda: w.forward_done(p, k),
        )

    def check_free(self, nbytes, device):
        pass


def _tp_scheduler(world, p, t):
    pp, depth = world.pp, world.depth
    scheduler = SchedulerPPMixin()
    scheduler.test_parallel = SimpleNamespace(
        pp_size=pp,
        pp_rank=p,
        pp_async_batch_depth=depth,
        enable_dsa_prefill_context_parallel=False,
        attn_tp_rank=t,
        attn_cp_rank=0,
        tp_size=TP,
    )
    scheduler.pp_group = SimpleNamespace(
        rank_in_group=p,
        world_size=pp,
        is_first_rank=p == 0,
        is_last_rank=p == pp - 1,
    )
    scheduler.disaggregation_mode = DisaggregationMode.PREFILL
    scheduler.waiting_queue = []
    scheduler.disagg_prefill_transfer_queue = []
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(kv_manager=Mock())
    scheduler.device_module = Mock()
    scheduler.token_to_kv_pool_allocator = Mock()
    scheduler.forward_stream_ctx = nullcontext()
    scheduler.copy_stream_ctx = nullcontext()
    scheduler.use_overlap_streams = False
    scheduler.enable_staging = False
    scheduler.process_pending_chunked_abort = Mock()
    scheduler.process_prefill_chunk = Mock()
    scheduler.maybe_prefetch_staging_for_batch = Mock()
    scheduler.increment_scheduler_iterations = Mock()
    scheduler.pause_state = SimpleNamespace(may_launch=lambda: True)
    scheduler.invariant_checker = Mock()
    scheduler._apply_war_barrier = Mock()
    scheduler._flush_staging_scatters = Mock()
    scheduler._on_step_processed = Mock()
    scheduler._process_hicache_events = Mock()
    scheduler._pp_pd_stage_ready = Mock()
    scheduler._pp_pd_get_bootstrapped_ids = Mock(return_value=[])
    scheduler.process_bootstrapped_queue = Mock()
    scheduler.process_disagg_prefill_transfer_queue = lambda data: data
    scheduler.dp_attn_adapter = SimpleNamespace(
        maybe_prepare_mlp_sync_batch=lambda x: x
    )
    return scheduler


def _tp_host_messages(world, scheduler, p, t, step, who):
    """The request relay (tp0 passes it on, the stage broadcasts it), the
    per-step votes and the last stage's output dicts."""
    w, pp = world, world.pp

    def send_pyobj(data, async_send=False, tag=0):
        if t != 0:
            return []
        received = w.put(("raw", (p + 1) % pp), data)
        wait = lambda: w.wait_until(received.is_set, who, f"raw send {data}")
        return [SimpleNamespace(work=SimpleNamespace(wait=wait))]

    def recv_pyobj(tag=0):
        data = w.get(("raw", p), who) if t == 0 else None
        return w.tp_exchange(p, t, "bcast", data, who)

    def ingest(**kwargs):
        if w.stop.is_set():
            raise Stopped
        step[0] += 1
        data = ["requests", step[0]] if p == 0 else recv_pyobj()
        assert data == ["requests", step[0]], (p, t, step[0], data)
        return data

    def transferred(*args):
        data = ["transfer", step[0]] if p == 0 else recv_pyobj()
        assert data == ["transfer", step[0]], (p, t, step[0], data)
        return data

    def send_dict(data, **kwargs):
        received = w.put(("output", (p + 1) % pp, t), dict(data))
        wait = lambda: w.wait_until(received.is_set, who, "output send")
        return [SimpleNamespace(work=SimpleNamespace(wait=wait))]

    def recv_dict():
        data = w.get(("output", p, t), who)
        ordinal = int(data["next_token_ids"][0])
        if p == 0:
            # The last stage's outputs exist once its forward is done.
            k = w.ord2k[(pp - 1, t)][ordinal]
            w.wait_forward(pp - 1, k, who, f"outputs of forward {k}")
        return data, None

    scheduler._pp_send_pyobj_to_next_stage = send_pyobj
    scheduler._pp_recv_pyobj_from_prev_stage = recv_pyobj
    scheduler.ingest_requests = ingest
    scheduler._pp_pd_get_prefill_transferred_ids = transferred
    scheduler._pp_send_dict_to_next_stage = send_dict
    scheduler._pp_recv_dict_from_prev_stage = recv_dict
    scheduler._pp_prep_batch_result = lambda target, metadata, outputs: SimpleNamespace(
        logits_output=None,
        routed_experts_output=None,
        next_token_ids=outputs["next_token_ids"],
    )


def _tp_gate_hooks(w, scheduler, wave, gate, events, who):
    """Arms the gate at the first decision that can defer and records the
    decision and any capacity wait after it. Returns the release callback and
    the list that receives the scheduler thread."""

    def release():
        if gate is not None and gate.armed and not gate.release.is_set():
            w.release(gate)

    original_handoff = scheduler._pp_handoff_after_launch

    def handoff(mb_id, next_mb_id, result):
        first = (
            gate is not None
            and not gate.armed
            and result is not None
            and scheduler.mbs[next_mb_id] is not None
            and scheduler._pp_send_ordinals[next_mb_id] >= gate.arm_from
        )
        if first:
            if gate.force:
                ordinal = scheduler._pp_send_ordinals[next_mb_id]
                w.wait_until(lambda: wave.sent >= ordinal, who, f"send {ordinal}")
            gate.armed = True
            events.append(("arm", None))
        defer = original_handoff(mb_id, next_mb_id, result)
        if first:
            events.append(("decide", defer))
            if not gate.force:
                release()
        return defer

    scheduler._pp_handoff_after_launch = handoff

    # A capacity wait on the scheduler thread after the decision releases the
    # held sends, so a wait in the wrong place shows up instead of hanging.
    scheduler_thread = []
    wait_for = wave._cv.wait_for

    def capacity_wait(predicate):
        if threading.current_thread() in scheduler_thread and gate is not None:
            if gate.armed and not gate.release.is_set():
                # Only a wait that would block counts as a capacity wait.
                kind = "no-wait" if predicate() else "capacity"
                events.append((kind, len(wave._sends)))
                release()
        return wait_for(predicate)

    wave._cv.wait_for = capacity_wait

    return release, scheduler_thread


def _tp_wave(world, p, t):
    transport = TPDeviceTransport(world, p, t)
    wave = PPBufferedHandoff(
        rank=p,
        size=world.pp,
        pp_ranks=tuple(range(world.pp)),
        hidden=4,
        num_aux=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
        max_rows=8,
        depth=world.depth,
        rows_of=lambda batch: 8,
        transport=transport,
    )
    transport.wave = wave
    return wave


def tp_rank(world, p, t, schedule):
    w, pp, depth = world, world.pp, world.depth
    who = f"sched{p}.{t}"
    gate = world.gates.get((p, t))
    events = w.events[(p, t)]
    step = [-1]
    scheduler = _tp_scheduler(world, p, t)
    wave = _tp_wave(world, p, t)
    scheduler._pp_init_wave = lambda: TpuPipelineTransport(wave, pp + depth)
    _tp_host_messages(world, scheduler, p, t, step, who)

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

    scheduler.get_new_batch_prefill = plan
    scheduler.get_next_batch_to_run = plan

    release, scheduler_thread = _tp_gate_hooks(w, scheduler, wave, gate, events, who)

    def run_batch(current, proxy):
        with wave._cv:
            queued = len(wave._sends)
        events.append(("launch", queued))
        release()
        with w.cv:
            w.queue_at_launch[(p, t)] = max(w.queue_at_launch[(p, t)], queued)
            w.launched[(p, t)] += 1
            w.ord2k[(p, t)][current.ordinal] = w.launched[(p, t)]
            w.cv.notify_all()
        hidden = torch.full((8, 4), 100.0 * (p + 1) + current.ordinal)
        return GenerationBatchResult(
            can_run_cuda_graph=False,
            next_token_ids=torch.tensor([current.ordinal]),
            pp_hidden_states_proxy_tensors=PPProxyTensors(
                {"hidden_states": hidden, "residual": torch.zeros_like(hidden)}
            ),
        )

    scheduler.run_batch = run_batch

    # Retirement waits for the micro-batch's own forward on this stage.
    original_commit = (
        scheduler._pp_commit_send_output_work_and_preprocess_output_tensors
    )

    def commit(next_first_rank_mb_id, next_mb_id, **kwargs):
        outputs, result, event = original_commit(
            next_first_rank_mb_id, next_mb_id, **kwargs
        )
        target = scheduler.mbs[next_mb_id]
        if target is not None:
            k = w.ord2k[(p, t)][target.ordinal]
            event = SimpleNamespace(
                synchronize=lambda: w.wait_forward(p, k, who, f"retire forward {k}")
            )
        return outputs, result, event

    scheduler._pp_commit_send_output_work_and_preprocess_output_tensors = commit

    def process(target, result):
        assert int(result.next_token_ids[0]) == target.ordinal, (p, t, target.ordinal)
        w.tp_exchange(p, t, "retire", target.ordinal, who)
        events.append(("process", target.ordinal))
        w.processed[(p, t)].append(target.ordinal)

    scheduler._pp_process_batch_result = process
    expected = [i for i, item in enumerate(schedule) if item is not None]

    def idle():
        with wave._cv:
            drained = not wave._sends
        if w.processed[(p, t)] == expected and drained:
            with w.cv:
                w.done.add((p, t))
                if len(w.done) == pp * TP:
                    w.stop.set()

    scheduler.on_idle = idle

    def loop():
        scheduler_thread.append(threading.current_thread())
        scheduler.event_loop_pp()

    return scheduler, wave, loop, expected


def _tp_scenario(depth, scenario):
    """PP2 with two TP ranks per stage. `split`: at the retirement of send 2,
    stage 0's tp0 has finished it while tp1 has finished only send 1, so tp0
    defers its capacity wait and tp1 does not. `full`: both
    ranks finish the retiring send and hold the later ones, so the deferred
    send overshoots the depth until the wait after retirement."""
    forward = ForwardMode.EXTEND
    if scenario == "split":
        # Idle steps keep tp1's queue below the depth until the decision.
        schedule = [forward, None, forward, None] + [forward] * depth
        gates = {
            (0, 0): TPGate(held=lambda sent: False, force=True, arm_from=2),
            (0, 1): TPGate(held=lambda sent: sent == 1, force=False, arm_from=2),
        }
    elif scenario == "full":
        # The decision launches forward depth + 2; one more launch follows it.
        schedule = [forward] * (depth + 3)
        gates = {
            (0, t): TPGate(held=lambda sent: sent >= 1, force=True) for t in range(TP)
        }
    else:
        raise ValueError(f"unknown scenario {scenario!r}")
    return schedule, gates


def run_tp_world(depth, scenario):
    schedule, gates = _tp_scenario(depth, scenario)
    return _run_tp(depth, schedule, gates)


def _run_tp(depth, schedule, gates):
    pp = 2
    schedule = schedule + [None] * (2 * (pp + depth) + 2)
    world = TPWorld(pp, depth, gates)
    ranks = {
        (p, t): tp_rank(world, p, t, schedule) for p in range(pp) for t in range(TP)
    }
    local = threading.local()

    def run(key):
        scheduler, _, loop, _ = ranks[key]
        local.value = scheduler.test_parallel
        try:
            loop()
        except Stopped:
            pass
        except BaseException as exc:  # noqa: BLE001
            with world.cv:
                world.errors.append((key, repr(exc)[:600]))
            world.stop.set()

    with (
        patch.object(torch.accelerator, "current_stream"),
        patch.object(
            scheduler_pp_mixin, "get_parallel", side_effect=lambda: local.value
        ),
        patch.object(
            scheduler_pp_mixin,
            "get_disagg",
            return_value=SimpleNamespace(
                disaggregation_decode_enable_offload_kvcache=False,
                disaggregation_mode="prefill",
            ),
        ),
        patch.object(
            scheduler_pp_mixin,
            "ScheduleBatch",
            side_effect=lambda **kw: SimpleNamespace(**kw),
        ),
    ):
        threads = [
            threading.Thread(target=run, args=(key,), daemon=True) for key in ranks
        ]
        for thread in threads:
            thread.start()
        if not world.stop.wait(TP_STALL_S * 2):
            world.errors.append(("world", f"no finish: {world.describe()}"))
        world.stop.set()
        for thread in threads:
            thread.join(timeout=5)
    alive = [key for key, thread in zip(ranks, threads) if thread.is_alive()]
    for gate in gates.values():
        world.release(gate)
    for key, (_, wave, _, _) in ranks.items():
        try:
            wave.close()
        except BaseException as exc:  # noqa: BLE001
            world.errors.append((key, f"close: {exc!r}"[:300]))
    return world, ranks, alive


class TestTPRanksSplitOnSendCapacityDeferral(unittest.TestCase):
    """The two TP ranks of a stage may decide the send-capacity deferral
    differently; the stage must still retire every micro-batch in the same order
    on both ranks, and a deferred send must be bounded again before the next
    launch."""

    def _run(self, depth, scenario):
        world, ranks, alive = run_tp_world(depth, scenario)
        self.assertEqual(world.errors, [])
        self.assertEqual(alive, [])
        expected = ranks[(0, 0)][3]
        for key, (_, wave, _, _) in ranks.items():
            self.assertEqual(world.processed[key], expected, key)
            self.assertLessEqual(world.queue_at_launch[key], depth, key)
            if key[0] == 0:
                self.assertEqual(wave.sent, wave.forwards, key)
        return world

    @staticmethod
    def _after_arm(world, key):
        names = ("decide", "process", "capacity", "no-wait", "launch")
        events = world.events[key]
        start = events.index(("arm", None))
        window = [e for e in events[start + 1 :] if e[0] in names]
        end = next(
            (i for i, e in enumerate(window) if e[0] == "launch"), len(window) - 1
        )
        return window[: end + 1]

    @parameterized.expand([(1,), (2,)])
    def test_split_decision(self, depth):
        world = self._run(depth, "split")
        # tp0's retiring send is done, so it defers its capacity wait;
        # tp1 has sent an earlier one only, so it waits for room before deciding.
        self.assertEqual(
            self._after_arm(world, (0, 0))[:2], [("decide", True), ("process", 2)]
        )
        self.assertEqual(
            self._after_arm(world, (0, 1))[:2], [("capacity", depth), ("decide", False)]
        )

    @parameterized.expand([(1,), (2,)])
    def test_deferred_send_waits_after_retirement(self, depth):
        world = self._run(depth, "full")
        for t in range(TP):
            window = self._after_arm(world, (0, t))
            self.assertEqual(
                window[:3], [("decide", True), ("process", 0), ("capacity", depth + 1)]
            )
            self.assertEqual(window[3][0], "launch")
            self.assertLessEqual(window[3][1], depth)


if __name__ == "__main__":
    unittest.main()
