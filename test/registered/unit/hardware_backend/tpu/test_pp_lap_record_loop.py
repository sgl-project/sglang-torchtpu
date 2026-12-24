"""The lap the TPU pipeline adder reads from the micro-batch slots equals a record of
the loop's last pp_loop_size - 1 launches, at every planning call of the real
`event_loop_pp`, on every stage, across async depths, idle passes, a pause that
retracts every micro-batch, and processed batches that are mutated or relaunched."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

from collections import deque
from types import SimpleNamespace as NS
from unittest import mock

import pytest

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import PauseGenerationReqInput
from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import published_topology
from sglang_tpu.pp_chunk_scheduler import (
    IDLE_STEP,
    lap_record,
    lap_totals,
    launch_shape,
)
from sglang_tpu.pp_chunks import StepCostModel
from sglang_tpu.scheduler_extension import TpuSchedulerExtension


class _Stop(Exception):
    pass


class _Slots(list):
    """The loop's micro-batch slots, recording every slot write as a launch: the
    record a per-launch hook right after `self.mbs[mb_id] = batch` would keep."""

    def __init__(self, size, stage):
        super().__init__([None] * size)
        self._stage = stage

    def __setitem__(self, index, batch):
        super().__setitem__(index, batch)
        self._stage.launches.append(launch_shape(batch))


def _prefill(tokens, prefix, mode=ForwardMode.EXTEND):
    return NS(
        forward_mode=mode,
        extend_lens=[tokens],
        prefix_lens=[prefix],
        extend_num_tokens=tokens,
        decoding_reqs=None,
    )


def _extension():
    buckets = list(range(1024, 8193, 1024))
    extension = TpuSchedulerExtension()
    extension.chunk_cost = StepCostModel(
        buckets, {b: b / 100.0 for b in buckets}, 8.755e-8, 100.0, 1024
    )
    extension.chunk_spread, extension.chunked_prefill_size = 2.0, 8192
    return extension


class _Stage:
    """One PP stage running the real `event_loop_pp` with stand-ins for the forward,
    the communication and request intake. `plan` gives each pass's action:
    a batch to launch, None (nothing to launch), "relaunch" (the slot's processed
    batch again, as a decode running batch) or "pause" (send a retract pause, which
    the real intake holds until no micro-batch is unprocessed; resume three passes
    after it applies)."""

    def __init__(self, plan, *, first_rank, last_rank):
        self._plan = iter(plan)
        self.launches = deque()
        self.laps = []  # (derived lap, recorded lap) at each planning call
        self.extension = _extension()
        self._send_pause = False
        self._paused_passes = 0
        self._passes = 0
        self._processed = 0

        s = Scheduler.__new__(Scheduler)
        s.spec_algorithm = SpeculativeAlgorithm.NONE
        s.pp_group = NS(is_first_rank=first_rank, is_last_rank=last_rank)
        s.pause_state = PauseState()
        s._sched_idled = False
        for name in (
            "increment_scheduler_iterations",
            "invariant_checker",
            "on_idle",
            "_pp_kv_fence_poll",
            "_pp_kv_fence_formed",
            "_pp_kv_fence_launched",
            "_pp_mark_capacity_digest",
            "_pp_check_capacity_digest",
            "_pp_send_capacity_digest",
            "_pp_commit_comm_work",
            "_pp_commit_proxy_send_work",
            "_pp_begin_iteration",
            "_pp_recv_proxy",
            "_pp_send_proxy",
            "_pp_send_deferred_output",
            "_pp_process_freeze_gc",
            "_pp_answer_release_requests",
            "_pp_apply_war_barrier",
            "_retract_batches",
            "_pp_init_stage_capacity",
            "_publish_paused_state",
        ):
            setattr(s, name, mock.Mock())
        s._pp_send_reqs_to_next_stage = mock.Mock(return_value=[])
        s._pp_hands_off_after_launch = mock.Mock(return_value=False)
        s._pp_init_wave = mock.Mock(return_value=None)
        s.ingest_requests = self._ingest
        s._pp_retract_microbatches = self._retract
        s.get_next_batch_to_run = self._schedule
        s._pp_launch_batch = lambda mb_id, batch, *args: (NS(), None)
        s._pp_commit_send_output_work_and_preprocess_output_tensors = self._output
        s._pp_process_batch_result = self._process
        s.init_pp_loop_state = self._init
        self.s = s

    def run(self, pp_size, depth):
        with (
            get_parallel().override(pp_size=pp_size, pp_async_batch_depth=depth),
            envs.SGLANG_PP_COMM_OVERLAP.override(False),
        ):
            with pytest.raises(_Stop):
                Scheduler.event_loop_pp(self.s)

    def _reset_record(self):
        size = self.s.pp_loop_size - 1
        self.launches = deque([IDLE_STEP] * size, maxlen=size)

    def _init(self):
        Scheduler.init_pp_loop_state(self.s)
        self.s.mbs = _Slots(self.s.pp_loop_size, self)
        self._reset_record()

    def _retract(self):
        Scheduler._pp_retract_microbatches(self.s)
        # The record a slot-reset hook here would clear.
        self._reset_record()

    def _ingest(self, *, stop_at_pause):
        s = self.s
        self._passes += 1
        assert self._passes < 1000, "the loop stopped planning"
        received = []
        if self._send_pause:
            received, self._send_pause = (
                [PauseGenerationReqInput(mode="retract")],
                False,
            )
        elif s.pause_state.paused:
            # Stay paused for a few passes, then continue_generation.
            self._paused_passes += 1
            if self._paused_passes == 3:
                s.pause_state.resume()
                self._paused_passes = 0
        for req in s.pause_state.take_inputs(received, stop_at_pause=stop_at_pause):
            Scheduler.pause_generation(s, req)
        return []

    def _schedule(self, running_batch, last_batch):
        # The slots admission hands the extension (Scheduler._get_new_batch_prefill_raw).
        slots = dict(mbs=self.s.mbs, last_mbs=self.s.last_mbs)
        _, options = self.extension.prefill_adder_options(
            PrefillAdder, waiting_queue=[], chunked_req=None, tree_cache=None, **slots
        )
        lap = sorted(x for x in lap_record(**slots) if x[0] > 0)
        recorded = sorted(x for x in self.launches if x[0] > 0)
        tokens, ms = lap_totals(recorded, self.extension.chunk_cost)
        assert (options["lap_tokens"], options["lap_ms"]) == (tokens, ms)
        self.laps.append((lap, recorded))
        action = next(self._plan, _Stop)
        if action == "pause":
            self._send_pause = True
            action = None
        if action is _Stop:
            raise _Stop
        if action == "relaunch":
            # The slot's processed batch, adopted as the running batch and turned
            # into a decode batch by prepare_for_decode; a prefill batch is always new.
            if last_batch is not None:
                last_batch.forward_mode = ForwardMode.DECODE
            action = last_batch
        batch = action
        return NS(running_batch=running_batch, batch_to_run=batch)

    def _output(self, next_first_rank_mb_id, next_mb_id, before_forward=False):
        if self.s.mbs[next_mb_id] is None:
            return None, None, None
        return None, NS(), NS(synchronize=lambda: None)

    def _process(self, batch, result):
        # A processed prefill batch stays in its slot, still in extend mode, until
        # the slot's next planning filters it; one adopted as the running batch
        # becomes a decode batch. Either way its shape is no longer the launch's.
        self._processed += 1
        batch.extend_lens = [max(n // 2, 1) for n in batch.extend_lens]
        if self._processed % 2:
            batch.forward_mode = ForwardMode.DECODE


def _plan():
    steps = [_prefill(1024 * (1 + i % 7), 4096 * i) for i in range(40)]
    plan = []
    for i, step in enumerate(steps):
        plan.append(step)
        if i % 5 == 2:
            plan.append(None)  # nothing to launch
        if i % 9 == 4:
            plan.append("relaunch")
        if i % 11 == 3:
            plan.append(_prefill(1, 90000, mode=ForwardMode.DECODE))
        if i == 20:
            plan.append("pause")
    return plan


@pytest.mark.parametrize("pp_size", [2, 4])
@pytest.mark.parametrize("depth", [0, 1, 2])
def test_the_slot_lap_equals_the_launch_record_at_every_planning_call(pp_size, depth):
    laps = {}
    with published_topology(role="scheduler", pp_size=pp_size):
        for first, last in ((True, False), (False, True)):
            stage = _Stage(_plan(), first_rank=first, last_rank=last)
            stage.run(pp_size, depth)
            assert len(stage.laps) > 40
            # The pause was held until the slots drained, then retracted once.
            assert stage.s._retract_batches.call_count == 1
            for i, (lap, recorded) in enumerate(stage.laps):
                assert lap == recorded, f"planning call {i}"
            # The record was non-trivial: laps of several launches.
            assert (
                max(len(recorded) for _, recorded in stage.laps) == pp_size + depth - 1
            )
            laps[first] = [lap for lap, _ in stage.laps]
    # Both stage roles read the same lap at the same planning call; real stages
    # agree because they launch the same batches into the same slots.
    assert laps[True] == laps[False]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
