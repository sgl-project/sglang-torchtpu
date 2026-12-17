# SPDX-License-Identifier: Apache-2.0
"""Send the last pipeline stage's older outputs before the launch at depth >= 2.

Why: Over the wave the last stage sends a forward's outputs after it has
     launched the next forward (Scheduler._pp_output_send_deferred). At
     ``--pp-async-batch-depth`` d >= 2 the outputs sent in an iteration come
     from the micro-batch launched d iterations ago. Their host copy starts at
     that forward's own launch (pp_output_copy), so it is usually done by this
     iteration's exchange. Sending after the launch then holds outputs that
     were ready a forward earlier, and the first stage waits on them once per
     lap of the ring.
How: AROUND Scheduler.event_loop_pp marks the schedulers running that loop.
     AROUND Scheduler._pp_commit_send_output_work_and_preprocess_output_tensors
     issues the deferred send right after the pre-forward exchange, before the
     launch, when an older forward than the newest launch produced the queued
     outputs. AROUND Scheduler._pp_send_deferred_output then skips the send
     after the launch. It applies wherever Scheduler.event_loop_pp runs,
     including a P/D prefill loop built on it. Depth 1, the disaggregated PP
     loops that do not run it, outputs of the newest forward, and outputs of a
     forward named by set_unwaited_forwards (one a launch throttle has not
     waited for) keep the send after the launch. pp_output_copy's launch-time
     host copies supply the send either way.
Upstream PR or issue: not filed; the wave and its deferred send are TPU only.
Remove when: the deferred send moves into sglang_tpu with the wave.
"""

from __future__ import annotations

import weakref
from collections.abc import Iterable

import torch

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.runtime_context import get_parallel

# Schedulers inside event_loop_pp.
_in_event_loop_pp: weakref.WeakSet[Scheduler] = weakref.WeakSet()
# Schedulers whose current iteration already sent its outputs before the launch.
_sent_before_launch: weakref.WeakSet[Scheduler] = weakref.WeakSet()
# Per scheduler, the forwards before its newest launch that its launch throttle
# has not waited for. Absent, every forward before the newest launch may send
# early: if it is still running, the send blocks the host until its copy lands.
_unwaited_forwards: weakref.WeakKeyDictionary[Scheduler, tuple[torch.Event, ...]] = (
    weakref.WeakKeyDictionary()
)


def set_unwaited_forwards(scheduler: Scheduler, forwards: Iterable[torch.Event]):
    """For a scheduler subclass whose launch throttle waits more than one
    forward back: the forwards launched before its newest launch that it has
    not waited for, set after each launch for the next iteration's exchange."""
    _unwaited_forwards[scheduler] = tuple(forwards)


def mark_event_loop_pp(original, scheduler: Scheduler, *args, **kwargs):
    _in_event_loop_pp.add(scheduler)
    try:
        return original(scheduler, *args, **kwargs)
    finally:
        _in_event_loop_pp.discard(scheduler)
        _sent_before_launch.discard(scheduler)


def _sends_before_launch(scheduler: Scheduler, next_first_rank_mb_id: int) -> bool:
    """Whether the outputs this iteration sends came from an older forward than
    the newest launch, one not named by set_unwaited_forwards. The send waits
    for their host copy, started at that forward's launch; a copy still running
    delays this launch, while the device can still run the most recently
    launched forward."""
    if (
        scheduler not in _in_event_loop_pp
        or get_parallel().pp_async_batch_depth < 2
        or not scheduler._pp_output_send_deferred()
        or scheduler.mbs[next_first_rank_mb_id] is None
    ):
        return False
    ready_event = scheduler.last_rank_comm_queue[0][0]
    if ready_event is not scheduler.mb_metadata[next_first_rank_mb_id].forward_done:
        raise RuntimeError(
            "PP last stage: the queued outputs belong to another micro-batch"
        )
    # When the micro-batches launched since were all empty, these outputs come
    # from the newest forward: send after the launch. So do outputs of a forward
    # named by set_unwaited_forwards, whose send could block before the launch.
    # Identity, unlike polling the event, decides alike on every rank.
    return ready_event is not scheduler.launch_event and not any(
        ready_event is forward for forward in _unwaited_forwards.get(scheduler, ())
    )


def send_older_outputs_before_launch(
    original,
    scheduler: Scheduler,
    next_first_rank_mb_id: int,
    next_mb_id: int,
    *,
    before_forward: bool = False,
):
    # An exchange after the forward runs after the launch: nothing moves ahead.
    early = before_forward and _sends_before_launch(scheduler, next_first_rank_mb_id)
    received = original(
        scheduler, next_first_rank_mb_id, next_mb_id, before_forward=before_forward
    )
    if early:
        scheduler._pp_send_deferred_output(next_first_rank_mb_id)
        _sent_before_launch.add(scheduler)
    return received


def skip_send_sent_before_launch(
    original, scheduler: Scheduler, next_first_rank_mb_id: int
):
    if scheduler in _sent_before_launch:
        _sent_before_launch.discard(scheduler)
        return None
    return original(scheduler, next_first_rank_mb_id)
