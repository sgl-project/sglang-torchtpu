# SPDX-License-Identifier: Apache-2.0
"""Avoid pipeline re-serialization and PP0 empty-slot barrier convoys on TPU PP.

Why: (1) On TPU, ``TpuEvent.wait()`` is a no-op and ``TpuEvent.record()``
     snapshots every pending async op on the single implicit device stream.
     ``Scheduler._pp_result_done_event`` records a fresh event at result time
     (one full pipeline lap later), which places ``d2h_event`` behind newly
     launched micro-batches instead of the completed micro-batch's own
     ``forward_done``, re-serializing every stage on ``d2h_event.synchronize()``.
     (2) Under ``PPBufferedHandoff`` on disaggregated PP prefill, empty
     iterations on PP0 return in microseconds; when ``waiting_queue`` drains
     while an earlier batch is in flight, PP0 races through the remaining empty
     slots and blocks on ``_pp_recv_dict_from_prev_stage`` waiting for the last
     stage, leaving new arrivals unread in ZMQ and delaying transfer releases.
How: (1) AROUND ``Scheduler._pp_result_done_event`` returns a lightweight proxy
     around ``mb_metadata.forward_done`` when ``_pp_wave`` is active (where
     relayed outputs stay on host via ``keep_on_host``), so ``synchronize()``
     waits only on that micro-batch's forward while any later ``record()``
     (e.g. sampling-mask D2H copy) allocates a fresh event without mutating
     ``forward_done``.
     (2) AFTER ``Scheduler._pp_process_batch_result`` counts collected batches
     on PP0. AROUND ``Scheduler._pp_ingest_requests`` paces empty slots on PP0
     (only when ``attn_tp_size * attn_cp_size == 1``, after at least
     ``pp_async_batch_depth`` empty slots have been relayed so the last stage
     can send deferred outputs, and while an earlier batch is still in flight),
     polling every 2 ms and waking immediately on new arrivals, bootstrap
     readiness, last-stage output completion (``__pp_buffered_outputs_sent__``),
     or transfer-release consensus.
Upstream PR or issue: not filed; single-stream ``TpuEvent`` snapshot semantics
     and ``PPBufferedHandoff`` are TPU-specific.
Remove when: ``Scheduler._pp_result_done_event`` supports single-queue platforms
     directly and ``PPBufferedHandoff`` pacing moves into an upstream PP
     transport seam.
"""

from __future__ import annotations

import time
from typing import Any

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.runtime_context import get_parallel
from sglang_tpu.envs import envs
from sglang_tpu.hooks.pp_output_copy import PP_BUFFERED_OUTPUTS_SENT_KEY

# Polling cadence (seconds) while PP0 paces an empty micro-batch slot.
_PACE_POLL_INTERVAL_S = 0.002

# Shorter empty-slot pace cap (milliseconds) while requests sit in the prefill
# transfer queue so PP1..PP_{N-1} keep re-polling Raiden sender completion.
_TRANSFER_PENDING_PACE_MS = 25


class _ForwardDoneEventProxy:
    """Event view over ``mb_metadata.forward_done`` that does not mutate it.

    ``synchronize()`` and ``query()`` delegate to ``forward_done`` directly so
    TPU does not snapshot newer queued forwards behind ``next_mb_id``. If a
    caller later calls ``record(stream)`` (such as ``copy_to_cpu`` for
    ``sampling_mask_output``), a fresh device event is recorded instead so
    shared holders of ``forward_done`` (``KVFreeFence``, ``last_rank_comm_queue``)
    remain untouched.
    """

    def __init__(self, forward_done: Any, device_module: Any) -> None:
        self._event = forward_done
        self._device_module = device_module

    def synchronize(self) -> None:
        self._event.synchronize()

    def query(self) -> bool:
        return bool(self._event.query())

    def record(self, stream: Any = None) -> None:
        fresh = self._device_module.Event()
        if stream is None:
            fresh.record()
        else:
            fresh.record(stream)
        self._event = fresh

    def __getattr__(self, name: str) -> Any:
        return getattr(self._event, name)


def reuse_forward_done_event(
    original,
    scheduler,
    mb_metadata,
    *,
    side_stream: bool = False,
):
    """Return a non-mutating view of ``mb_metadata.forward_done`` on TPU PP.

    On TPU, ``_pp_wave`` keeps relayed outputs on the host (``keep_on_host``),
    so retiring ``next_mb_id`` only requires that rank's own forward of
    ``next_mb_id`` to have completed, not any newer forwards queued since.
    """
    if (
        getattr(scheduler, "_pp_wave", None) is not None
        and mb_metadata is not None
        and getattr(mb_metadata, "forward_done", None) is not None
    ):
        return _ForwardDoneEventProxy(mb_metadata.forward_done, scheduler.device_module)
    return original(scheduler, mb_metadata, side_stream=side_stream)


def note_pp_prefill_batch_collected(result, scheduler, batch, output_result):
    """Track completed micro-batches collected on PP0 in disaggregated prefill."""
    if (
        scheduler.pp_group.is_first_rank
        and getattr(scheduler, "disaggregation_mode", None)
        == DisaggregationMode.PREFILL
    ):
        wave = getattr(scheduler, "_pp_wave", None)
        if wave is not None:
            wave.batches_collected = getattr(wave, "batches_collected", 0) + 1
    return result


def _has_unassigned_transfer_vote(scheduler) -> bool:
    """True if any transfer or held abort still needs one control step to get a
    ``pp_transfer_vote_id`` / ``pp_drain_vote_id`` assigned across stages."""
    for req in getattr(scheduler, "disagg_prefill_transfer_queue", ()):
        if getattr(req, "pp_transfer_vote_id", None) is None:
            return True
    for req in getattr(scheduler, "_deferred_chunked_sender_aborts", ()):
        if getattr(req, "pp_drain_vote_id", None) is None:
            return True
    return False


def _bootstrap_queue_has_ready_req(scheduler) -> bool:
    """Read-only peek for any request ready to leave the bootstrap queue."""
    bootstrap_queue = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
    if bootstrap_queue is None or not bootstrap_queue.queue:
        return False
    kv_mgr = getattr(bootstrap_queue, "kv_manager", None)
    request_status = getattr(kv_mgr, "request_status", None)
    check_pp = getattr(kv_mgr, "check_status_pp_consensus", None)
    can_optimistic = getattr(bootstrap_queue, "can_prefill_before_bootstrap", None)
    for req in bootstrap_queue.queue:
        if (
            not getattr(req, "is_retracted", False)
            and callable(can_optimistic)
            and can_optimistic(req)
        ):
            return True
        if request_status is None or check_pp is None:
            return True
        room = req.bootstrap_room
        if room not in request_status:
            return True
        if check_pp(room) != KVPoll.Bootstrapping:
            return True
    return False


def _transfer_consensus_ready(scheduler) -> bool:
    """True if any pending transfer or held abort already has all stages' votes
    (or all peer stages' votes plus a concluded local sender on PP0)."""
    votes = getattr(scheduler, "_pp_transfer_votes", None)
    if votes is None:
        return False
    entries = [
        (req, getattr(req, "pp_transfer_vote_id", None))
        for req in getattr(scheduler, "disagg_prefill_transfer_queue", ())
    ] + [
        (req, getattr(req, "pp_drain_vote_id", None))
        for req in getattr(scheduler, "_deferred_chunked_sender_aborts", ())
    ]
    for req, key in entries:
        if key is None:
            return True
        stage_votes = votes.collect(key)
        if None not in stage_votes:
            return True
        if None not in stage_votes[1:]:
            sender = getattr(req, "disagg_kv_sender", None)
            if sender is not None and sender.poll() in (
                KVPoll.Success,
                KVPoll.Failed,
            ):
                return True
    return False


def _last_stage_output_ready(scheduler, wave) -> bool:
    """True once the last PP stage has published an output beyond what PP0 has
    already collected."""
    votes = getattr(scheduler, "_pp_transfer_votes", None)
    if votes is None:
        return False
    stage_counts = votes.collect(PP_BUFFERED_OUTPUTS_SENT_KEY)
    last_sent = stage_counts[-1] if stage_counts else None
    collected = getattr(wave, "batches_collected", 0)
    return last_sent is not None and last_sent > collected


def _should_wake_for_pipeline_progress(scheduler, wave) -> bool:
    return (
        bool(getattr(scheduler, "waiting_queue", None))
        or getattr(scheduler, "chunked_req", None) is not None
        or _last_stage_output_ready(scheduler, wave)
        or _bootstrap_queue_has_ready_req(scheduler)
        or _transfer_consensus_ready(scheduler)
    )


def pace_pp_buffered_empty_slots(original, scheduler):
    """Pace empty PP0 slots under ``PPBufferedHandoff`` while a batch runs.

    Keeps PP0 polling ZMQ and consensus stores instead of spinning straight
    into ``_pp_recv_dict_from_prev_stage`` while an earlier forward is still
    traversing ``PP0..PP_{N-1}``.
    """
    recv_reqs = original(scheduler)
    if recv_reqs:
        return recv_reqs

    pace_ms = envs.SGLANG_TPU_PP_BUFFERED_EMPTY_SLOT_PACE_MS.get()
    if pace_ms <= 0:
        return recv_reqs

    if (
        not scheduler.pp_group.is_first_rank
        or getattr(scheduler, "disaggregation_mode", None) != DisaggregationMode.PREFILL
    ):
        return recv_reqs

    wave = getattr(scheduler, "_pp_wave", None)
    if wave is None or not getattr(wave, "hands_off_after_launch", False):
        return recv_reqs

    parallel = get_parallel()
    # ingest_requests broadcasts across attn_tp/attn_cp ranks; only loop when
    # PP0 has a single rank so repeated polls cannot desynchronize collectives.
    if parallel.attn_tp_size * parallel.attn_cp_size != 1:
        return recv_reqs

    if getattr(wave, "batches_launched", 0) <= getattr(wave, "batches_collected", 0):
        return recv_reqs

    # Let at least pp_async_batch_depth empty control steps flow down the ring
    # after the last launched batch so the last stage runs
    # _pp_pd_send_deferred_output for every launched batch.
    if getattr(wave, "empty_streak", 0) < parallel.pp_async_batch_depth:
        return recv_reqs

    # Do not delay when the current iteration itself collects a batch.
    next_mb_id = (wave.control_slot + 1) % scheduler.pp_loop_size
    if scheduler.mbs[next_mb_id] is not None:
        return recv_reqs

    if _has_unassigned_transfer_vote(scheduler) or _should_wake_for_pipeline_progress(
        scheduler, wave
    ):
        return recv_reqs

    has_pending_transfers = bool(
        getattr(scheduler, "disagg_prefill_transfer_queue", None)
    ) or bool(getattr(scheduler, "_deferred_chunked_sender_aborts", None))
    effective_pace_ms = (
        min(pace_ms, _TRANSFER_PENDING_PACE_MS) if has_pending_transfers else pace_ms
    )
    deadline = time.monotonic() + effective_pace_ms / 1000.0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        time.sleep(min(_PACE_POLL_INTERVAL_S, remaining))
        recv_reqs = original(scheduler)
        if recv_reqs or _should_wake_for_pipeline_progress(scheduler, wave):
            break
    return recv_reqs


def cpu_placeholder_skip_output_result(original, scheduler, batch, mb_metadata):
    """Why: Scheduler._pp_make_skip_output_result allocates its unused
            next_token_ids placeholder on self.device (TPU), so
            process_batch_result_prefill's .tolist() forces a synchronous D2H
            barrier behind the in-flight forward on every PP stage.
    How: AROUND Scheduler._pp_make_skip_output_result; when _pp_wave is active
         on a non-CPU device, allocate the placeholder on CPU.
    Upstream PR or issue: none yet (pending core fix to allocate placeholder on cpu).
    Remove when: core allocates _pp_make_skip_output_result's placeholder on CPU.
    """
    if getattr(scheduler, "_pp_wave", None) is None or scheduler.device == "cpu":
        return original(scheduler, batch, mb_metadata)
    import torch

    from sglang.srt.managers.utils import GenerationBatchResult

    # Middle chunked prefill batches skip output relay, so next_draft_input is
    # None; clear any spec_info populated during the last stage's forward so
    # process_batch_result_disagg_prefill's `batch.spec_info is
    # result.next_draft_input` invariant holds and EAGLE does not force a D2H
    # copy of unused hidden states.
    if getattr(batch, "spec_info", None) is not None:
        batch.spec_info = None

    placeholder = torch.zeros(len(batch.reqs), dtype=torch.int64, device="cpu")
    batch_result = GenerationBatchResult(
        logits_output=None,
        pp_hidden_states_proxy_tensors=None,
        next_token_ids=placeholder,
        can_run_cuda_graph=(mb_metadata.can_run_cuda_graph if mb_metadata else False),
        skipped_output_comm=True,
        fpm_timing=mb_metadata.fpm_timing if mb_metadata else None,
        forward_launch=mb_metadata.forward_launch if mb_metadata else None,
        unified_forward_done=(
            mb_metadata.unified_forward_done if mb_metadata else None
        ),
    )
    d2h_event = scheduler._pp_result_done_event(mb_metadata, side_stream=True)
    return None, batch_result, d2h_event


def hook_specs() -> list[tuple]:
    return [
        (
            "sglang.srt.managers.scheduler.Scheduler._pp_result_done_event",
            reuse_forward_done_event,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._pp_make_skip_output_result",
            cpu_placeholder_skip_output_result,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._pp_process_batch_result",
            note_pp_prefill_batch_collected,
            HookType.AFTER,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._pp_ingest_requests",
            pace_pp_buffered_empty_slots,
            HookType.AROUND,
        ),
    ]
