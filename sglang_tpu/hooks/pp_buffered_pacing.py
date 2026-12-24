# SPDX-License-Identifier: Apache-2.0
"""Pace PP0 buffered empty slots and clear stale spec_info on skipped chunked PP outputs.

Why: (1) Under ``PPBufferedHandoff`` on disaggregated PP prefill, empty
     iterations on PP0 return in microseconds; when ``waiting_queue`` drains
     while an earlier batch is in flight, PP0 races through the remaining empty
     slots and blocks on ``_pp_recv_dict_from_prev_stage`` waiting for the last
     stage, leaving new arrivals unread in ZMQ and delaying transfer releases.
     (2) When a middle chunked prefill batch skips output relay on TPU PP
     (``Scheduler._pp_make_skip_output_result``), ``result.next_draft_input`` is
     ``None``, so leaving a non-None ``batch.spec_info`` from the last stage's
     forward violates ``process_batch_result_disagg_prefill``'s
     ``assert batch.spec_info is result.next_draft_input`` invariant.
How: (1) AFTER ``Scheduler._pp_process_batch_result`` counts collected batches
     on PP0. AROUND ``Scheduler._pp_ingest_requests`` paces empty slots on PP0
     (only when ``attn_tp_size * attn_cp_size == 1``, after at least
     ``pp_async_batch_depth`` empty slots have been relayed so the last stage
     can send deferred outputs, and while an earlier batch is still in flight),
     polling every 2 ms and waking immediately on new arrivals, bootstrap
     readiness, last-stage output completion (``__pp_buffered_outputs_sent__``),
     or transfer-release consensus.
     (2) BEFORE ``Scheduler._pp_make_skip_output_result`` clears stale
     ``batch.spec_info`` when ``_pp_wave`` is active.
Upstream PR or issue: not filed; ``PPBufferedHandoff`` pacing is TPU-specific
     and clearing ``batch.spec_info`` on skipped pure-chunked outputs is a
     follow-up to sgl-project/sglang-torchtpu#3069.
Remove when: ``PPBufferedHandoff`` pacing moves into an upstream PP transport
     seam and core ``Scheduler._pp_make_skip_output_result`` clears
     ``batch.spec_info`` directly.
"""

from __future__ import annotations

import time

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


def clear_stale_spec_info_on_skip_output(scheduler, batch, mb_metadata):
    """Clear stale ``batch.spec_info`` when pure-chunked PP output comm is skipped.

    Middle chunked prefill batches skip output relay, so
    ``result.next_draft_input`` is ``None``; clearing any ``spec_info``
    populated during the last stage's forward preserves
    ``process_batch_result_disagg_prefill``'s
    ``batch.spec_info is result.next_draft_input`` invariant and avoids forcing
    a D2H copy of unused draft hidden states.
    """
    if (
        getattr(scheduler, "_pp_wave", None) is not None
        and getattr(batch, "spec_info", None) is not None
    ):
        batch.spec_info = None


def hook_specs() -> list[tuple]:
    return [
        (
            "sglang.srt.managers.scheduler.Scheduler._pp_make_skip_output_result",
            clear_stale_spec_info_on_skip_output,
            HookType.BEFORE,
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
