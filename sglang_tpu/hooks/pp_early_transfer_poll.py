# SPDX-License-Identifier: Apache-2.0
"""Early Raiden KV-transfer vote polling for disaggregated TPU PP prefill.

Why: Under ``SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE=1`` with ``pp_size=8`` and
     ``pp_async_batch_depth=4`` (``pp_loop_size=12``), microbatch ``m`` closes
     its Raiden transfer on the last stage at iteration ``m + 4`` and settles
     over the wire ~230-360 ms later, yet ``_pp_pd_get_prefill_transferred_ids``
     only polls requests after ``_pp_process_batch_result`` moves them into
     ``disagg_prefill_transfer_queue`` at iteration ``m + 11``. Because stage
     ``pp_size - 1`` lags stage 0 by ``pp_size - 1`` pipeline steps in wall
     time, waiting until the last stage reaches iteration ``m + 12`` to cast
     its vote delays stage 0's release consensus until iteration ``m + 19``
     (~1.5-1.6 s of unnecessary KV hold after ``result``).
How: ``HookType.BEFORE`` on ``Scheduler._pp_pd_begin_control_step`` records the
     active microbatch ring index ``mb_id``. ``HookType.AROUND`` on
     ``Scheduler._pp_pd_get_prefill_transferred_ids`` polls eligible in-flight
     final-chunk requests from ``self.mbs`` slots of age
     ``[pp_async_batch_depth, pp_loop_size - 1]`` (oldest first, identical order
     across every PP/TP/CP rank), assigns ``req.pp_transfer_vote_id`` on first
     sight, and publishes terminal ``KVPoll.Success`` / ``KVPoll.Failed`` votes
     into ``self._pp_transfer_votes`` BEFORE invoking ``original(scheduler)``.
     ``original(scheduler)`` still collects PP0 release consensus strictly over
     ``disagg_prefill_transfer_queue`` and ``_deferred_chunked_sender_aborts``,
     which guarantees release only executes at iteration ``k >= m + pp_loop_size``
     (strictly after ``_pp_process_batch_result(m)`` on every stage ``0..pp_size-1``).
     Orphan votes for in-flight requests aborted before entering
     ``disagg_prefill_transfer_queue`` are evicted cleanly from
     ``PPConsensusStore`` once they leave ``mbs``.
Upstream PR or issue: none yet (coupled to TPU Raiden early-close pipeline
     transfers).
Remove when: core ``SchedulerPPMixin._pp_pd_get_prefill_transferred_ids``
     supports platform-provided pre-result early-close transfer polling.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.utils import poll_and_all_reduce_attn_cp_tp_group
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.runtime_context import get_parallel
from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

_LOG_INTERVAL_S = 60.0
_ATTR_MB_ID = "_pp_early_poll_mb_id"
_ATTR_VOTED_REQS = "_pp_early_voted_reqs"
_ATTR_TELEMETRY = "_pp_early_poll_telemetry"


class _EarlyPollTelemetry:
    """Periodic summary counters for early PP transfer-vote polling."""

    def __init__(self, log_interval_s: float = _LOG_INTERVAL_S) -> None:
        self._log_interval_s = log_interval_s
        self._last_log_t = 0.0
        self.early_votes_success = 0
        self.early_votes_failed = 0
        self.cleaned_stale = 0

    def maybe_log(self, *, pp_rank: int, now: float | None = None) -> None:
        total = self.early_votes_success + self.early_votes_failed + self.cleaned_stale
        if total == 0:
            return
        t = time.monotonic() if now is None else now
        if self._last_log_t == 0.0:
            self._last_log_t = t
            return
        if t - self._last_log_t < self._log_interval_s:
            return
        logger.info(
            "pp_early_transfer_poll[pp=%d]: early_ok=%d early_fail=%d stale_cleaned=%d",
            pp_rank,
            self.early_votes_success,
            self.early_votes_failed,
            self.cleaned_stale,
        )
        self._last_log_t = t


def _early_close_enabled(scheduler: Any) -> bool:
    """Whether Raiden early-close pipeline transfers are active on ``scheduler``."""
    bootstrap_queue = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
    kv_mgr = getattr(bootstrap_queue, "kv_manager", None)
    pipeline = getattr(kv_mgr, "_pipeline", None)
    if pipeline is not None:
        return bool(getattr(pipeline, "early_close", False))
    return bool(envs.SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE.get())


def _is_early_poll_eligible(scheduler: Any, req: Any) -> bool:
    """Return True when ``req`` carries a final-chunk early-close transfer.

    Every predicate depends solely on request/scheduler metadata that is
    identical across all PP stages and attention TP/CP ranks at this iteration,
    matching ``pipeline_final_chunks._first_token_row`` so result-point-only
    metadata (logprobs, sampling mask, grammar, checksum) or optimistic
    bootstrap requests stay on the standard post-result poll path.
    """
    return (
        getattr(req, "disagg_kv_sender", None) is not None
        and not getattr(req, "pending_bootstrap", False)
        and not getattr(req, "return_logprob", False)
        and not getattr(req, "return_sampling_mask", False)
        and getattr(req, "grammar", None) is None
        and getattr(req, "metadata_buffer_index", -1) >= 0
        and getattr(scheduler, "kv_checksum_computer", None) is None
    )


def _collect_early_poll_reqs(
    scheduler: Any, *, cur_mb_id: int, pp_size: int
) -> list[Any]:
    """Collect eligible final-chunk requests from mature in-flight ``mbs`` slots.

    At the top of iteration ``k`` (``cur_mb_id = k % pp_loop_size``), ring
    offsets ``1..pp_size`` correspond to microbatches launched at iterations
    ``k - (pp_loop_size - 1)`` through ``k - pp_async_batch_depth`` (oldest
    first): every one of those slots is still awaiting
    ``_pp_process_batch_result``, while younger slots ``age < pp_async_batch_depth``
    have not yet triggered last-stage ``tokens_copied`` early-close.
    """
    mbs = getattr(scheduler, "mbs", ())
    last_mbs = getattr(scheduler, "last_mbs", ())
    pp_loop_size = len(mbs)
    if pp_loop_size <= pp_size or len(last_mbs) != pp_loop_size:
        return []

    queued_ids = {
        id(req) for req in getattr(scheduler, "disagg_prefill_transfer_queue", ())
    }
    queued_ids.update(
        id(req) for req in getattr(scheduler, "_deferred_chunked_sender_aborts", ())
    )
    seen_ids: set[int] = set()
    early_reqs: list[Any] = []

    for offset in range(1, pp_size + 1):
        slot = (cur_mb_id + offset) % pp_loop_size
        batch = mbs[slot]
        if batch is None or batch is last_mbs[slot]:
            continue
        forward_mode = getattr(batch, "forward_mode", None)
        if forward_mode is not None and not forward_mode.is_extend():
            continue
        chunked_req = getattr(batch, "chunked_req", None)
        for req in getattr(batch, "reqs", ()):
            if req is chunked_req:
                continue
            req_obj_id = id(req)
            if req_obj_id in queued_ids or req_obj_id in seen_ids:
                continue
            if not _is_early_poll_eligible(scheduler, req):
                continue
            seen_ids.add(req_obj_id)
            early_reqs.append(req)
    return early_reqs


def _cleanup_stale_early_votes(
    scheduler: Any,
    *,
    early_reqs: list[Any],
    telemetry: _EarlyPollTelemetry,
) -> None:
    """Evict early votes whose requests left ``mbs`` without staying in the
    transfer queue (for example, aborted or requeued at their result point)."""
    tracked = getattr(scheduler, _ATTR_VOTED_REQS, None)
    if not tracked:
        return
    live_ids = {id(req) for req in early_reqs}
    live_ids.update(
        id(req) for req in getattr(scheduler, "disagg_prefill_transfer_queue", ())
    )
    votes = getattr(scheduler, "_pp_transfer_votes", None)
    for vote_id, req in list(tracked.items()):
        if id(req) in live_ids:
            continue
        tracked.pop(vote_id, None)
        if votes is not None and vote_id in votes:
            votes.pop(vote_id, None)
            telemetry.cleaned_stale += 1


def record_pp_control_mb_id(scheduler: Any, mb_id: int) -> None:
    """Record the current PP microbatch slot at the top of each iteration."""
    setattr(scheduler, _ATTR_MB_ID, mb_id)


def early_poll_prefill_transferred_ids(original, scheduler: Any):
    """Publish terminal transfer votes for mature in-flight final chunks before
    delegating consensus collection and pipeline relay to ``original``."""
    if not envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.get():
        return original(scheduler)

    parallel = get_parallel()
    pp_size = parallel.pp_size
    if (
        pp_size <= 1
        or parallel.pp_async_batch_depth <= 0
        or getattr(scheduler, "disaggregation_mode", None) != DisaggregationMode.PREFILL
        or not _early_close_enabled(scheduler)
    ):
        return original(scheduler)

    cur_mb_id = getattr(scheduler, _ATTR_MB_ID, None)
    if cur_mb_id is None:
        wave = getattr(scheduler, "_pp_wave", None)
        cur_mb_id = getattr(wave, "control_slot", None)
    if cur_mb_id is None:
        return original(scheduler)

    telemetry = getattr(scheduler, _ATTR_TELEMETRY, None)
    if telemetry is None:
        telemetry = _EarlyPollTelemetry()
        setattr(scheduler, _ATTR_TELEMETRY, telemetry)

    early_reqs = _collect_early_poll_reqs(
        scheduler, cur_mb_id=cur_mb_id, pp_size=pp_size
    )
    _cleanup_stale_early_votes(scheduler, early_reqs=early_reqs, telemetry=telemetry)

    if early_reqs:
        # Assign vote IDs identically across all PP stages and TP/CP ranks
        # before polling so _pp_next_vote_id stays lockstep across stages.
        early_keys: list[int] = []
        for req in early_reqs:
            if req.pp_transfer_vote_id is None:
                req.pp_transfer_vote_id = scheduler._pp_take_vote_id()
            early_keys.append(req.pp_transfer_vote_id)

        # Reduced across attention TP/CP with identical list length/order on
        # every rank of this stage.
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender for req in early_reqs],
            scheduler.attn_cp_cpu_group,
            scheduler.attn_tp_cpu_group,
        )

        votes = getattr(scheduler, "_pp_transfer_votes", None)
        if votes is not None:
            tracked = getattr(scheduler, _ATTR_VOTED_REQS, None)
            if tracked is None:
                tracked = {}
                setattr(scheduler, _ATTR_VOTED_REQS, tracked)
            for req, key, poll in zip(early_reqs, early_keys, polls, strict=True):
                # Mirror _pp_pd_get_prefill_transferred_ids: failure always
                # overrides an earlier success vote.
                if poll == KVPoll.Failed and votes.get(key) != 1:
                    votes[key] = 1
                    tracked[key] = req
                    telemetry.early_votes_failed += 1
                elif poll == KVPoll.Success and key not in votes:
                    votes[key] = 0
                    tracked[key] = req
                    telemetry.early_votes_success += 1
            telemetry.maybe_log(pp_rank=parallel.pp_rank)

    # Consensus collection on PP0 remains strictly scoped to requests already
    # in disagg_prefill_transfer_queue / _deferred_chunked_sender_aborts, so
    # every release executes at iteration >= m + pp_loop_size on every stage.
    return original(scheduler)


def hook_specs() -> list[tuple[str, Any, HookType]]:
    return [
        (
            "sglang.srt.managers.scheduler.Scheduler._pp_pd_begin_control_step",
            record_pp_control_mb_id,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._pp_pd_get_prefill_transferred_ids",
            early_poll_prefill_transferred_ids,
            HookType.AROUND,
        ),
    ]
