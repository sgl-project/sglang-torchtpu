# SPDX-License-Identifier: Apache-2.0
"""Scheduler side of the Engram split's failure guard (v1, abort-only).

Why: under SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT a rank whose host staging fails
     runs program B on null rows (so no DP rank diverges); nothing computed from
     those rows may reach a client, the radix tree or a session, and a
     persistent failure must stop every DP rank at one step boundary.
How: AROUND Scheduler.run_batch / process_batch_result / ingest_requests /
     open_session (below), built on the existing discard, retirer-abort,
     pending-chunked-abort and DPShutdownVote mechanisms.
Upstream seam issue: not filed (a core "poison this step's requests" API would
     replace the run_batch / process_batch_result wrappers).
Remove when: the split's host staging is replaced by a device row cache, or
     core grows a step-poisoning API.

Only with SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD=1; nothing is registered otherwise.

The split program (compile_policy._guarded_split_step) never lets a staging
failure change which programs a rank runs: it binds null rows and records the
step (engram_split_guard.note_step_failure). This module makes sure nothing
computed from those rows reaches a client or the cache:

- AROUND Scheduler.run_batch, right after the step is launched: if the step
  failed, every request of this rank's batch (and of a mixed step's verify
  part) is marked ``skip_radix_cache_insert`` and ``request_discard``-ed with an
  explicit 503 FINISH_ABORT, before anything (the overlap scheduler's chunk
  stash in the next step's batch selection included) can insert its KV into the
  radix tree. A chunked request becomes the pending chunked abort, so its next
  chunk never launches. The list travels on the step's result. If the rank's
  guard reached its persistent failure count, the scheduler exits gracefully:
  the MLP-sync shutdown vote (DPShutdownVote) stops every attention-DP rank at
  the same step boundary.
- AROUND Scheduler.process_batch_result, before the step's result is
  processed: each poisoned request still in the batch is aborted through the
  request retirer with ``checkpoint=False`` (no tree insertion). It leaves the
  scheduler's lists, so the result processors skip its rows in this step and in
  the already launched next step (still_in_batch): no token from either is
  appended or streamed, and its KV (the next step's slots included) is freed
  under the forward fence. The client receives the abort.

Log lines (read by the split readout): ``site=engram_split_cut aborted
rid=... step=... reason=...`` per request, ``site=engram_split_cut shutdown
step=... reason=...`` once; the model side logs ``poisoned`` per step.
"""

from __future__ import annotations

import logging
from http import HTTPStatus

logger = logging.getLogger(__name__)

_POISONED_ATTR = "_engram_split_poisoned"
_REQ_POISONED = "_engram_split_poisoned"
_SHUTDOWN_LOGGED = [False]
# A persistent failure seen in run_batch (after this iteration's MLP-sync
# gather): applied in the next iteration's ingest_requests, before that
# iteration's gather, so the gather carries this rank's shutdown vote.
_PENDING_SHUTDOWN: list[object] = [None]
# Requests of poisoned steps not yet aborted (a shutdown aborts them first).
_OUTSTANDING: dict[int, object] = {}
# Set once this rank applied the coordinated shutdown: run_event_loop then
# raises, so the scheduler process reports a failure and the launcher tears
# the whole server down (a graceful scheduler exit leaves the HTTP front end up).
_SHUTDOWN_APPLIED = [False]
# kv_accounting phase=idle: logged at most every _IDLE_LOG_EVERY_S seconds.
_IDLE_LOG_EVERY_S = 30.0
_IDLE_LAST_LOG = [float("-inf")]


def _poison_message(reason: str) -> str:
    return (
        "Engram split staging failed for this step on its attention-DP rank "
        f"({reason}); the request is aborted and no token from the step was kept"
    )


def _step_requests(batch) -> list:
    reqs = list(getattr(batch, "reqs", None) or ())
    mixed = getattr(batch, "mixed_verify_batch", None)
    if mixed is not None:
        reqs += [r for r in (getattr(mixed, "reqs", None) or ()) if r not in reqs]
    return reqs


def guarded_run_batch(original, scheduler, batch, *args, **kwargs):
    """AROUND Scheduler.run_batch (see the module docstring)."""
    from sglang.srt.managers.req_types import FINISH_ABORT
    from sglang_tpu.models.deepseek_v41 import engram_split_guard

    stale = engram_split_guard.take_step_failure()
    if stale is not None:
        # A failure recorded outside any run_batch (a warmup / precompile
        # forward) belongs to no request: never let it poison this step.
        logger.warning(
            "[tpu] site=engram_split_cut stale_failure_dropped reason=%s", stale
        )
    result = original(scheduler, batch, *args, **kwargs)
    reason = engram_split_guard.take_step_failure()
    if reason is not None and batch is not None:
        step = getattr(batch, "forward_iter", None)
        poisoned = _step_requests(batch)
        for req in poisoned:
            req.skip_radix_cache_insert = True
            setattr(req, _REQ_POISONED, True)
            req.request_discard(
                FINISH_ABORT(_poison_message(reason), HTTPStatus.SERVICE_UNAVAILABLE)
            )
            _OUTSTANDING[id(req)] = req
        chunked = getattr(scheduler, "chunked_req", None)
        if chunked is not None and any(r is chunked for r in poisoned):
            scheduler._pending_chunked_abort_req = chunked
            # Core's process_pending_chunked_abort aborts it (with the discard
            # reason) at the top of the next batch selection.
            logger.error(
                "[tpu] site=engram_split_cut aborted rid=%s step=%s where=chunked reason=%s",
                chunked.rid,
                step,
                reason,
            )
        if result is not None:
            setattr(result, _POISONED_ATTR, (step, reason, poisoned))
        logger.error(
            "[tpu] site=engram_split_cut poisoned_step step=%s requests=%d reason=%s",
            step,
            len(poisoned),
            reason,
        )
    guard = engram_split_guard.active()
    if guard is not None and guard.should_shutdown() and _PENDING_SHUTDOWN[0] is None:
        _PENDING_SHUTDOWN[0] = (
            getattr(batch, "forward_iter", None),
            f"{guard.persistent_after} consecutive failing split steps on this rank",
        )
    return result


def logged_check_idle_pools(original, checker, *args, **kwargs):
    """AROUND SchedulerInvariantChecker._check_idle_pools: a line (at most every
    _IDLE_LOG_EVERY_S) while the guard is on, so a run shows the idle check ran
    (it reports only leaks); the idle loop runs it every iteration."""
    import time

    out = original(checker, *args, **kwargs)
    now = time.monotonic()
    if now - _IDLE_LAST_LOG[0] >= _IDLE_LOG_EVERY_S:
        _IDLE_LAST_LOG[0] = now
        logger.info("[tpu] site=engram_split_cut kv_accounting phase=idle ok=True")
    return out


def guarded_run_event_loop(original, scheduler, *args, **kwargs):
    """AROUND Scheduler.run_event_loop: after a coordinated persistent-failure
    shutdown this rank applied, fail the scheduler process so the launcher
    stops the whole server (peers have left the loop at the same boundary)."""
    out = original(scheduler, *args, **kwargs)
    if _SHUTDOWN_APPLIED[0]:
        raise RuntimeError(
            "Engram split guard: persistent host staging failure on this rank; "
            "every DP rank stopped at the same step boundary"
        )
    return out


def _abort(scheduler, req, step, reason: str) -> bool:
    """Abort a poisoned request wherever it is now: in the batch (running /
    prefill-launched / chunked) or back in the waiting queue after a
    retraction. False if it is already gone."""
    from sglang.srt.managers.req_types import FINISH_ABORT

    _OUTSTANDING.pop(id(req), None)
    in_batch = scheduler.still_in_batch(req)
    waiting = not in_batch and any(
        r is req for r in (getattr(scheduler, "waiting_queue", None) or ())
    )
    if not (in_batch or waiting) or req.finished():
        return False
    abort = req.discard_output_reason or FINISH_ABORT(
        _poison_message(reason), HTTPStatus.SERVICE_UNAVAILABLE
    )
    req.skip_radix_cache_insert = True
    scheduler.request_retirer.abort(
        req, reason=abort, finished_reason=abort.to_json(), checkpoint=False
    )
    logger.error(
        "[tpu] site=engram_split_cut aborted rid=%s step=%s where=%s reason=%s",
        req.rid,
        step,
        "batch" if in_batch else "waiting",
        reason,
    )
    return True


def guarded_ingest_requests(original, scheduler, *args, **kwargs):
    """AROUND Scheduler.ingest_requests: apply a pending persistent-failure
    shutdown at the top of the iteration, like a ShutdownReq handled here, so
    this iteration's MLP-sync gather carries the vote (DPShutdownVote) and every
    DP rank leaves at the same boundary. The poisoned requests still owed an
    abort get it first."""
    out = original(scheduler, *args, **kwargs)
    pending = _PENDING_SHUTDOWN[0]
    if pending is not None and not scheduler.gracefully_exit:
        step, reason = pending
        for req in list(_OUTSTANDING.values()):
            _abort(scheduler, req, step, "shutdown: " + reason)
        _OUTSTANDING.clear()
        scheduler.gracefully_exit = True
        _SHUTDOWN_APPLIED[0] = True
        if not _SHUTDOWN_LOGGED[0]:
            _SHUTDOWN_LOGGED[0] = True
            logger.error(
                "[tpu] site=engram_split_cut shutdown step=%s reason=%s", step, reason
            )
    return out


def guarded_open_session(original, scheduler, recv_req, *args, **kwargs):
    """AROUND Scheduler.open_session: streaming sessions are refused while the
    guard is on (v1): a streaming session retains a finished turn's KV row
    through its last token, whose KV a poisoned overlap step may have written
    (the retention bypasses skip_radix_cache_insert)."""
    if getattr(recv_req, "streaming", False):
        from sglang.srt.managers.io_struct import OpenSessionReqOutput
        from sglang.srt.runtime_context import get_parallel

        logger.warning(
            "[tpu] site=engram_split_guard refused streaming session %s "
            "(SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD v1)",
            recv_req.session_id,
        )
        parallel = get_parallel()
        if (
            parallel.pp_rank == 0
            and parallel.tp_rank == 0
            and parallel.attn_cp_rank == 0
        ):
            return OpenSessionReqOutput(session_id=recv_req.session_id, success=False)
        return None
    return original(scheduler, recv_req, *args, **kwargs)


def guarded_process_batch_result(original, scheduler, batch, result, *args, **kwargs):
    """AROUND Scheduler.process_batch_result (see the module docstring)."""
    marked = getattr(result, _POISONED_ATTR, None) if result is not None else None
    if marked is not None:
        step, reason, poisoned = marked
        for req in poisoned:
            _abort(scheduler, req, step, reason)
    return original(scheduler, batch, result, *args, **kwargs)


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD.get():
        return []
    return [
        (
            "sglang.srt.managers.scheduler.Scheduler.run_batch",
            guarded_run_batch,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.process_batch_result",
            guarded_process_batch_result,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.ingest_requests",
            guarded_ingest_requests,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.open_session",
            guarded_open_session,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler_components.invariant_checker."
            "SchedulerInvariantChecker._check_idle_pools",
            logged_check_idle_pools,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.run_event_loop",
            guarded_run_event_loop,
            HookType.AROUND,
        ),
    ]
