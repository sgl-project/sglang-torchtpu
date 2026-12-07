# SPDX-License-Identifier: Apache-2.0
"""Why prefill passes end short while requests wait (opt-in, read-only counter).

Why: under DP attention a rank's prefill pass that stops with chunk rows unused while
     its queue waits loses prefill capacity; c256 is prefill-capacity bound. AgentX
     c256 (j-a31e3d9d): 5 % of steady passes end ~650 of 2048 rows short with a queue;
     the shortest-prefill-first hold-back explains part of them, the attention-work
     cap another part, and some stops are unknown (c256-postext/SHORTPASS.md). The
     scheduler's candidate loop breaks on the first refused request, so the stage
     that refused the pass's last candidate names the stop.
How: pass-through unless SGLANG_TPU_PREFILL_REFUSAL_COUNTER=1. Read-only: every hook
     calls the original, returns its result unchanged and only records what it saw;
     any error in the counter disables it (logged once) and never reaches serving.
     The refusing stage is observed, not re-derived:
  * Registered BEFORE hooks/attn_work_cap.py (so the cap wraps them):
    - AROUND SchedulePolicy.shortest_prefill_chunk_limit: core's own hold-back limit
      for the resumed chunk (before any cap clip);
    - AROUND PrefillAdder.add_one_req: the candidate reached core (the cap did not
      refuse it first) and the chunk_tokens_cap the cap handed core;
    - AROUND PrefillAdder._check_prefill_budget: the chunk limit the budgets priced
      the candidate at;
    - AROUND PrefillAdder._select_prefill_admission: the selection's verdict.
  * Registered AFTER hooks/attn_work_cap.py (wrapping it):
    - AROUND Scheduler._get_new_batch_prefill_raw scopes one pass and files a pass
      that executed at least a page fewer rows than its chunk budget (new + replay
      rows, as "Prefill batch" logs them) while the queue waits, by (resumed a
      chunked request?, stop reason);
    - AFTER PrefillAdder.add_chunked_req notes the resumed request, whether core's
      hold-back limited it and whether the cap clipped it below that;
    - AROUND PrefillAdder.add_one_req names the stop of a refused candidate (attn_cap,
      max_requests, chunked_wait, memory, replay_room, budget, one_partial[_held_back |
      _cap_clipped], sub_page_room, post_select, other) or of an admitted one the pass
      ends on (attn_cap_cut, chunk_cut, budget_full, memory_after).
  Engagement line: [sched] site=prefill_refusals ... used=True.
Upstream PR or issue: none (diagnostic).
Remove when: the short-pass stops are understood and fixed.
"""

from __future__ import annotations

import logging
from collections import Counter

from sglang.srt.plugins.hook_registry import HookType
from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

_LOG_EVERY_PASSES = 2000  # arbitrary
_LOG_FIRST = 3


class _PassRecord:
    """The prefill pass in flight (the scheduler thread is the only caller)."""

    def __init__(self) -> None:
        self.active = False
        self.resumed = False
        self.held_back = False  # core's hold-back limited the resumed chunk
        self.cap_clipped = False  # the attention cap clipped it below that
        self.spf_limit = None  # core's hold-back limit
        self.last_refusal: str | None = None
        self.incoming_cap = {}  # id(req) -> chunk_tokens_cap the scheduler passed
        self.reached = {}  # id(req) -> chunk_tokens_cap core received (after the cap)
        self.budget_limit = {}  # id(req) -> (can_admit, chunk limit) from the budgets
        self.selected = {}  # id(req) -> selection verdict (AddReqResult or "admission")
        self.selection_args = {}  # id(req) -> (host_hit_length, truncation_align_size)


class _Counts:
    def __init__(self) -> None:
        self.passes = 0
        self.short_with_queue = 0
        self.short_rows = 0
        self.by_reason: Counter = Counter()  # ("resumed"|"fresh", reason) -> passes
        self.rows_by_reason: Counter = Counter()

    def line(self) -> str:
        reasons = " ".join(
            f"{kind}:{reason}={n}/{self.rows_by_reason[(kind, reason)]}"
            for (kind, reason), n in sorted(self.by_reason.items())
        )
        return (
            f"passes={self.passes} short_with_queue={self.short_with_queue} "
            f"short_rows={self.short_rows} {reasons}"
        )


PASS = _PassRecord()
COUNTS = _Counts()
_BROKEN = False


def _on() -> bool:
    return not _BROKEN and envs.SGLANG_TPU_PREFILL_REFUSAL_COUNTER.get()


def _enabled() -> bool:
    """Whether the counter is on; never raises (a failure disables it)."""
    global _BROKEN
    try:
        return _on()
    except Exception:  # noqa: BLE001
        _BROKEN = True
        return False


def _recording() -> bool:
    """Whether a pass is being recorded; never raises."""
    return _enabled() and PASS.active


def _safely(fn, *args) -> None:
    """Run a diagnostic step; an error disables the counter instead of serving."""
    global _BROKEN
    try:
        fn(*args)
    except Exception:  # noqa: BLE001 - a diagnostic must never fail a pass
        _BROKEN = True
        try:
            logger.exception("prefill refusal counter disabled after an internal error")
        except Exception:  # noqa: BLE001 - nor may reporting it
            pass


# ---- inner probes (wrapped by the attention-cap hooks) ------------------------------


def note_spf_limit(original, policy, *args, **kwargs):
    limit = original(policy, *args, **kwargs)
    if _recording():
        _safely(setattr, PASS, "spf_limit", limit)
    return limit


def _record_reached(req, args, kwargs) -> None:
    cap = kwargs.get("chunk_tokens_cap", args[2] if len(args) >= 3 else None)
    PASS.reached[id(req)] = cap


def note_reached(original, adder, req, *args, **kwargs):
    if _recording():
        _safely(_record_reached, req, args, kwargs)
    return original(adder, req, *args, **kwargs)


def note_budget(original, adder, req, *args, **kwargs):
    result = original(adder, req, *args, **kwargs)
    if _recording():
        _safely(PASS.budget_limit.__setitem__, id(req), result)
    return result


def _record_selected(req, result, kwargs) -> None:
    from sglang.srt.managers.schedule_policy import AddReqResult

    PASS.selected[id(req)] = (
        result if isinstance(result, AddReqResult) else ("admission", result)
    )
    # The inputs of this (possibly re-)selection: core re-selects with host hit 0
    # when a host load-back delivers nothing.
    PASS.selection_args[id(req)] = (
        kwargs.get("host_hit_length", req.host_hit_length),
        kwargs.get("truncation_align_size"),
    )


def note_selected(original, adder, req, *args, **kwargs):
    result = original(adder, req, *args, **kwargs)
    if _recording():
        _safely(_record_selected, req, result, kwargs)
    return result


# ---- outer hooks ------------------------------------------------------------------


def classify_refusal(adder, req, result, has_chunked_req: bool) -> str:
    """The stage that refused ``req`` (not admitted), from what the probes saw."""
    from sglang.srt.managers.schedule_policy import AddReqResult
    from sglang_tpu.hooks import attn_work_cap

    if id(req) not in PASS.reached:
        # The cap hook answers before core when it gives no room.
        return "attn_cap" if attn_work_cap._Pass.cap else "pre_core"
    selected = PASS.selected.get(id(req))
    if selected is None:  # core refused before selecting a shape
        pmr = adder.prefill_max_requests
        if pmr is not None and len(adder.can_run_list) >= pmr:
            return "max_requests"
        if adder.chunked_req_waits:
            return "chunked_wait"
        return "memory" if result is AddReqResult.NO_TOKEN else "pre_select"
    if isinstance(selected, tuple):  # a shape was selected, then refused (delayer,
        # scratch, load-back): not observed separately
        return "memory" if result is AddReqResult.NO_TOKEN else "post_select"
    if selected is AddReqResult.NO_TOKEN:
        return "memory"
    if getattr(AddReqResult, "UNSCHEDULABLE", None) is selected:
        return "unschedulable"
    # Selection said OTHER: which of its branches.
    if adder.rem_chunk_tokens is None:
        return "other"
    host_hit, align = PASS.selection_args.get(id(req), (req.host_hit_length, None))
    prefix = req.prefix_len + host_hit
    if adder.rem_chunk_tokens - adder._replay_len(req, prefix) <= 0:
        return "replay_room"
    budget = PASS.budget_limit.get(id(req))
    if budget is None:
        return "other"
    can_admit, limit = budget
    if not can_admit:
        return "budget"
    cap = PASS.reached.get(id(req))
    if limit is not None and cap is not None:
        limit = min(limit, cap)
    extend = len(req.full_untruncated_fill_ids) - prefix
    fit = extend if adder.exact_chunk_fill else adder.ceil_paged_tokens(extend)
    if limit is not None and fit > limit:
        if has_chunked_req:
            if PASS.cap_clipped:
                return "one_partial_cap_clipped"
            return "one_partial_held_back" if PASS.held_back else "one_partial"
        if limit < max(adder.page_size, align or 0):
            return "sub_page_room"
    return "other"


def _classify_admitted(adder, req, result, rows_before) -> None:
    """``req`` was admitted and the pass stops after it: why."""
    from sglang.srt.managers.schedule_policy import AddReqResult

    if adder.new_chunked_req is req and rows_before is not None:
        cap = PASS.reached.get(id(req))
        incoming = PASS.incoming_cap.get(id(req))
        budget = PASS.budget_limit.get(id(req))
        limit = budget[1] if budget else None
        # The attention cap lowered what the scheduler passed, and that bound below
        # the budgets' limit (a dynamic chunk cap alone is a chunk_cut).
        lowered = cap is not None and (incoming is None or cap < incoming)
        cap_bound = lowered and (limit is None or cap < limit)
        if rows_before - req.extend_len >= adder.page_size:
            PASS.last_refusal = "attn_cap_cut" if cap_bound else "chunk_cut"
            return
    if result is AddReqResult.NO_TOKEN:
        PASS.last_refusal = "memory_after"
    else:
        PASS.last_refusal = "budget_full"


def count_refusal(original, adder, req, *args, **kwargs):
    """AROUND PrefillAdder.add_one_req (outside the attention-cap hook)."""
    rows_before = adder.rem_chunk_tokens
    if _recording():
        _safely(_record_incoming, req, args, kwargs)
    result = original(adder, req, *args, **kwargs)
    if _recording():
        _safely(_after_add, adder, req, result, rows_before, args, kwargs)
    return result


def _record_incoming(req, args, kwargs) -> None:
    cap = kwargs.get("chunk_tokens_cap", args[2] if len(args) >= 3 else None)
    PASS.incoming_cap[id(req)] = cap


def _after_add(adder, req, result, rows_before, args, kwargs) -> None:
    from sglang.srt.managers.schedule_policy import AddReqResult

    admitted = any(r is req for r in adder.can_run_list)
    if result is AddReqResult.CONTINUE:
        PASS.last_refusal = None  # a later admission clears an earlier skip
        return
    if admitted:
        _classify_admitted(adder, req, result, rows_before)
        return
    has_chunked = kwargs.get("has_chunked_req", args[0] if args else False)
    PASS.last_refusal = classify_refusal(adder, req, result, bool(has_chunked))


def note_resumed(result, adder, req, *args, **kwargs):
    """AFTER PrefillAdder.add_chunked_req."""
    if _recording():

        def note():
            limit = adder.chunked_req_limit
            PASS.resumed = True
            # Only a limit the executed chunk ran into explains the pass (memory may
            # have cut it shorter).
            binding = (
                limit is not None
                and any(r is req for r in adder.can_run_list)
                and req.extend_len >= limit
            )
            spf = PASS.spf_limit
            PASS.cap_clipped = binding and (spf is None or limit < spf)
            PASS.held_back = binding and not PASS.cap_clipped and spf is not None

        _safely(note)
    return result


def count_pass(original, scheduler, *args, **kwargs):
    """AROUND Scheduler._get_new_batch_prefill_raw."""
    if not _enabled():
        return original(scheduler, *args, **kwargs)
    _safely(PASS.__init__)
    PASS.active = True
    try:
        result = original(scheduler, *args, **kwargs)
    finally:
        PASS.active = False
    _safely(_classify_pass, scheduler, result)
    return result


def _pass_rows(batch) -> int:
    """Rows the pass executes, as "Prefill batch" logs them: new + replay tokens."""
    stats = batch.prefill_stats
    return stats.log_input_tokens + stats.log_replay_tokens


def _classify_pass(scheduler, result) -> None:
    batch = result[0] if isinstance(result, tuple) else None
    budget = scheduler.chunked_prefill_size
    if batch is None or not budget or getattr(batch, "prefill_stats", None) is None:
        return
    COUNTS.passes += 1
    unused = budget - _pass_rows(batch)
    if unused >= scheduler.page_size and scheduler.waiting_queue:
        kind = "resumed" if PASS.resumed else "fresh"
        reason = PASS.last_refusal or "none"
        COUNTS.short_with_queue += 1
        COUNTS.short_rows += unused
        COUNTS.by_reason[(kind, reason)] += 1
        COUNTS.rows_by_reason[(kind, reason)] += unused
    if COUNTS.passes <= _LOG_FIRST or COUNTS.passes % _LOG_EVERY_PASSES == 0:
        logger.info("[sched] site=prefill_refusals %s used=True", COUNTS.line())


_POLICY = "sglang.srt.managers.schedule_policy."


def inner_hook_specs() -> list[tuple]:
    """Registered BEFORE hooks/attn_work_cap.py (the cap wraps them)."""
    adder = _POLICY + "PrefillAdder."
    return [
        (
            _POLICY + "SchedulePolicy.shortest_prefill_chunk_limit",
            note_spf_limit,
            HookType.AROUND,
        ),
        (adder + "add_one_req", note_reached, HookType.AROUND),
        (adder + "_check_prefill_budget", note_budget, HookType.AROUND),
        (adder + "_select_prefill_admission", note_selected, HookType.AROUND),
    ]


def hook_specs() -> list[tuple]:
    """Registered AFTER hooks/attn_work_cap.py (wrapping it)."""
    adder = _POLICY + "PrefillAdder."
    return [
        (
            "sglang.srt.managers.scheduler.Scheduler._get_new_batch_prefill_raw",
            count_pass,
            HookType.AROUND,
        ),
        (adder + "add_chunked_req", note_resumed, HookType.AFTER),
        (adder + "add_one_req", count_refusal, HookType.AROUND),
    ]
