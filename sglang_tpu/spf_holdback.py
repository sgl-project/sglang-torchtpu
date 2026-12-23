# SPDX-License-Identifier: Apache-2.0
"""Shortest-prefill-first hold-back that backs off from unused reservations (opt-in).

Installed by sglang_tpu/hooks/attn_work_cap.py on
SchedulePolicy.shortest_prefill_chunk_limit (and, to read the resumed
request's memory limit, PrefillAdder.add_chunked_req) when
SGLANG_TPU_SPF_HOLDBACK_FIX=1.

Core's hold-back lowers the resumed chunked request to ``budget - reserved``,
reserving ``ceil_page(uncached)`` plus any encoder-SWA replay rows
(sglang#46063) for each shorter waiting request. Nothing checks that the
reserved requests are then admitted, and admission can keep refusing or never
reach one: ``prefill_max_requests`` counts the chunked request,
SGLANG_DP_ATTN_WORK_CAP admits a later request only whole and only if its work
fits beside the chunk's, memory or request slots may be short. The reserved
room then stays empty every pass and the long prompt advances at
``budget - reserved`` (256-768 tokens) until the aging ranks cross: about the
whole prompt, since aging counts processed tokens.

The fix keeps core's pricing exactly and adds two rules on observed
evidence. A hold is wasted when core reserved room for a waiting request,
that shortened the chunk below what it runs without one (the budget, its
remaining prompt and the work cap), the chunk then ran exactly the shortened
limit while memory would have let it run more (checked next pass from its
progress and the chunk add_chunked_req would give it without a hold: memory,
chunk grid and the memory budget's fit_chunk, so a parked or memory-cut chunk
lost nothing to the hold; where that ceiling is unknown the pass is not
charged), and the request was not admitted
(it is still queued next pass, attempted or not). A pass is productive when
the chunk ran and wasted no hold.

* Per request: a request whose hold is wasted
  ``SGLANG_TPU_SPF_HOLDBACK_MAX_IDLE_PASSES`` (N; 0 turns the fix off) passes
  in a row is left out of core's hold-back for a window of 16 productive
  passes, doubling on each repeat for that request up to 256, then held
  again. Leaving it out calls core with a view of the waiting queue without
  that one request (the real queue is untouched), so the requests around it
  keep their reservations. Any pass that does not waste its hold resets its
  streak; a request that leaves the queue (admitted, cancelled, retracted) is
  forgotten.
* Per episode: after 2N passes in a row that wasted some hold (any pass that
  wastes none, parked or not, ends the run), the chunked
  request holds nothing for a window of the same lengths (16 to 256
  productive passes), so many requests that never fit cost about 2N passes
  per window instead of N each.

Every window also expires after 4x its length in passes, productive or not.
Before any request is left out or any cooldown the limit is core's. State is
per policy (one scheduler, so one rank, per process) and per chunked episode
(the same Req object, rid and retraction count, with progress that only
grows); waiting requests are tracked by object, rid and retraction count, so
a replacement that reuses a rid, or a retracted and requeued request, starts
clean. Other policies and priority scheduling bypass the fix.

Scheduling only: batch makeup changes, model math does not.
"""

from __future__ import annotations

import logging
import time
import weakref
from typing import Optional

from sglang_tpu.attn_work_cap import capped_chunk_tokens
from sglang_tpu.chunk_grid import chunk_grid
from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

_STATE = "_tpu_spf_holdback_state"
_LOG_INTERVAL_S = 60.0
BACKOFF_PASSES = 16
MAX_BACKOFF_PASSES = 256


class _Stats:
    """Process-wide counters (one scheduler per process)."""

    engaged = False
    holdback_passes = 0
    unused_holds = 0
    backoffs = 0
    cooldowns = 0
    last_log = 0.0

    @classmethod
    def reset(cls) -> None:
        cls.engaged = False
        cls.holdback_passes = cls.unused_holds = cls.backoffs = cls.cooldowns = 0
        cls.last_log = 0.0
        _Observed.ref = _Observed.want = None


class _Observed:
    """The chunk add_chunked_req would give the resumed request in the pass in
    flight with no reservation (None: parked or unknown)."""

    ref = None
    mem: Optional[int] = None
    # The resumed request chunk_limit handled this pass (not bypassed, fix
    # on): only its chunk is observed.
    want = None


class _Window:
    """A backoff window: counts down on productive passes, and expires after
    at most 4x its length in passes whatever happens."""

    __slots__ = ("left", "deadline", "count")

    def __init__(self):
        self.left = 0
        self.deadline = 0
        self.count = 0

    def start(self, passes: int) -> None:
        self.count += 1
        self.left = backoff_passes(self.count)
        self.deadline = passes + 4 * self.left

    def active(self, passes: int) -> bool:
        if self.left > 0 and passes >= self.deadline:
            self.left = 0
        return self.left > 0

    def tick(self) -> None:
        if self.left > 0:
            self.left -= 1


class _Waiter:
    """Hold-back history of one waiting request (object, rid and retraction
    count: a request admitted, retracted and requeued starts clean)."""

    __slots__ = ("ref", "rid", "retractions", "streak", "window")

    def __init__(self, req):
        self.ref = weakref.ref(req)
        self.rid = req.rid
        self.retractions = getattr(req, "retraction_count", 0)
        # Confirmed shortening passes in a row that held room for it and did
        # not admit it.
        self.streak = 0
        # Left out of the hold-back while active.
        self.window = _Window()

    def same(self, req) -> bool:
        return (
            self.ref() is req
            and req.rid == self.rid
            and getattr(req, "retraction_count", 0) == self.retractions
        )

    def live(self, queued: dict):
        """The request if it is still the one queued under its id, else None."""
        req = self.ref()
        if req is None or queued.get(id(req)) is not req or not self.same(req):
            return None
        return req


class _RankState:
    """Per SchedulePolicy (per rank), for one chunked episode."""

    def __init__(self, chunked_req):
        self.ref = weakref.ref(chunked_req)
        self.rid = chunked_req.rid
        self.retractions = getattr(chunked_req, "retraction_count", 0)
        self.prefix_len = chunked_req.prefix_len
        # The last pass: waiters core held room for if that shortened the
        # chunk, the limit, and where the chunk started.
        self.held: tuple = ()
        self.last_limit: Optional[int] = None
        self.last_prefix = chunked_req.prefix_len
        # id(req) -> _Waiter, for queued requests only.
        self.waiters: dict = {}
        self.passes = 0
        # Settled passes in a row that wasted a hold; at 2N the whole
        # episode holds nothing for a window.
        self.waste_streak = 0
        self.cooldown = _Window()

    def same_episode(self, req) -> bool:
        return (
            self.ref() is req
            and self.rid == req.rid
            and self.retractions == getattr(req, "retraction_count", 0)
            and req.prefix_len >= self.prefix_len
        )

    def waiter(self, req) -> _Waiter:
        w = self.waiters.get(id(req))
        if w is None or not w.same(req):
            w = self.waiters[id(req)] = _Waiter(req)
        return w


def enabled() -> bool:
    return envs.SGLANG_TPU_SPF_HOLDBACK_FIX.get()


def bypassed(policy) -> bool:
    """Core's hold-back unchanged: not shortest-prefill-first, or priority
    scheduling (core's hold-back ignores priorities)."""
    from sglang.srt.managers.schedule_policy import CacheAwarePolicy

    return policy.policy != CacheAwarePolicy.SHORTEST_PREFILL_FIRST or bool(
        getattr(policy, "enable_priority_scheduling", False)
    )


def backoff_passes(backoffs: int) -> int:
    """The window of the ``backoffs``-th backoff (1-based) of one request."""
    return min(BACKOFF_PASSES << (backoffs - 1), MAX_BACKOFF_PASSES)


def core_held(
    policy, chunked_req, waiting_queue, budget: int, page_size: int, processed_tokens
) -> list:
    """The requests core's hold-back reserves for: the loop of
    SchedulePolicy.shortest_prefill_chunk_limit, line for line."""
    from sglang.srt.managers.schedule_policy import PrefillAdder, _ceil_div

    remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
    chunked_waited = max(0, processed_tokens - chunked_req.arrival_processed_tokens)
    chunked_rank = remaining - policy.shortest_prefill_aging_factor * chunked_waited
    held = []
    reserved = 0
    for req in waiting_queue:
        work = policy._shortest_prefill_work(req)
        charge = _ceil_div(work, page_size) * page_size
        # Core also charges a hit's encoder replay rows (sglang#46063).
        cached = len(req.origin_input_ids) + len(req.output_ids) - work
        charge += PrefillAdder._replay_len(req, cached)
        if (
            policy._shortest_prefill_rank(req, processed_tokens) >= chunked_rank
            or reserved + charge > budget - page_size
        ):
            break
        reserved += charge
        held.append(req)
    return held


def unheld_chunk(chunked_req, budget: int, page_size: int, cap: int) -> int:
    """The chunk the resumed request runs without a hold-back: its remaining
    prompt within the budget, and under the work cap the cap's clip."""
    remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
    n = min(remaining, budget)
    if cap:
        capped = capped_chunk_tokens(
            cap=cap,
            work=0.0,
            ctx=chunked_req.prefix_len,
            remaining=remaining,
            grid=chunk_grid(page_size),
            first=True,
        )
        if capped is not None:
            n = min(n, capped)
    return n


def chunk_limit(
    original,
    policy,
    chunked_req,
    waiting_queue,
    budget: int,
    page_size: int,
    *,
    cap: int = 0,
    held_requests=core_held,
    **kwargs,
) -> Optional[int]:
    """``original``'s hold-back over the waiting queue less the requests backing
    off; ``held_requests`` names the requests ``original`` reserved for."""
    max_idle = envs.SGLANG_TPU_SPF_HOLDBACK_MAX_IDLE_PASSES.get()
    if max_idle <= 0:
        return original(policy, chunked_req, waiting_queue, budget, page_size, **kwargs)
    if not _Stats.engaged:
        _Stats.engaged = True
        _Stats.last_log = time.monotonic()
        logger.info(
            "SGLANG_TPU_SPF_HOLDBACK_FIX=1: a request the SPF hold-back reserved "
            "for and did not admit in %d shortening passes in a row is left out "
            "for %d-%d unshortened passes",
            max_idle,
            BACKOFF_PASSES,
            MAX_BACKOFF_PASSES,
        )
    state = getattr(policy, _STATE, None)
    if state is None or not state.same_episode(chunked_req):
        state = _RankState(chunked_req)
        setattr(policy, _STATE, state)
    state.prefix_len = chunked_req.prefix_len
    state.passes += 1
    _Observed.want = weakref.ref(chunked_req)

    _settle_last_pass(state, chunked_req, waiting_queue, max_idle)
    state.last_prefix = chunked_req.prefix_len
    state.last_limit = None
    _maybe_log()

    if state.cooldown.active(state.passes):
        return original(policy, chunked_req, [], budget, page_size, **kwargs)
    left_out = {
        key for key, w in state.waiters.items() if w.window.active(state.passes)
    }
    view = waiting_queue
    if left_out:
        view = [r for r in waiting_queue if id(r) not in left_out]

    limit = original(policy, chunked_req, view, budget, page_size, **kwargs)
    if limit is None or limit >= unheld_chunk(chunked_req, budget, page_size, cap):
        return limit
    _Stats.holdback_passes += 1
    held = held_requests(
        policy,
        chunked_req,
        view,
        budget,
        page_size,
        kwargs.get("processed_tokens", 0),
    )
    state.held = tuple(state.waiter(r) for r in held)
    state.last_limit = limit
    return limit


def observe_chunk_memory(adder, req) -> None:
    """Record the chunk core's add_chunked_req would give the resumed request
    with no hold-back, as it computes it (read only): the memory ceiling, the
    chunk grid, then the memory budget's fit_chunk (SWA window, shared SWA
    pool). None, so the pass is not charged, where that is unknown (dLLM,
    sharded KV alignment) or the request would be parked. Only the request
    chunk_limit handled this pass is observed (not bypassed, fix on)."""
    want, _Observed.want = _Observed.want, None
    if want is None or want() is not req:
        return
    _Observed.ref = weakref.ref(req)
    _Observed.mem = None
    if (
        adder.dllm_config is not None
        or adder.rem_chunk_tokens is None
        or getattr(adder, "kv_shard_granule", None)
    ):
        return
    budget = adder.memory_budget
    try:
        limit = budget.available_chunk_tokens(adder.rem_chunk_tokens)
        if limit is None:
            return
        remaining = len(req.full_untruncated_fill_ids) - req.prefix_len
        limit = adder.grid_continuation_limit(limit, remaining)
        limit = budget.fit_chunk(
            req,
            state_slots=adder._state_slots_for_req(req),
            extend_input_len=remaining,
            max_new_tokens=adder._swa_new_tokens(req),
            chunk_limit=limit,
            chunk_align=adder.mamba_chunk_grid if adder.mamba_chunk_grid > 1 else None,
        )
        if limit is None:
            return
        _Observed.mem = adder.floor_chunked_tokens(min(remaining, limit), remaining)
    except Exception:  # noqa: BLE001 - an unknown ceiling only skips charging
        logger.debug("SPF hold-back: no-hold chunk ceiling unknown", exc_info=True)


def _observed_memory(chunked_req) -> Optional[int]:
    ref, _Observed.ref = _Observed.ref, None
    if ref is None or ref() is not chunked_req:
        return None
    return _Observed.mem


def _settle_last_pass(state: _RankState, chunked_req, waiting_queue, max_idle):
    """Charge the last pass by what the chunk actually did.

    A shortening pass counts against the waiters it held that are still
    queued only if the chunk ran exactly the limit and memory would have let
    it run more (not parked, not cut to the limit or below by memory, where
    the hold cost it nothing). A productive pass (the chunk ran and no hold
    was wasted) advances the backoff windows and ends the episode's waste
    streak.
    """
    progress = chunked_req.prefix_len - state.last_prefix
    mem = _observed_memory(chunked_req)
    queued = {id(r): r for r in waiting_queue}
    unused = set()
    if (
        state.last_limit is not None
        and progress == state.last_limit
        and mem is not None
        and state.last_limit < mem
    ):
        for w in state.held:
            if w.live(queued) is not None:
                unused.add(id(w))
                w.streak += 1
                _Stats.unused_holds += 1
    productive = progress > 0 and not unused
    state.held = ()
    if unused:
        state.waste_streak += 1
    else:
        # Any pass that wastes no hold ends the run, parked or not.
        state.waste_streak = 0
    if productive:
        state.cooldown.tick()
    waiters = {}
    for key, w in state.waiters.items():
        if w.live(queued) is None:
            continue  # admitted, cancelled, retracted or replaced
        if id(w) not in unused:
            w.streak = 0  # not held, the hold cost nothing, or not confirmed
        if productive:
            w.window.tick()
        if w.streak >= max_idle:
            w.streak = 0
            w.window.start(state.passes)
            _Stats.backoffs += 1
        waiters[key] = w
    state.waiters = waiters
    if state.waste_streak >= 2 * max_idle:
        state.waste_streak = 0
        state.cooldown.start(state.passes)
        _Stats.cooldowns += 1


def _maybe_log() -> None:
    now = time.monotonic()
    if now - _Stats.last_log < _LOG_INTERVAL_S:
        return
    _Stats.last_log = now
    logger.info(
        "SPF hold-back fix: holdback_passes=%d unused_holds=%d backoffs=%d "
        "cooldowns=%d",
        _Stats.holdback_passes,
        _Stats.unused_holds,
        _Stats.backoffs,
        _Stats.cooldowns,
    )
