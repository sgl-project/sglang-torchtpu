# SPDX-License-Identifier: Apache-2.0
"""Early admission: prime the next prefill pass's radix walks in the
scheduler's idle result wait (SGLANG_TPU_EARLY_ADMIT_PREMATCH).

Why: at DSV4.1 c64 every extend pass is DP-lockstep, and a rank that admits a new
     request is the last to reach the MLP sync in most passes: its pre-sync host
     work (calc_priority's walks over the waiting queue, the admission loop's
     walk, init_new / prepare_for_extend) delays every rank. The walks need no
     decision: they can run before the pass, while the scheduler thread waits
     for the previous step's result and the device is busy anyway.
How: after a launch, the first blocking TpuAsyncCopyEvent.synchronize of the
     iteration (the overlap loop's result wait) first walks, for each waiting
     request, the two keys the next pass will match (the shortest-prefill-first
     key of SchedulePolicy._compute_prefix_matches and the capped key of
     Req.init_next_round_input), through HeldMatchState.prime
     (sglang_tpu/calc_priority_held_match.py). The pass then reuses them; the
     held-match contract (tree epoch, insert check, eviction liveness, request,
     key) decides validity and a stale hold is simply walked again (today's
     path). Nothing else is decided or allocated early, so the pass's choices
     and everything the DP MLP sync exchanges are unchanged.
     Priming stops as soon as the result is ready (``query()`` between walks),
     runs only while the prefill-decode countdown is below
     SGLANG_TPU_EARLY_ADMIT_SLOTS, and only with free KV above 2 x
     max_prefill_tokens (no eviction can run before the pass, so the earlier
     path touch cannot change an eviction order).
Exactness: a primed walk is the walk the pass would take, and the pass reuses
     it with the same path touch (HeldMatchState.match): match results, the
     pass's decisions and everything the MLP sync exchanges are unchanged. Only
     walks that split nothing are primed (read-only FULL probe first), and the
     priority key only when the pass will re-match every waiting request with
     the same array (SGLANG_OPT_PREFIX_MATCH_NO_COPY, not bounded LPM), so every
     path the pass matches ends with the same recency as without priming. The
     one difference: a request that leaves the queue (abort) before any pass
     matches it keeps its primed touch; that can only change which cached
     prefixes an eviction picks, never a match result. Retracted requests
     (output tokens) are not primed.
Errors: any exception in the slot disables it for the process (never raised
     into the scheduler).
Upstream PR or issue: none.
Remove when: the scheduler prepares the next prefill pass off the critical path.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from typing import Callable, Optional

from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

__all__ = [
    "EarlyAdmitState",
    "STATE",
    "prime_waiting",
    "on_iteration",
    "on_run_batch",
    "on_result_wait",
]


class EarlyAdmitState:
    """Per-process slot bookkeeping (one scheduler per process)."""

    def __init__(self) -> None:
        self.scheduler = None
        self.tid: Optional[int] = None
        self.launched = False  # a batch was launched this iteration
        self.busy = False
        self.disabled = False
        # Time budget: the last _RING slot-length samples (seconds; 0 for a
        # launch whose result was already ready, so zero-slack slots count) and
        # an EWMA of one primed walk's cost.
        self.slots: collections.deque = collections.deque(maxlen=_RING)
        self.walk_ewma: Optional[float] = None
        self.zero_noted = False  # this iteration's zero-slack sample taken

    def note_slot(self, seconds: float) -> None:
        self.slots.append(seconds)

    def slot_q25(self) -> Optional[float]:
        """q25 of the recent slot lengths; None until _MIN_SAMPLES exist."""
        if len(self.slots) < _MIN_SAMPLES:
            return None
        return sorted(self.slots)[len(self.slots) // 4]

    def note_walk(self, seconds: float) -> None:
        self.walk_ewma = _ewma(self.walk_ewma, seconds)

    def over_budget(self, elapsed: float) -> bool:
        """Whether one more walk would likely run past the slot: elapsed plus
        1.2 x the walk EWMA beyond SGLANG_TPU_EARLY_ADMIT_BUDGET_FRAC x the
        slot q25. Unknown estimates never stop a walk (query() still does)."""
        frac = envs.SGLANG_TPU_EARLY_ADMIT_BUDGET_FRAC.get()
        q25 = self.slot_q25()
        if frac <= 0 or q25 is None or self.walk_ewma is None:
            return False
        return elapsed + 1.2 * self.walk_ewma > frac * q25


_ALPHA = 0.125
_RING = 32
_MIN_SAMPLES = 8


def _ewma(old: Optional[float], new: float) -> float:
    return new if old is None else old + _ALPHA * (new - old)


STATE = EarlyAdmitState()


def _held_state(scheduler):
    from sglang_tpu.calc_priority_held_match import held_state_of_cache

    return held_state_of_cache(getattr(scheduler, "tree_cache", None))


def _eligible(req) -> bool:
    """Requests whose walks may be primed: the ones the held matches serve and
    whose admission match is an ordinary key walk. A request with output tokens
    (retracted) builds a new key array per call: not primed."""
    return not (
        req.finished()
        or len(req.output_ids)
        or req.multimodal_inputs is not None
        or req.session is not None
        or req.positional_embed_overrides is not None
        or req.input_embeds is not None
        or req.is_dllm()
    )


def _countdown_ok(scheduler, slots: int) -> bool:
    if slots <= 0:
        return True
    remaining = getattr(scheduler, "_prefill_decode_interval_remaining", 0) or 0
    return remaining < slots


def _free_ok(scheduler) -> bool:
    try:
        free = int(scheduler.token_to_kv_pool_allocator.available_size())
        need = 2 * int(scheduler.max_prefill_tokens)
    except Exception:  # noqa: BLE001 - unknown allocator: do not prime
        return False
    return free >= need


def prime_waiting(
    scheduler, should_stop: Callable[[], bool], state: EarlyAdmitState = STATE
) -> int:
    """Prime both match keys of every eligible waiting request, in queue order,
    until ``should_stop()``. Returns the number of walks taken."""
    from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
    from sglang.srt.mem_cache.capacity import shares_memory
    from sglang.srt.mem_cache.common import _req_radix_key, req_prefix_token_ids

    held = _held_state(scheduler)
    waiting = getattr(scheduler, "waiting_queue", None)
    if held is None or not waiting:
        return 0
    tree_cache = scheduler.tree_cache
    if getattr(tree_cache, "disable", False):
        return 0
    if not _countdown_ok(scheduler, envs.SGLANG_TPU_EARLY_ADMIT_SLOTS.get()):
        return 0
    if not _free_ok(scheduler):
        return 0
    running = getattr(scheduler, "running_batch", None)
    if running is not None and getattr(running, "batch_is_full", False):
        # The next pass returns before calc_priority: a primed path would be
        # touched with no matching touch at the pass.
        return 0
    apply_actions = tree_cache._apply_cache_actions
    defer_cow_slot = shares_memory(scheduler.token_to_kv_pool_allocator)
    cow_mamba = tree_cache.supports_mamba()
    from sglang.srt.environ import envs as core_envs

    policy = getattr(scheduler, "policy", None)
    prime_priority = core_envs.SGLANG_OPT_PREFIX_MATCH_NO_COPY.get() and not getattr(
        policy, "_bounded_active", False
    )
    walked = 0
    for req in list(waiting):
        if should_stop():
            break
        if not _eligible(req):
            continue
        # SchedulePolicy._compute_prefix_matches: match_kv_cache(r, cache, tokens).
        # The priority hold needs the same array object at the pass, which only
        # SGLANG_OPT_PREFIX_MATCH_NO_COPY gives (origin_input_ids itself); a pass
        # that does not match every waiting request (bounded LPM) is not primed.
        if prime_priority:
            tokens = req_prefix_token_ids(req)
            key_p = _req_radix_key(tree_cache, req, tokens, None)
            params_p = MatchPrefixParams(key=key_p, req=req)
            t = time.perf_counter()
            if held.prime(params_p, "p", apply_actions) == "walked":
                state.note_walk(time.perf_counter() - t)
                walked += 1
        if should_stop():
            break
        # Req.init_next_round_input: the fill ids capped at
        # _compute_max_prefix_len, through match_kv_cache. An eligible request
        # has no output, so the fill ids equal origin_input_ids; priming walks
        # origin_input_ids itself, which lets the admission match prove the
        # fill copy's content in O(1) (calc_priority_held_match._content_stamp).
        tokens = req.origin_input_ids
        key_a = _req_radix_key(
            tree_cache, req, tokens, req._compute_max_prefix_len(len(tokens))
        )
        params_a = MatchPrefixParams(
            key=key_a, cow_mamba=cow_mamba, defer_cow_slot=defer_cow_slot, req=req
        )
        t = time.perf_counter()
        if held.prime(params_a, "a", apply_actions) == "walked":
            state.note_walk(time.perf_counter() - t)
            walked += 1
    return walked


# ---- hooks (registered by sglang_tpu/hooks/early_admit.py) -----------------


def on_iteration(original, scheduler, *args, **kwargs):
    """AROUND Scheduler.increment_scheduler_iterations: a new iteration."""
    STATE.launched = False
    return original(scheduler, *args, **kwargs)


def on_run_batch(original, scheduler, *args, **kwargs):
    """AROUND Scheduler.run_batch: mark the iteration's launch (scheduler thread)."""
    result = original(scheduler, *args, **kwargs)
    STATE.scheduler = scheduler
    STATE.tid = threading.get_ident()
    STATE.launched = True
    STATE.zero_noted = False
    return result


def _disable(st: EarlyAdmitState, why: str) -> None:
    """Disable the slot after an error (call from an ``except`` block); never
    raises. Idempotent."""
    st.disabled = True
    try:
        logger.exception("[early_admit] %s", why)
    except Exception:  # noqa: BLE001, S110 - logging must not fail the step
        pass


def on_result_wait(original, event, *args, **kwargs):
    """AROUND TpuAsyncCopyEvent.synchronize: the iteration's first blocking
    result wait after a launch is the priming slot."""
    st = STATE
    if (
        st.launched
        and not st.busy
        and not st.disabled
        and st.tid == threading.get_ident()
    ):
        try:
            blocking = not event.query()
        except Exception:  # noqa: BLE001 - let the original wait raise it
            blocking = False
        if not blocking:
            # A launch whose result is already ready: one zero-slack sample per
            # iteration (a mixed step's second wait may still block).
            if not st.zero_noted:
                st.zero_noted = True
                st.note_slot(0.0)
        if blocking:
            # One slot per iteration: the first wait that would block (a mixed
            # step's first result may already be ready).
            st.launched = False
            t0 = time.perf_counter()
            # Slot-length sample: when the result is first seen ready during
            # priming, the last time it was still pending (a lower bound, so an
            # overrun is never counted as slack); else the wait's return.
            seen = {"pending": t0, "ready": False}

            def probe() -> bool:
                """Readiness, recording the last time the result was pending."""
                if seen["ready"]:
                    return True
                now = time.perf_counter()
                if event.query():
                    seen["ready"] = True
                    return True
                seen["pending"] = now
                return False

            def should_stop() -> bool:
                if probe():
                    return True
                return st.over_budget(seen["pending"] - t0)

            st.busy = True
            try:
                if envs.SGLANG_TPU_EARLY_ADMIT_PREMATCH.get():
                    prime_waiting(st.scheduler, should_stop, st)
            except Exception:  # noqa: BLE001 - priming is optional; never fail the step
                _disable(st, "priming disabled after an error")
            finally:
                st.busy = False
            # The last step may have run past readiness with no check after it.
            # A sample only: a failing query is left to the original wait.
            try:
                probe()
            except Exception:  # noqa: BLE001, S110 - never fail the step
                pass
            result = original(event, *args, **kwargs)
            end = seen["pending"] if seen["ready"] else time.perf_counter()
            st.note_slot(end - t0)
            return result
    return original(event, *args, **kwargs)
