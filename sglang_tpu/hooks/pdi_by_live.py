# SPDX-License-Identifier: Apache-2.0
"""Prefill-decode interval keyed on the global live decoder count (opt-in).

Why: --prefill-decode-interval re-arms a fixed number of decode-only rounds after
     every extend. When many requests are decoding, each extend stalls all of them,
     so spacing extends further apart buys interactivity and throughput; when few
     decode, the same spacing only delays prompts (TTFT). It is meant to pair with
     SRPT prefill ordering (two-pass release); alone (no SRPT) it trades TTFT for
     interactivity.
How: pass-through unless SGLANG_TPU_PDI_LIVE_THRESHOLD > 0 (read when the plugin hooks
     are built; 0 registers nothing).
  * AROUND Scheduler._arm_prefill_decode_interval: on a decode step it records the
    global live count, sum(batch.global_num_tokens) (the MLP sync's already gathered
    per-rank batch sizes, i.e. requests, so every DP rank reads the same number and
    keeps the same cadence; no extra collective); a mixed step's plan gives
    the synced verify counts; an idle step (no batch on any rank) resets it to 0. When core re-arms after
    an extend, the interval becomes HIGH if the recorded count >= THRESHOLD, else LOW
    (0 = core's --prefill-decode-interval). Steps core does not re-arm
    (a decode step, interval 0) are untouched.
  The live count and the chosen state are latched at each re-arm (_tpu_pdi_latched).
  With SGLANG_TPU_PDI_LIVE_HYSTERESIS = H the state goes HIGH at live >= THRESHOLD
  and back to LOW only below THRESHOLD - H, so it does not flap around the threshold;
  every rank sees the same synced count and starts LOW, so the states agree.
  Every 256 re-arms DP rank 0 logs a [pdi-live] line with
  re-arms and budgeted decode-only rounds per state (the countdowns armed; a time
  share only when the queue stays backlogged, since rounds cut short by
  prefill_decode_interval_min_bs or run after the countdown are not counted).
  Before the first decode step, and after an idle gap, the count is 0, so LOW applies.
Upstream PR or issue: none.
Remove when: core keys the interval on the live count.
"""

from __future__ import annotations

import logging

from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

_LIVE = "_tpu_pdi_live"
_STATE = "_tpu_pdi_state"  # "high" | "low"; identical on every DP rank (same inputs, same start)
_LATCH = "_tpu_pdi_latched"  # (live, state, interval) used at the last re-arm
_STATS = "_tpu_pdi_stats"
_RANKS = (
    "_tpu_pdi_prefill_ranks"  # synced prefill-rank counts of the last re-arm passes
)
_SENTINEL = -(1 << 30)
_LOG_EVERY = 256  # re-arms between [pdi-live] lines
_logged = False


def settings() -> tuple[int, int, int]:
    """(threshold, high, low); threshold 0 = off."""
    return (
        max(0, envs.SGLANG_TPU_PDI_LIVE_THRESHOLD.get()),
        max(0, envs.SGLANG_TPU_PDI_LIVE_HIGH.get()),
        max(0, envs.SGLANG_TPU_PDI_LIVE_LOW.get()),
    )


def cost_on() -> bool:
    """SGLANG_TPU_PDI_COST_AWARE (the only read on the off path)."""
    return bool(envs.SGLANG_TPU_PDI_COST_AWARE.get())


def cost_settings() -> tuple[bool, int, int, int, int, int]:
    """SGLANG_TPU_PDI_COST_AWARE: (on, heavy_ranks, light_ranks, light_live,
    heavy_rounds, light_rounds). Off keeps the LOW interval as is."""
    return (
        bool(envs.SGLANG_TPU_PDI_COST_AWARE.get()),
        envs.SGLANG_TPU_PDI_COST_HEAVY_RANKS.get(),
        envs.SGLANG_TPU_PDI_COST_LIGHT_RANKS.get(),
        envs.SGLANG_TPU_PDI_COST_LIGHT_LIVE.get(),
        envs.SGLANG_TPU_PDI_COST_HEAVY_ROUNDS.get(),
        envs.SGLANG_TPU_PDI_COST_LIGHT_ROUNDS.get(),
    )


def prefill_ranks(batch) -> int | None:
    """DP ranks with prompt rows in this extend pass, from synced counts only.

    A mixed step's plan carries the gathered per-rank prompt rows; a pure extend
    step (no rank verifies) has only prompt rows in the MLP-synced
    global_num_tokens, so a rank without a prompt counts 0. None when no synced
    vector is available (the pass is then not counted)."""
    plan = getattr(batch, "mixed_verify", None)
    if plan is not None:
        # A mixed step's global_num_tokens also holds verify rows: without the
        # plan's prompt rows the pass is not counted (never a false "heavy").
        rows = getattr(plan, "global_prompt_rows", None)
    elif _mixed_verify_enabled():
        # Mixed steps on: a step without a plan is a pure extend (no rank
        # verifies), so global_num_tokens holds prompt rows only (idle ranks 0).
        rows = getattr(batch, "global_num_tokens", None)
    else:
        # Without mixed steps a decoding rank's batch size shares the vector
        # with prompt rows: not attributable, so the pass is not counted.
        return None
    if not rows:
        return None
    return sum(1 for n in rows if n > 0)


def cost_rounds(scheduler, low: int) -> tuple[int, str]:
    """The LOW interval by the expected next-pass cost: HEAVY_ROUNDS after two
    passes with >= HEAVY_RANKS prompt ranks, LIGHT_ROUNDS after two passes with
    <= LIGHT_RANKS while fewer than LIGHT_LIVE decode, else LOW. Inputs are the
    synced prefill-rank history and live count, identical on every DP rank."""
    _, heavy_ranks, light_ranks, light_live, heavy_rounds, light_rounds = (
        cost_settings()
    )
    hist = getattr(scheduler, _RANKS, ())
    live = getattr(scheduler, _LIVE, 0)
    if len(hist) >= 2:
        last2 = hist[-2:]
        if min(last2) >= heavy_ranks and heavy_rounds > 0:
            return heavy_rounds, "heavy"
        if max(last2) <= light_ranks and live < light_live and light_rounds > 0:
            return light_rounds, "light"
    return low, "normal"


def _mixed_verify_enabled() -> bool:
    from sglang.srt.speculative.mixed_verify import mixed_verify_enabled

    try:
        return bool(mixed_verify_enabled())
    except Exception:  # noqa: BLE001 - no runtime context (unit tests): not counted
        return False


def record_live(scheduler, batch) -> None:
    """Remember the global live decoder count (DP-synced) from this step.

    A decode step's MLP-synced global_num_tokens holds each rank's batch size, i.e.
    requests (verify-row expansion happens later, in the worker), so the global count
    is their sum. A mixed step carries the synced per-rank verify counts in
    its plan. A step with no batch on any rank (idle; DP-symmetric after the MLP sync)
    resets the count to 0. Under MLP sync without a gathered vector, keep the last
    count rather than read a local one (ranks must agree).
    """
    if batch is None:
        setattr(scheduler, _LIVE, 0)
        return
    plan = getattr(batch, "mixed_verify", None)
    if plan is not None:  # the plan carries the synced verify counts
        verify = getattr(plan, "global_verify_bs", None)
        if verify:
            setattr(scheduler, _LIVE, int(sum(verify)))
        return
    try:
        is_extend = (
            batch.is_extend_in_batch
            if scheduler.require_mlp_sync
            else batch.forward_mode.is_extend()
        )
    except AttributeError:
        return
    if is_extend:
        return
    g = getattr(batch, "global_num_tokens", None)
    if g:
        setattr(scheduler, _LIVE, int(sum(g)))
    elif not scheduler.require_mlp_sync:
        setattr(scheduler, _LIVE, len(getattr(batch, "reqs", ()) or ()))


def _hysteresis(threshold: int) -> int:
    return min(max(0, envs.SGLANG_TPU_PDI_LIVE_HYSTERESIS.get()), max(0, threshold - 1))


def next_state(scheduler, live: int) -> str:
    """HIGH at live >= THRESHOLD; once HIGH, LOW again only below THRESHOLD - H.

    The inputs are the DP-synced live count and the previous state, both identical
    on every rank (all start LOW), so every rank takes the same state each re-arm.
    """
    threshold = settings()[0]
    hyst = _hysteresis(threshold)
    if getattr(scheduler, _STATE, "low") == "high":
        return "high" if live >= threshold - hyst else "low"
    return "high" if live >= threshold else "low"


def interval_for(scheduler, base: int) -> int:
    """Latch the live count and state for this re-arm; the interval they select."""
    _, high, low = settings()
    live = getattr(scheduler, _LIVE, 0)
    state = next_state(scheduler, live)
    setattr(scheduler, _STATE, state)
    if state == "low" and low and cost_on():
        # SGLANG_TPU_PDI_COST_AWARE: only the LOW interval moves; HIGH, the
        # hysteresis and core's base stay as they are.
        low, _ = cost_rounds(scheduler, low)
    chosen = (high if state == "high" else low) or base
    setattr(scheduler, _LATCH, (live, state, chosen))
    return chosen


def _log_rank() -> bool:
    """True on one worker only: DP rank 0, TP rank 0, PP rank 0."""
    try:
        from sglang.srt.runtime_context import get_parallel

        p = get_parallel()
        for name in ("attn_dp_rank", "tp_rank", "pp_rank"):
            try:
                if (getattr(p, name) or 0) != 0:
                    return False
            except Exception:  # noqa: BLE001 - a field not stamped in this layout
                continue
        return True
    except Exception:  # noqa: BLE001 - logging only
        return True


def count_state(scheduler, state: str, rounds: int) -> None:
    """Per-state re-arms and budgeted decode-only rounds (the countdown armed at each
    re-arm; not rounds executed or wall time); a summary line every
    N re-arms."""
    stats = getattr(scheduler, _STATS, None)
    if stats is None:
        stats = {"high": [0, 0], "low": [0, 0]}
        setattr(scheduler, _STATS, stats)
    stats[state][0] += 1
    stats[state][1] += rounds
    n = stats["high"][0] + stats["low"][0]
    if n % _LOG_EVERY == 0 and _log_rank():
        live, _, interval = getattr(scheduler, _LATCH, (0, state, rounds))
        logger.info(
            "[pdi-live] rearms=%d high=%d low=%d budget_high=%d budget_low=%d "
            "last: live=%d state=%s interval=%d",
            n,
            stats["high"][0],
            stats["low"][0],
            stats["high"][1],
            stats["low"][1],
            live,
            state,
            interval,
        )


def arm(original, scheduler, batch):
    """AROUND Scheduler._arm_prefill_decode_interval."""
    global _logged
    threshold, high, low = settings()
    if threshold <= 0:
        return original(scheduler, batch)
    record_live(scheduler, batch)
    saved = scheduler._prefill_decode_interval_remaining
    scheduler._prefill_decode_interval_remaining = _SENTINEL
    try:
        result = original(scheduler, batch)
    finally:
        armed = scheduler._prefill_decode_interval_remaining
        if armed == _SENTINEL:  # core did not re-arm this step
            scheduler._prefill_decode_interval_remaining = saved
    if armed != _SENTINEL:
        if cost_on():
            ranks = prefill_ranks(batch)
            if ranks is None:
                # An uncounted pass ends the streak: the next decision reads
                # only passes counted after it.
                setattr(scheduler, _RANKS, ())
            else:
                hist = getattr(scheduler, _RANKS, ())
                setattr(scheduler, _RANKS, (*hist[-1:], ranks))
        base = scheduler.prefill_decode_interval
        scheduler._prefill_decode_interval_remaining = interval_for(scheduler, base)
        state = getattr(scheduler, _LATCH)[1]
        count_state(scheduler, state, scheduler._prefill_decode_interval_remaining)
        if not _logged:
            _logged = True
            logger.info(
                "pdi by live engaged: threshold %d, hysteresis %d, high %d, low %d "
                "(base %d), live %d -> interval %d",
                threshold,
                _hysteresis(threshold),
                high,
                low,
                base,
                getattr(scheduler, _LIVE, 0),
                scheduler._prefill_decode_interval_remaining,
            )
            if cost_on():
                logger.info(
                    "pdi cost-aware engaged: %s; counted prompt ranks %s",
                    cost_settings(),
                    getattr(scheduler, _RANKS, ()),
                )
    return result


def hook_specs() -> list[tuple]:
    from sglang.srt.plugins.hook_registry import HookType

    if settings()[0] <= 0:
        return []
    return [
        (
            "sglang.srt.managers.scheduler.Scheduler._arm_prefill_decode_interval",
            arm,
            HookType.AROUND,
        )
    ]
