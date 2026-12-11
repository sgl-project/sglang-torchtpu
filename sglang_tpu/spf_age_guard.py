# SPDX-License-Identifier: Apache-2.0
"""Age promotion for shortest-prefill-first (SGLANG_TPU_SPF_AGE_GUARD_S).

Shortest-prefill-first with aging 0 orders the waiting prompts by uncached
tokens only, so a long prompt can wait as long as shorter ones keep arriving:
nothing bounds its wait by construction. This is a safety guard, not a tuning lever: after
core's priority pass, every waiting request that has waited at least the guard
moves to the front of the queue, oldest first; the others keep core's order.

What it guarantees: an aged request is the first one admission tries. An aged
head that needs more than one chunk (or is no shorter than the resumed one)
ends core's SPF hold-back scan, so nothing is reserved for the shorter requests
behind it and the resumed chunk runs at its full budget; a short aged head that
fits is reserved for like any other. Known limitation: under
SGLANG_TPU_SPF_HOLDBACK_FIX an aged request the back-off has left out is not
reserved for, and can still end the admission pass as a misfit; the scan then
reserves for the shorter requests behind it until the back-off's cooldown
(e.g. a giant that was left out while a cached prefix made it short, then lost
the prefix to eviction).

It is promotion with conditional progress, not a hard
wall-clock bound: the request still waits for the current chunked request to
finish (a misfit beside it ends the admission pass), for any older aged
requests, and for request slots / KV memory; then its own prefill: about the
guard plus the holder's remainder plus its own prefill.

Ranks that share or replicate one waiting queue (attention TP or CP > 1, or
pipeline stages) would each judge the deadline on their own clock and could
order differently, so the guard only activates with attention TP = CP = 1 and
PP = 1 (independent per-rank queues, as DP attention runs them). Pass-through
when the env is 0, the policy is not shortest-prefill-first, or SGLANG_TPU_SRPT_PREFILL is on (own age guard).

Giant prompts (SGLANG_TPU_SPF_AGE_GUARD_BIG_S > 0): a request with at least
SGLANG_TPU_SPF_AGE_GUARD_BIG_TOKENS uncached tokens (core's shortest-prefill
work) is promoted already after BIG_S seconds. Such a prompt waits behind
every shorter one and then still pays a long prefill of its own, so the general deadline
alone leaves its TTFT at about guard + own prefill. Promoted requests of
either kind stay oldest first, so a giant never overtakes a request that
crossed the general deadline earlier. Two giants promoted on one rank still
run one after the other: the second one's TTFT is about BIG_S + any holder's
remainder + both prefills, plus any request that crossed the general deadline
in between (it is older and goes first).

The big deadline acts only on passes with no chunked request on the rank. A
giant cannot start before that request finishes anyway, and a promoted giant
beside it is a misfit at the head of the queue: it ends the admission pass and
the hold-back scan, so no shorter prompt is admitted beside the chunked request
(head-of-line blocking). Gated, the giant
keeps its SPF place while a chunked request runs. A chunked request whose
remainder fits one chunk budget may finish in this very pass, so it does not
gate: the giant is promoted and takes the slot it frees, ahead of any younger
request. Cost: the shorter prompts now admitted beside the chunked request take
part of its budget (core's hold-back), so it finishes somewhat later and the
giant starts that much later than ungated. The general deadline is not gated.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from typing import Callable, List, Optional, Sequence, Tuple

from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

_LOG_EVERY_S = 30.0
# Distinct big-promoted rids remembered for the big_requests counter (bounded:
# a rid forgotten after this many newer ones would count again).
_MAX_BIG_COUNTED = 4096
# Attribute on SchedulePolicy pointing back at its Scheduler (attach_scheduler),
# read for the chunked request.
_SCHED = "_spf_age_guard_scheduler"


def promote_aged(
    order: Sequence,
    now: float,
    guard: float,
    big_guard: float = 0.0,
    big_tokens: int = 0,
    work: Optional[Callable[[object], int]] = None,
) -> Tuple[List, int, float, List]:
    """``order`` with every request waited >= ``guard`` seconds moved to the
    front, oldest first, the rest in their order. With ``big_guard`` > 0, a
    request whose ``work(req)`` (uncached tokens) is >= ``big_tokens`` is
    promoted once it waited >= ``big_guard``. Returns (order, number promoted,
    longest wait, rids promoted only by the big-prompt deadline). A request
    with no queue-entry time is never aged."""
    big_on = big_guard > 0 and big_tokens > 0 and work is not None
    aged = []
    rest = []
    longest = 0.0
    big_only = []
    for req in order:
        entered = req.time_stats.wait_queue_entry_time
        wait = now - entered if entered else 0.0
        longest = max(longest, wait)
        if not entered:
            rest.append(req)
        elif wait >= guard:
            aged.append(req)
        elif big_on and wait >= big_guard and work(req) >= big_tokens:
            aged.append(req)
            big_only.append(req.rid)
        else:
            rest.append(req)
    if not aged:
        return list(order), 0, longest, []
    aged.sort(key=lambda r: (r.time_stats.wait_queue_entry_time, r.rid))
    return aged + rest, len(aged), longest, big_only


class _Stats:
    passes = 0
    promoting_passes = 0
    promoted = 0
    big_promoted = 0
    big_held_passes = 0
    big_requests = 0
    big_counted: OrderedDict = OrderedDict()
    longest_wait_s = 0.0
    last_log = 0.0

    @classmethod
    def reset(cls) -> None:
        global _refused, _big_misconfig_warned
        cls.passes = cls.promoting_passes = cls.promoted = cls.big_promoted = 0
        cls.big_requests = 0
        cls.big_held_passes = 0
        cls.big_counted = OrderedDict()
        cls.longest_wait_s = cls.last_log = 0.0
        _refused = False
        _big_misconfig_warned = False


_refused = False
_big_misconfig_warned = False


def _warn_big_misconfig(guard: float, big_guard: float) -> None:
    """One warning when BIG_S is set but can never act (guard off, or BIG_S at
    or past the general guard)."""
    global _big_misconfig_warned
    if _big_misconfig_warned or big_guard <= 0 or (0 < guard and big_guard < guard):
        return
    _big_misconfig_warned = True
    logger.warning(
        "SGLANG_TPU_SPF_AGE_GUARD_BIG_S=%.0f has no effect: it needs "
        "SGLANG_TPU_SPF_AGE_GUARD_S > 0 and larger than it (guard_s=%.0f)",
        big_guard,
        guard,
    )


def _per_rank_queue() -> bool:
    """True when every scheduler owns its waiting queue (no rank shares it)."""
    from sglang.srt.runtime_context import get_parallel

    par = get_parallel()
    return par.attn_tp_size == 1 and par.attn_cp_size == 1 and par.pp_size == 1


def _is_spf(policy) -> bool:
    from sglang.srt.managers.schedule_policy import CacheAwarePolicy

    return policy.policy == CacheAwarePolicy.SHORTEST_PREFILL_FIRST


def _has_chunked_req(policy) -> bool:
    """True when the policy's scheduler has a chunked (partially prefilled)
    request that cannot finish in this pass: its remaining prompt is more than
    one chunk budget (chunked_prefill_size; the pass's own budget is at most
    that, so a remainder within it may finish now and must not gate). A policy
    no scheduler attached to (tests) has none."""
    scheduler = getattr(policy, _SCHED, None)
    req = getattr(scheduler, "chunked_req", None) if scheduler is not None else None
    if req is None:
        return False
    budget = getattr(scheduler, "chunked_prefill_size", None)
    if not budget or budget <= 0:
        return True
    fill = getattr(req, "full_untruncated_fill_ids", None)
    total = len(fill) if fill else len(req.origin_input_ids) + len(req.output_ids)
    return total - req.prefix_len > budget


def attach_scheduler(original, scheduler, *args, **kwargs):
    """AROUND Scheduler.init_schedule_policy: let the guard read the chunked
    request from the policy."""
    result = original(scheduler, *args, **kwargs)
    policy = getattr(scheduler, "policy", None)
    if policy is not None:
        setattr(policy, _SCHED, scheduler)
    return result


def guard_priority(original, policy, *args, **kwargs):
    """AROUND SchedulePolicy.calc_priority."""
    order = original(policy, *args, **kwargs)
    guard = envs.SGLANG_TPU_SPF_AGE_GUARD_S.get()
    big_s = big_guard = envs.SGLANG_TPU_SPF_AGE_GUARD_BIG_S.get()
    _warn_big_misconfig(guard, big_guard)
    if guard <= 0 or envs.SGLANG_TPU_SRPT_PREFILL.get() or not _is_spf(policy):
        return order
    if not _per_rank_queue():
        global _refused
        if not _refused:
            _refused = True
            logger.warning(
                "SGLANG_TPU_SPF_AGE_GUARD_S ignored: ranks share a waiting queue "
                "(attention TP or CP > 1, or PP > 1) and would judge the deadline apart"
            )
        return order
    now = time.perf_counter()
    big_tokens = envs.SGLANG_TPU_SPF_AGE_GUARD_BIG_TOKENS.get()
    if big_guard > 0 and _has_chunked_req(policy):
        # No-holder gate (module docstring). Counted only when a request is in
        # the big window (waited BIG_S but not the general guard), size unchecked.
        if big_guard < guard and any(
            big_guard <= now - r.time_stats.wait_queue_entry_time < guard
            for r in order
            if r.time_stats.wait_queue_entry_time
        ):
            _Stats.big_held_passes += 1
        big_guard = 0.0
    new_order, promoted, longest, big_only = promote_aged(
        order,
        now,
        guard,
        big_guard=big_guard,
        big_tokens=big_tokens,
        work=policy._shortest_prefill_work if big_guard > 0 else None,
    )
    _Stats.passes += 1
    _Stats.longest_wait_s = max(_Stats.longest_wait_s, longest)
    if promoted:
        _Stats.promoting_passes += 1
        _Stats.promoted += promoted
        _Stats.big_promoted += len(big_only)
    # Distinct requests ever promoted by the big deadline (a rid counts once, even
    # if its uncached size or a retraction takes it out of the set and back).
    for rid in big_only:
        if rid in _Stats.big_counted:
            _Stats.big_counted.move_to_end(rid)
            continue
        _Stats.big_counted[rid] = None
        if len(_Stats.big_counted) > _MAX_BIG_COUNTED:
            _Stats.big_counted.popitem(last=False)
        _Stats.big_requests += 1
    if now - _Stats.last_log >= _LOG_EVERY_S:
        _Stats.last_log = now
        logger.info(
            "[spf_age_guard] guard_s=%.0f big_s=%.0f big_tokens=%d passes=%d "
            "promoting_passes=%d promoted=%d big_promoted=%d big_requests=%d "
            "big_held_passes=%d longest_wait_s=%.1f",
            guard,
            big_s,
            big_tokens,
            _Stats.passes,
            _Stats.promoting_passes,
            _Stats.promoted,
            _Stats.big_promoted,
            _Stats.big_requests,
            _Stats.big_held_passes,
            _Stats.longest_wait_s,
        )
    return new_order
