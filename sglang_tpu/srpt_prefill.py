# SPDX-License-Identifier: Apache-2.0
"""Shortest-remaining-first prefill (SGLANG_TPU_SRPT_PREFILL): the per-pass plan.

Core's shortest-prefill-first orders the waiting prompts by uncached tokens, but
a chunked prompt, once started, keeps the rank's chunk slot until it finishes:
core can only shorten its chunk to make room for shorter prompts that fit
whole. At high concurrency one long prompt then holds every shorter prompt that
does not fit beside it behind its whole prefill.

Each pass this orders every pending prompt on the rank, the chunked one
included, by uncached tokens left (ties by arrival), and:
  * admits shorter prompts that fit whole first; the chunked request takes what
    is left, at least a page (the holder is shortened), or nothing once prefill_max_requests is
    reached;
  * when the shortest prompt that does not fit whole is shorter than
    SGLANG_TPU_SRPT_PREFILL_DISPLACE_MAX_FRAC of the chunked request's remaining
    tokens, it takes the
    chunk slot, and the chunked request returns to the waiting queue with its
    computed prefix locked in the tree (the holder is displaced;
    Scheduler.requeue_partial_prefill);
    a returned request that still does not fit beside the next chunked request
    is passed over, not a stop;
  * a partially prefilled request that made no progress GUARD_PASSES passes in a
    row, or was held out DISPLACE_CAP_S seconds in total, runs first; a holder
    that is overdue keeps its slot. Optionally (AGE_GUARD_S) the oldest waiting
    request past that age runs first.
A chunked request is only returned when no launched step still carries it
(Req.inflight_steps == 0); otherwise it runs no chunk this pass and is returned
on the next (RELEASE_MODE "two_pass" always waits one pass).
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Dict, List, Optional, Sequence, Set

from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

RELEASE_MODES = ("auto", "two_pass")


def enabled() -> bool:
    return envs.SGLANG_TPU_SRPT_PREFILL.get()


@dataclasses.dataclass(frozen=True)
class Config:
    displace_max_frac: float
    guard_passes: int
    displace_cap_s: float
    age_guard_s: float
    retain_max_tokens: int
    release_mode: str
    aged_key_tau_s: float = 0.0

    @classmethod
    def from_env(cls) -> Config:
        mode = envs.SGLANG_TPU_SRPT_PREFILL_RELEASE_MODE.get()
        if mode not in RELEASE_MODES:
            raise ValueError(
                f"SGLANG_TPU_SRPT_PREFILL_RELEASE_MODE={mode!r}: expected one of "
                f"{RELEASE_MODES}"
            )
        return cls(
            displace_max_frac=envs.SGLANG_TPU_SRPT_PREFILL_DISPLACE_MAX_FRAC.get(),
            guard_passes=envs.SGLANG_TPU_SRPT_PREFILL_GUARD_PASSES.get(),
            displace_cap_s=envs.SGLANG_TPU_SRPT_PREFILL_DISPLACE_CAP_S.get(),
            age_guard_s=envs.SGLANG_TPU_SRPT_PREFILL_AGE_GUARD_S.get(),
            retain_max_tokens=envs.SGLANG_TPU_SRPT_PREFILL_RETAIN_MAX_TOKENS.get(),
            release_mode=mode,
            aged_key_tau_s=envs.SGLANG_TPU_SRPT_PREFILL_AGED_KEY_TAU_S.get(),
        )


@dataclasses.dataclass
class Item:
    """One pending prompt as the plan sees it.

    ``rem``: uncached tokens left; ``charge``: prefill budget admission bills it
    whole (page-ceiled, or raw plus encoder replay rows); ``replay``: replay rows
    a chunk of it pays; ``released``: a partially prefilled request back in the
    waiting queue."""

    rid: str
    rem: int
    charge: int
    arrival: float
    replay: int = 0
    released: bool = False


@dataclasses.dataclass
class Plan:
    order: List[str]  # waiting rids in admission order
    holder_limit: Optional[int] = None  # None: the whole budget; 0: parked
    release_holder: bool = False  # return the holder to the queue
    skip_on_misfit: Set[str] = dataclasses.field(default_factory=set)
    holder_shortened: bool = False  # the holder got less than it wanted
    holder_displaced: bool = False  # a shorter misfit displaces the holder
    overdue: Optional[str] = None  # rid served first by a guard
    aged_reorder: bool = False  # the aged key changed the order vs plain remaining work


def _floor_page(tokens: int, page: int) -> int:
    return max(0, tokens) // page * page


def order_key(item: Item, *, now: float = 0.0, aged_tau_s: float = 0.0) -> tuple:
    """The order of pending prompts: remaining work, aged when aged_tau_s > 0 (a
    request that has waited aged_tau_s counts half its tokens), ties by arrival."""
    rem = item.rem
    if aged_tau_s > 0:
        rem = rem / (1.0 + max(0.0, now - item.arrival) / aged_tau_s)
    return (rem, item.arrival, item.rid)


def plan_pass(
    holder: Optional[Item],
    waiters: Sequence[Item],
    *,
    budget: int,
    page: int,
    pmr: Optional[int],
    displace_max_frac: float,
    overdue: Optional[Item] = None,
    allow_page_park: bool = True,
    now: float = 0.0,
    aged_tau_s: float = 0.0,
    grid: Optional[int] = None,
) -> Plan:
    """The admission plan of one prefill pass: waiting prompts in order of
    remaining work (order_key); the holder takes what the shorter whole-fit
    prompts leave, at least a page while it may keep one; the shortest misfit
    displaces the holder when its remaining work is below ``displace_max_frac``
    of the holder's.

    ``overdue`` is the request a guard serves first (the holder itself keeps the
    slot with the whole budget; any other displaces the holder). The returned
    plan says what to release; whether the release can happen this pass is the
    caller's (Req.inflight_steps, the retain bound). ``allow_page_park``
    False: no prompt may take the holder's page (the last such park admitted
    nobody, e.g. for memory), so the holder advances. ``grid``: the holder's cut
    grid (sglang_tpu.chunk_grid.reserve_grid), a divisor of the page; None: the
    page. The page hold-back and park checks assume a cut no coarser than the
    page."""
    pmr = pmr or 10**9
    cut = page if grid is None else grid
    if cut <= 0 or page % cut:
        raise ValueError(
            f"SRPT holder grid {cut} must be a positive divisor of page {page}"
        )

    def key(item: Item) -> float:
        return order_key(item, now=now, aged_tau_s=aged_tau_s)[0]

    order_items = sorted(
        waiters, key=lambda w: order_key(w, now=now, aged_tau_s=aged_tau_s)
    )
    plan = Plan(order=[w.rid for w in order_items])
    plan.skip_on_misfit = {w.rid for w in waiters if w.released}
    if overdue is not None and holder is not None and overdue.rid == holder.rid:
        # An overdue holder keeps its slot and the whole budget.
        plan.overdue = overdue.rid
        plan.holder_limit = None
        return plan
    if aged_tau_s > 0:
        # Whether the aged key changes the order, the holder's turn included
        # (ties go to the holder, as its turn comes at key(w) >= key(holder)).
        def rank(x: Item, aged: bool) -> tuple:
            first = 0 if holder is not None and x.rid == holder.rid else 1
            k = order_key(x, now=now, aged_tau_s=aged_tau_s)[0] if aged else x.rem
            return (k, first, x.arrival, x.rid)

        everyone = ([holder] if holder is not None else []) + list(waiters)
        aged_ids = [x.rid for x in sorted(everyone, key=lambda x: rank(x, True))]
        plain_ids = [x.rid for x in sorted(everyone, key=lambda x: rank(x, False))]
        plan.aged_reorder = aged_ids != plain_ids
    if overdue is not None:
        plan.overdue = overdue.rid
        plan.order = [overdue.rid] + [r for r in plan.order if r != overdue.rid]
        if holder is None:
            return plan
        if overdue.charge <= budget:
            # It fits whole beside a shortened (or parked) holder: no release.
            # The holder runs first and takes a request slot: park it when the
            # pass has fewer than two.
            rest = _floor_page(budget - overdue.charge, cut)
            plan.holder_limit = rest if rest >= page and pmr >= 2 else 0
            plan.holder_shortened = True
        else:
            plan.release_holder = True
            plan.holder_limit = 0
        return plan
    if holder is None:
        return plan

    used = 0
    nreq = 0
    holder_done = False
    # minpage: the holder's page is held back before shorter prompts spend the
    # budget, so it advances unless a shorter prompt needs the whole budget or
    # prefill_max_requests is reached.
    hold = page
    passed_over: List[str] = []
    i = 0
    while i < len(order_items) and nreq < pmr:
        w = order_items[i]
        if not holder_done and key(w) >= key(holder):
            # The holder's turn: everything the shorter prompts left.
            plan.holder_limit = _floor_page(budget - used, cut) if used else None
            plan.holder_shortened = bool(used) and plan.holder_limit < min(
                holder.rem, budget
            )
            used += min(plan.holder_limit or budget, holder.rem)
            nreq += 1
            holder_done = True
            continue
        room = budget - used - (0 if holder_done else hold)
        if w.charge <= room:
            used += w.charge
            nreq += 1
            i += 1
            continue
        if allow_page_park and not holder_done and used + w.charge <= budget:
            # It fits whole only with the holder's page: the holder sits this
            # pass out (shortened down to 0), no release.
            plan.holder_limit = 0
            plan.holder_shortened = True
            holder_done = True
            used += w.charge
            nreq += 1
            i += 1
            continue
        if w.released:
            passed_over.append(w.rid)
            i += 1  # requeued partial: passed over, not a stop
            continue
        if (
            not holder_done
            and w.rem < displace_max_frac * holder.rem
            and budget - used - w.replay >= page
        ):
            plan.holder_displaced = True
            plan.release_holder = True
            plan.holder_limit = 0
            if aged_tau_s > 0 and passed_over:
                # A requeued partial passed over only because the holder held
                # the slot must not take the slot freed for this prompt: it
                # goes after it. (An aged key can rank a long partial first.)
                skip = set(passed_over)
                head = [x.rid for x in order_items[:i] if x.rid not in skip]
                tail = [x.rid for x in order_items[i + 1 :]]
                plan.order = head + [w.rid] + passed_over + tail
        break
    if not holder_done and not plan.release_holder:
        if nreq >= pmr:
            plan.holder_limit = 0
            plan.holder_shortened = True
        elif used:
            plan.holder_limit = _floor_page(budget - used, cut)
            plan.holder_shortened = plan.holder_limit < min(holder.rem, budget)
    if plan.holder_limit is not None and plan.holder_limit >= holder.rem:
        plan.holder_limit = None  # it finishes: no cut
    return plan


def select_overdue(
    holder: Optional[Item],
    partials: Sequence[Item],
    waiters: Sequence[Item],
    *,
    streak: Dict[str, int],
    displaced_s: Dict[str, float],
    now: float,
    cfg: Config,
) -> Optional[Item]:
    """The request a guard serves first, as the replay picks it.

    Partials (the holder and requeued ones) past the displacement cap come
    first, else those past the zero-progress streak; among them the longest
    streak, then the oldest. A holder in that set keeps the slot. Only when no
    partial is overdue does the age guard pick the oldest other waiter."""
    starved: List[Item] = []
    if cfg.displace_cap_s > 0:
        starved = [
            p for p in partials if displaced_s.get(p.rid, 0.0) >= cfg.displace_cap_s
        ]
    if not starved and cfg.guard_passes > 0:
        starved = [p for p in partials if streak.get(p.rid, 0) >= cfg.guard_passes]
    if starved:
        if holder is not None and any(p.rid == holder.rid for p in starved):
            return holder
        return max(starved, key=lambda p: (streak.get(p.rid, 0), -p.arrival, p.rid))
    if cfg.age_guard_s > 0:
        aged = [
            w
            for w in waiters
            if (holder is None or w.rid != holder.rid)
            and now - w.arrival >= cfg.age_guard_s
        ]
        if aged:
            return min(aged, key=lambda w: (w.arrival, w.rid))
    return None


@dataclasses.dataclass
class RankState:
    """Per-scheduler SRPT state: guard accounting keyed by rid (it follows a
    request across release and requeue) and engagement counters."""

    cfg: Config
    streak: Dict[str, int] = dataclasses.field(default_factory=dict)
    displaced_s: Dict[str, float] = dataclasses.field(default_factory=dict)
    last_seen: Dict[str, float] = dataclasses.field(default_factory=dict)
    released: Set[str] = dataclasses.field(default_factory=set)
    pending_release: Optional[str] = None
    park_wasted: bool = False  # the last shortening park admitted nobody
    last_log_s: float = 0.0  # perf_counter of the last counter line
    plan: Optional[Plan] = None
    plan_holder: Optional[str] = None
    counters: Dict[str, int] = dataclasses.field(
        default_factory=lambda: dict(
            passes=0,
            holder_shortened=0,
            holder_displaced=0,
            release=0,
            park_for_release=0,
            guard=0,
            aged=0,
            retain_bound=0,
            not_releasable=0,
            resumed=0,
            resume_shortfall=0,
            resume_shortfall_tokens=0,
            aged_reorder=0,
        )
    )

    def note_progress(
        self, partial_rids: Sequence[str], progressed: Set[str], now: float
    ) -> None:
        """Update the zero-progress streak and the displaced seconds of every
        partially prefilled request after a pass."""
        live = set(partial_rids)
        for rid in partial_rids:
            if rid in progressed:
                self.streak[rid] = 0
            else:
                self.streak[rid] = self.streak.get(rid, 0) + 1
                self.displaced_s[rid] = self.displaced_s.get(rid, 0.0) + (
                    now - self.last_seen.get(rid, now)
                )
            self.last_seen[rid] = now
        for d in (self.streak, self.displaced_s, self.last_seen):
            for rid in [r for r in d if r not in live]:
                del d[rid]
        self.released &= live
