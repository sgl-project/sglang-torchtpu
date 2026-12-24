# SPDX-License-Identifier: Apache-2.0
"""Priority pull scheduling and telemetry for Raiden pipeline Decode rank 0.

Under a single-in-flight H2D pull cap (``MAX_INFLIGHT_PULLS=1``), FIFO pull
admission lets a multi-part cold request (for example 23–46 parts taking 1–4 s)
head-of-line block single-part warm requests that hold 120k–580k tokens of
prefill HBM and need only ~35 ms to finish. Because prefill releases a room's
HBM only after its last transfer lands, minimizing total prefill HBM
token-seconds held is a single-machine weighted completion time problem
(Smith's rule, WSPT): prioritize rooms with the highest
``p0_held_pages / remaining_pull_cost`` while promoting aged or
deadline-approaching rooms so bulk requests never starve.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Conservative per-transfer duration estimate (seconds) on TPU7x used only for
# computing the aging wait threshold: ~25 ms controller RPC + ~20 ms H2D DMA.
_EST_TRANSFER_SECONDS = 0.045

# Floor on the aging wait threshold (seconds) so small 1-part rooms are never
# starved indefinitely by larger warm rooms while still allowing bursts of
# high-value warm completions to drain first.
_MIN_AGING_WAIT_SECONDS = 0.50

# Promote any room entering the final quarter (capped at 15 s) of its transfer
# deadline so aging guarantees completion well ahead of native timeout.
_DEADLINE_GUARD_FRACTION = 0.25
_DEADLINE_GUARD_MAX_SECONDS = 15.0

# Periodic INFO summary interval in settled rooms on Decode rank 0.
_SUMMARY_LOG_INTERVAL = 200

VALID_PULL_SCHEDULES = ("fifo", "wspt")


@dataclass(frozen=True)
class PullCandidate:
    """One runnable next transfer unit for a Decode pipeline room.

    Args:
        room: Bootstrap room identifier.
        kind: Transfer kind, one of ``"part"``, ``"closing"``, or ``"stage"``.
        index: Part index (for ``"part"``), stage group (for ``"stage"``), or
            ``None`` for ``"closing"``.
        p0_held_pages: Total full-attention KV pages pinned on prefill HBM for
            this room (decode prefix pages + pages being transferred).
        remaining_transfers: Unsettled transfers remaining for this room,
            including this candidate and its closing transfer if not landed.
        remaining_pages: Total unlanded full-attention pages remaining for this
            room across its remaining transfers.
        total_transfers: Total transfer count for this room (early parts + 1
            closing, or total stage groups).
        closing_ready: Whether the room's closing transfer (or full stage set)
            has already been announced by prefill, so draining its remaining
            transfers releases prefill HBM immediately.
        first_ready_at: Monotonic timestamp (seconds) when this room first had
            a runnable transfer ready to dispatch, or ``0.0`` if unset.
        deadline: Monotonic transfer deadline (seconds) for this room.
        twin: Whether this transfer requires a paired side/ring staging slot.
    """

    room: int
    kind: str
    index: int | None
    p0_held_pages: int
    remaining_transfers: int
    remaining_pages: int
    total_transfers: int
    closing_ready: bool
    first_ready_at: float
    deadline: float
    twin: bool = False


def wspt_score(candidate: PullCandidate, *, rpc_equiv_pages: int) -> float:
    """Smith's rule score: prefill HBM pages freed per unit remaining pull cost.

    Each remaining transfer incurs both fixed controller-RPC latency (modeled
    as ``rpc_equiv_pages`` pages of DMA work) and per-page H2D transfer time.
    """
    denom = max(
        1,
        max(1, candidate.remaining_transfers) * max(1, rpc_equiv_pages)
        + max(0, candidate.remaining_pages),
    )
    return max(1, candidate.p0_held_pages) / float(denom)


def is_candidate_aged(
    candidate: PullCandidate,
    *,
    now: float,
    aging_factor: float,
    timeout_s: float,
) -> bool:
    """Whether ``candidate`` must be promoted to the anti-starvation tier."""
    deadline_margin = min(
        _DEADLINE_GUARD_MAX_SECONDS,
        _DEADLINE_GUARD_FRACTION * max(1.0, float(timeout_s)),
    )
    if candidate.deadline > 0.0 and (candidate.deadline - now) <= deadline_margin:
        return True
    if aging_factor <= 0.0 or candidate.first_ready_at <= 0.0:
        return False
    est_pull_s = max(1, candidate.total_transfers) * _EST_TRANSFER_SECONDS
    threshold_s = max(_MIN_AGING_WAIT_SECONDS, aging_factor * est_pull_s)
    return (now - candidate.first_ready_at) >= threshold_s


def select_next_wspt_candidate(
    candidates: Iterable[PullCandidate],
    *,
    now: float,
    rpc_equiv_pages: int,
    aging_factor: float,
    timeout_s: float,
) -> tuple[PullCandidate | None, bool]:
    """Select the next transfer candidate using Smith's rule plus aging.

    Args:
        candidates: Runnable transfer candidates (at most one per room).
        now: Current monotonic timestamp in seconds.
        rpc_equiv_pages: Fixed per-transfer RPC cost in equivalent pages.
        aging_factor: Multiple of estimated room pull duration before aging
            promotion (0 disables wait-based aging; deadline guard stays active).
        timeout_s: Configured Raiden transfer timeout in seconds.

    Returns:
        ``(chosen_candidate, was_aged)`` or ``(None, False)`` when empty.
    """
    items = list(candidates)
    if not items:
        return None, False

    aged = [
        c
        for c in items
        if is_candidate_aged(c, now=now, aging_factor=aging_factor, timeout_s=timeout_s)
    ]
    if aged:
        chosen = min(
            aged,
            key=lambda c: (
                c.deadline if c.deadline > 0.0 else float("inf"),
                c.first_ready_at if c.first_ready_at > 0.0 else float("inf"),
                c.room,
            ),
        )
        return chosen, True

    chosen = max(
        items,
        key=lambda c: (
            1 if c.closing_ready else 0,
            wspt_score(c, rpc_equiv_pages=rpc_equiv_pages),
            -max(1, c.remaining_transfers),
            -(c.first_ready_at if c.first_ready_at > 0.0 else now),
            -c.room,
        ),
    )
    return chosen, False


class PullTelemetry:
    """Lightweight Decode rank-0 pull scheduler metrics and 4-stage latency log."""

    def __init__(self, *, summary_interval: int = _SUMMARY_LOG_INTERVAL):
        self.summary_interval = max(1, int(summary_interval))
        self.dispatches_total = 0
        self.interleaves_after_part = 0
        self.aged_promotions = 0
        self.rooms_completed = 0
        self._last_dispatched_room: int | None = None
        self._last_dispatched_nonfinal_part = False
        self._window_ready_to_dispatch_ms: list[float] = []
        self._window_dispatch_to_land_ms: list[float] = []
        self._window_ready_to_settle_ms: list[float] = []

    def record_dispatch(
        self, room: int, *, is_nonfinal_part: bool, aged: bool = False
    ) -> None:
        self.dispatches_total += 1
        if aged:
            self.aged_promotions += 1
        if (
            self._last_dispatched_nonfinal_part
            and self._last_dispatched_room is not None
            and room != self._last_dispatched_room
        ):
            self.interleaves_after_part += 1
        self._last_dispatched_room = room
        self._last_dispatched_nonfinal_part = is_nonfinal_part

    def record_room_settled(
        self,
        *,
        first_ready_at: float,
        first_dispatch_at: float,
        last_landed_at: float,
        settled_at: float,
    ) -> None:
        self.rooms_completed += 1
        if first_ready_at > 0.0:
            if first_dispatch_at >= first_ready_at:
                self._window_ready_to_dispatch_ms.append(
                    (first_dispatch_at - first_ready_at) * 1000.0
                )
            if first_dispatch_at > 0.0 and last_landed_at >= first_dispatch_at:
                self._window_dispatch_to_land_ms.append(
                    (last_landed_at - first_dispatch_at) * 1000.0
                )
            if settled_at >= first_ready_at:
                self._window_ready_to_settle_ms.append(
                    (settled_at - first_ready_at) * 1000.0
                )
        if self.rooms_completed % self.summary_interval == 0:
            self._log_summary()

    def _log_summary(self) -> None:
        def _stats(vals: list[float]) -> tuple[float, float]:
            if not vals:
                return 0.0, 0.0
            ordered = sorted(vals)
            avg = sum(ordered) / len(ordered)
            p90 = ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))]
            return avg, p90

        r2d_avg, r2d_p90 = _stats(self._window_ready_to_dispatch_ms)
        d2l_avg, d2l_p90 = _stats(self._window_dispatch_to_land_ms)
        r2s_avg, r2s_p90 = _stats(self._window_ready_to_settle_ms)
        logger.info(
            "Raiden pull scheduler summary | rooms=%d dispatches=%d "
            "interleaves_after_part=%d aged_promotions=%d "
            "ready->first_disp=%.1f/%.1fms first_disp->land=%.1f/%.1fms "
            "ready->settle=%.1f/%.1fms (avg/p90)",
            self.rooms_completed,
            self.dispatches_total,
            self.interleaves_after_part,
            self.aged_promotions,
            r2d_avg,
            r2d_p90,
            d2l_avg,
            d2l_p90,
            r2s_avg,
            r2s_p90,
        )
        self._window_ready_to_dispatch_ms.clear()
        self._window_dispatch_to_land_ms.clear()
        self._window_ready_to_settle_ms.clear()
