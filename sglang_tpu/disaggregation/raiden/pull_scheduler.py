# SPDX-License-Identifier: Apache-2.0
"""Priority pull scheduling and telemetry for Raiden pipeline Decode rank 0.

Under a single-in-flight H2D pull cap (``MAX_INFLIGHT_PULLS=1``), FIFO pull
admission lets a multi-part cold request (for example 23–46 parts taking 1–5 s)
head-of-line block single-part warm requests that hold 120k–580k tokens of
prefill HBM and need only ~50 ms to finish. Because prefill releases a room's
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

# Page-scaled per-room uncontended transfer duration model (seconds) on TPU7x
# used for computing the WSPT anti-starvation aging threshold:
#   est_pull_s = total_transfers * _EST_RPC_SECONDS
#                + total_transfer_pages * _EST_DMA_SECONDS_PER_PAGE
# Calibrated against live 1P2D telemetry (106-123 ms per 128-page slice;
# ~75-85 ms per 64-page slice) so multi-part cold rooms never self-age before
# finishing their own uncontended transfers.
_EST_RPC_SECONDS = 0.045  # 45 ms fixed controller RPC + poll-boundary overhead
_EST_DMA_SECONDS_PER_PAGE = 0.000625  # 40 ms per 64 full-attention pages (80 ms / 128p)

# Default floor on the aging wait threshold (seconds) so small 1-part rooms are
# never starved indefinitely by larger warm rooms while still letting bursts of
# high-value warm completions drain without prematurely collapsing WSPT to FIFO.
_DEFAULT_MIN_AGING_WAIT_SECONDS = 1.50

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
            closing, or total stage groups). Constant over room lifetime.
        total_transfer_pages: Total post-prefix full-attention pages transferred
            for this room across all transfers. Constant over room lifetime so
            the aging threshold never shrinks as parts land (0 is valid for
            SWA-only or state-only transfers).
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
    total_transfer_pages: int
    closing_ready: bool
    first_ready_at: float
    deadline: float
    twin: bool = False


def estimate_room_pull_seconds(candidate: PullCandidate) -> float:
    """Estimate uncontended wall-clock transfer duration for a room in seconds.

    Uses constant room-level totals (``total_transfers`` and
    ``total_transfer_pages``) rather than ``remaining_*`` so a room's aging
    threshold stays invariant as transfers progress.

    Args:
        candidate: Runnable transfer candidate for one room.

    Returns:
        Estimated uncontended transfer duration in seconds.
    """
    if candidate.total_transfer_pages < 0:
        raise ValueError(
            "PullCandidate.total_transfer_pages must be non-negative, "
            f"got {candidate.total_transfer_pages}"
        )
    return (
        max(1, candidate.total_transfers) * _EST_RPC_SECONDS
        + candidate.total_transfer_pages * _EST_DMA_SECONDS_PER_PAGE
    )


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
    min_aging_wait_s: float = _DEFAULT_MIN_AGING_WAIT_SECONDS,
) -> bool:
    """Whether ``candidate`` must be promoted to the anti-starvation tier.

    Args:
        candidate: Runnable transfer candidate for one room.
        now: Current monotonic timestamp in seconds.
        aging_factor: Multiple of ``estimate_room_pull_seconds(candidate)``
            before wait-based aging promotes the room (0 disables wait-based
            aging while keeping the deadline guard active).
        timeout_s: Configured Raiden transfer timeout in seconds.
        min_aging_wait_s: Minimum wait floor in seconds before wait-based aging
            can trigger.

    Returns:
        True when ``candidate`` is inside the deadline guard or has waited at
        least ``max(min_aging_wait_s, aging_factor * est_pull_s)`` since
        ``first_ready_at``.
    """
    deadline_margin = min(
        _DEADLINE_GUARD_MAX_SECONDS,
        _DEADLINE_GUARD_FRACTION * max(1.0, float(timeout_s)),
    )
    if candidate.deadline > 0.0 and (candidate.deadline - now) <= deadline_margin:
        return True
    if aging_factor <= 0.0 or candidate.first_ready_at <= 0.0:
        return False
    est_pull_s = estimate_room_pull_seconds(candidate)
    threshold_s = max(max(0.0, float(min_aging_wait_s)), aging_factor * est_pull_s)
    return (now - candidate.first_ready_at) >= threshold_s


def select_next_wspt_candidate(
    candidates: Iterable[PullCandidate],
    *,
    now: float,
    rpc_equiv_pages: int,
    aging_factor: float,
    timeout_s: float,
    min_aging_wait_s: float = _DEFAULT_MIN_AGING_WAIT_SECONDS,
) -> tuple[PullCandidate | None, bool]:
    """Select the next transfer candidate using Smith's rule plus aging.

    Args:
        candidates: Runnable transfer candidates (at most one per room).
        now: Current monotonic timestamp in seconds.
        rpc_equiv_pages: Fixed per-transfer RPC cost in equivalent pages.
        aging_factor: Multiple of estimated room pull duration before aging
            promotion (0 disables wait-based aging; deadline guard stays active).
        timeout_s: Configured Raiden transfer timeout in seconds.
        min_aging_wait_s: Minimum wait floor in seconds before wait-based aging
            can trigger.

    Returns:
        ``(chosen_candidate, was_aged)`` or ``(None, False)`` when empty.
    """
    items = list(candidates)
    if not items:
        return None, False

    aged = [
        c
        for c in items
        if is_candidate_aged(
            c,
            now=now,
            aging_factor=aging_factor,
            timeout_s=timeout_s,
            min_aging_wait_s=min_aging_wait_s,
        )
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
        self._window_dispatches = 0
        self._window_aged = 0
        self._window_max_concurrent_multipart = 0
        self._last_dispatched_room: int | None = None
        self._last_dispatched_nonfinal_part = False
        self._window_ready_to_dispatch_ms: list[float] = []
        self._window_dispatch_to_land_ms: list[float] = []
        self._window_ready_to_settle_ms: list[float] = []

    def record_dispatch(
        self,
        room: int,
        *,
        is_nonfinal_part: bool,
        aged: bool = False,
        concurrent_multipart: int = 0,
    ) -> None:
        self.dispatches_total += 1
        self._window_dispatches += 1
        if aged:
            self.aged_promotions += 1
            self._window_aged += 1
        if concurrent_multipart > self._window_max_concurrent_multipart:
            self._window_max_concurrent_multipart = concurrent_multipart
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
        aged_ratio_pct = (
            100.0 * self._window_aged / self._window_dispatches
            if self._window_dispatches > 0
            else 0.0
        )
        logger.info(
            "Raiden pull scheduler summary | rooms=%d dispatches=%d "
            "interleaves_after_part=%d aged_promotions=%d aged_ratio=%.1f%% "
            "max_concurrent_multipart=%d "
            "ready->first_disp=%.1f/%.1fms first_disp->land=%.1f/%.1fms "
            "ready->settle=%.1f/%.1fms (avg/p90)",
            self.rooms_completed,
            self.dispatches_total,
            self.interleaves_after_part,
            self.aged_promotions,
            aged_ratio_pct,
            self._window_max_concurrent_multipart,
            r2d_avg,
            r2d_p90,
            d2l_avg,
            d2l_p90,
            r2s_avg,
            r2s_p90,
        )
        self._window_dispatches = 0
        self._window_aged = 0
        self._window_max_concurrent_multipart = 0
        self._window_ready_to_dispatch_ms.clear()
        self._window_dispatch_to_land_ms.clear()
        self._window_ready_to_settle_ms.clear()
