# SPDX-License-Identifier: Apache-2.0
"""Lockstep and coordinated failure handling for the DeepSeek-V4.1 Engram split.

The split (SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT) runs a target step as program A,
then program B, with the cut layer's rows staged from the host while A runs
(engram_split_staging). Under attention DP every rank must run the same
programs: a rank that skipped B while its peers entered B's collectives would
hang them all. So a staging failure on one rank must never change which
programs any rank runs. ``SplitStepGuard`` makes that so:

1. ``rows(ticket, ...)`` is called on every rank, every split step, between
   A's dispatch and B's. It never raises for a staging failure: a failed
   ``Ticket.rows()`` (an error, a quarantined slot, a passed deadline) is
   aborted, and the rank binds the bucket's *null rows* instead (zero payload,
   invalid scales: the rows padding and -1 ids already produce), so B runs on
   every rank. The step's requests on that rank are *poisoned*: their outputs
   from this step were computed from missing rows and must not be committed.
2. The rank's failure travels to its peers in the next step's existing DP
   MLP-sync payload (``local_flag()``); there is no new collective.
   ``on_sync(flags, step)`` is called on every rank with the same flags and
   decides identically on every rank: a transient failure continues; a rank
   that failed ``persistent_after`` consecutive steps stops the whole server at
   that sync's step boundary (``SyncDecision.shutdown``), on every rank at once.
3. ``take_poisoned()`` hands the scheduler, before it processes the step's
   outputs, what to do with each poisoned request: ``"requeue"`` (retract and
   requeue: its first poisoning) or ``"abort"`` (a second poisoning in its
   lifetime: finish it with an error). The caller must drop the poisoned
   step's tokens for those requests (no token from missing rows) and keep the
   tokens already streamed consistent.

Every event is logged on the ``site=engram_split_cut`` line as a bare word
(``poisoned`` / ``requeued`` / ``aborted`` / ``shutdown``) and counted in
``stats``, so a clean run shows 0 for each.

Failure policy: transient -> requeue; a request's second
poisoning -> abort; persistent -> coordinated shutdown at one step boundary.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


def _log(level: int, msg: str, *args) -> None:
    """A diagnostic line that cannot break the step: a failing log handler is
    contained, so failure bookkeeping and the null-row tail always proceed."""
    try:
        logger.log(level, msg, *args)
    except Exception:  # noqa: BLE001 - diagnostics must not change control flow
        pass


# local_flag() bits, carried in the MLP-sync payload.
FLAG_FAILED = 1  # at least one failed split step since this rank's last sync
FLAG_PERSISTENT = 2  # this rank reached ``persistent_after`` consecutive failures

REQUEUE = "requeue"
ABORT = "abort"

# The step whose staging failed on this process (rank), handed from the split
# program's call() to the scheduler's run_batch hook in the same step. One
# scheduler thread per rank runs both, in order.
_STEP_FAILURE: list[str | None] = [None]


# This process's guard (one target compile policy per rank), for the scheduler hook.
_ACTIVE: list[SplitStepGuard | None] = [None]


def register(guard: SplitStepGuard) -> None:
    _ACTIVE[0] = guard


def active() -> SplitStepGuard | None:
    return _ACTIVE[0]


def note_step_failure(reason: str) -> None:
    _STEP_FAILURE[0] = reason


def take_step_failure() -> str | None:
    """The reason the step just launched by this process failed staging, or
    None; cleared."""
    reason, _STEP_FAILURE[0] = _STEP_FAILURE[0], None
    return reason


@dataclass(frozen=True)
class SyncDecision:
    """``on_sync``'s outcome, identical on every rank for the same flags."""

    shutdown: bool = False
    at_step: int | None = None
    reason: str | None = None


@dataclass
class GuardStats:
    steps: int = 0
    failed_steps: int = 0
    poisoned: int = 0
    requeued: int = 0
    aborted: int = 0
    peer_failures_seen: int = 0
    shutdown: int = 0

    def summary(self) -> str:
        return (
            f"steps={self.steps} failed_steps={self.failed_steps} "
            f"poisoned={self.poisoned} requeued={self.requeued} "
            f"aborted={self.aborted} peer_failures_seen={self.peer_failures_seen} "
            f"shutdown={self.shutdown}"
        )


class SplitStepGuard:
    """One rank's split-step guard (see the module docstring).

    ``null_rows(padded_tokens)``: the bucket's device rows with zero payload and
    invalid scales (preallocated at warmup, never written while serving).
    ``persistent_after``: consecutive failing split steps on one rank that make
    the failure persistent (coordinated shutdown). ``deadline_s``: passed to
    ``Ticket.rows`` (None: unbounded)."""

    def __init__(
        self,
        *,
        null_rows: Callable[[int], Any],
        persistent_after: int = 3,
        deadline_s: float | None = None,
    ) -> None:
        if persistent_after < 1:
            raise ValueError("persistent_after must be >= 1")
        self._null_rows = null_rows
        self.persistent_after = persistent_after
        self.deadline_s = deadline_s
        self.stats = GuardStats()
        self._consecutive = 0
        # A token bucket lost every staging slot (BucketExhaustedError): it can
        # never stage again, so the failure is persistent whatever succeeds after.
        self._exhausted: str | None = None
        self._failed_since_sync = False
        # rid -> poisonings in the request's lifetime (dropped by forget()).
        self._lifetime: dict[str, int] = {}
        self._pending: dict[str, str] = {}
        self._shutdown: SyncDecision | None = None

    # -- per step, every rank -------------------------------------------------

    def rows(
        self,
        ticket,
        *,
        step: int,
        padded_tokens: int,
        rids: Sequence[str] = (),
        graph: str = "",
    ) -> tuple[Any, bool]:
        """This step's rows for program B and whether they are real: the
        ticket's rows, or (on any staging failure) the null rows with the step's
        requests poisoned. Interrupts (KeyboardInterrupt, SystemExit) are
        re-raised after the ticket is aborted: they stop the process anyway."""
        self.stats.steps += 1
        try:
            rows = (
                ticket.rows()
                if self.deadline_s is None
                else ticket.rows(deadline_s=self.deadline_s)
            )
        except Exception as error:  # noqa: BLE001 - any staging failure is handled here
            self._abort_quietly(ticket)
            if self._ticket_bucket_exhausted(ticket):
                # This failure quarantined the bucket's last usable slot.
                self._mark_exhausted(step=step, padded_tokens=padded_tokens)
            self._fail(error, step=step, rids=rids, graph=graph)
            return self._null_rows(padded_tokens), False
        except BaseException:
            self._abort_quietly(ticket)
            raise
        self._consecutive = 0
        return rows, True

    def failed(
        self,
        error: BaseException,
        *,
        step: int,
        padded_tokens: int,
        rids: Sequence[str] = (),
        graph: str = "",
    ) -> Any:
        """A staging failure before a ticket existed (``SplitStaging.begin``
        raised, e.g. both slots of the bucket quarantined): the step still runs
        program B on the null rows, its requests are poisoned and the failure
        counts toward persistence, exactly as a failed ``rows()``. Returns the
        null rows. Interrupts are not handled here (re-raise them)."""
        self.stats.steps += 1
        from sglang_tpu.models.deepseek_v41.engram_split_staging import (
            BucketExhaustedError,
        )

        if isinstance(error, BucketExhaustedError):
            self._mark_exhausted(step=step, padded_tokens=padded_tokens)
        self._fail(error, step=step, rids=rids, graph=graph)
        return self._null_rows(padded_tokens)

    def _mark_exhausted(self, *, step: int, padded_tokens: int) -> None:
        if self._exhausted is not None:
            return
        self._exhausted = f"bucket {padded_tokens} has no usable staging slot"
        _log(
            logging.ERROR,
            "[tpu] site=engram_split_cut bucket_exhausted step=%d bucket=%d",
            step,
            padded_tokens,
        )

    @staticmethod
    def _ticket_bucket_exhausted(ticket) -> bool:
        check = getattr(ticket, "bucket_exhausted", None)
        if check is None:
            return False
        try:
            return bool(check())
        except Exception:  # noqa: BLE001 - a failed check must not break the step
            _log(logging.ERROR, "Engram split guard: bucket_exhausted() raised")
            return False

    @staticmethod
    def _abort_quietly(ticket) -> None:
        try:
            ticket.abort()  # a no-op on a ticket rows() already released
        except Exception:  # noqa: BLE001 - the slot is quarantined by the staging
            _log(logging.ERROR, "Engram split guard: aborting a failed ticket raised")

    def consumer_failed(self, ticket, *, step: int, padded_tokens: int) -> None:
        """The tail ran on this step's rows but recording its consumer failed: the
        slot was quarantined; if that took the bucket's last usable slot, the
        failure is persistent (the step's outputs are valid: nothing is poisoned)."""
        if self._ticket_bucket_exhausted(ticket):
            self._mark_exhausted(step=step, padded_tokens=padded_tokens)

    def should_shutdown(self) -> bool:
        """This rank failed ``persistent_after`` consecutive split steps: the
        caller stops every DP rank at one step boundary (the scheduler's
        MLP-sync shutdown vote)."""
        return self._exhausted is not None or self._consecutive >= self.persistent_after

    def shutdown_reason(self) -> str:
        if self._exhausted is not None:
            return f"{self._exhausted} on this rank"
        return f"{self.persistent_after} consecutive failing split steps on this rank"

    def _fail(self, error: BaseException, *, step: int, rids, graph: str) -> None:
        self._consecutive += 1
        self._failed_since_sync = True
        self.stats.failed_steps += 1
        reason = f"{type(error).__name__}: {error}"
        note_step_failure(reason)
        for rid in rids:
            count = self._lifetime.get(rid, 0) + 1
            self._lifetime[rid] = count
            self._pending[rid] = REQUEUE if count == 1 else ABORT
            self.stats.poisoned += 1
            _log(
                logging.WARNING,
                "[tpu] site=engram_split_cut poisoned rid=%s step=%d graph=%s reason=%s",
                rid,
                step,
                graph,
                reason,
            )
        if not rids:
            # An idle rank (no requests) still failed: it counts toward persistence.
            _log(
                logging.WARNING,
                "[tpu] site=engram_split_cut poisoned rid=- step=%d graph=%s reason=%s",
                step,
                graph,
                reason,
            )

    # -- MLP-sync piggyback ---------------------------------------------------

    def local_flag(self) -> int:
        """This rank's flag for the next step's DP MLP-sync payload."""
        flag = FLAG_FAILED if self._failed_since_sync else 0
        if self.should_shutdown():
            flag |= FLAG_PERSISTENT
        return flag

    def on_sync(self, flags: Sequence[int], *, step: int) -> SyncDecision:
        """Every rank, with every rank's ``local_flag()`` from the sync of
        ``step``. Depends only on ``flags`` and ``step`` (plus an already
        decided shutdown), so every rank decides the same."""
        self._failed_since_sync = False
        if self._shutdown is not None:
            return self._shutdown
        failed = sum(1 for f in flags if f & FLAG_FAILED)
        self.stats.peer_failures_seen += failed
        persistent = [r for r, f in enumerate(flags) if f & FLAG_PERSISTENT]
        if not persistent:
            return SyncDecision()
        reason = (
            f"ranks {persistent} failed {self.persistent_after} consecutive split steps"
        )
        self._shutdown = SyncDecision(shutdown=True, at_step=step, reason=reason)
        self.stats.shutdown += 1
        _log(
            logging.ERROR,
            "[tpu] site=engram_split_cut shutdown step=%d reason=%s",
            step,
            reason,
        )
        return self._shutdown

    # -- scheduler side ---------------------------------------------------------

    def take_poisoned(self) -> dict[str, str]:
        """rid -> REQUEUE or ABORT for the requests poisoned since the last
        call; cleared. Call before the step's outputs are processed."""
        taken, self._pending = self._pending, {}
        for rid, action in taken.items():
            if action == REQUEUE:
                self.stats.requeued += 1
                _log(
                    logging.WARNING, "[tpu] site=engram_split_cut requeued rid=%s", rid
                )
            else:
                self.stats.aborted += 1
                _log(
                    logging.ERROR,
                    "[tpu] site=engram_split_cut aborted rid=%s reason=%s",
                    rid,
                    "second Engram split staging failure in the request's lifetime",
                )
        return taken

    def forget(self, rid: str) -> None:
        """The request finished: drop its lifetime count."""
        self._lifetime.pop(rid, None)
