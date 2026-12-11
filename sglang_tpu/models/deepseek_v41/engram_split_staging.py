# SPDX-License-Identifier: Apache-2.0
"""Host staging of one Engram layer's rows for the DeepSeek-V4.1 split program.

The split runs a target step as two compiled programs around one Engram layer
(layer 14): program A (layers before it), then program B (from it on). This
module stages that layer's rows from the node's shared host table while A
runs on the device:

1. ``SplitStaging.begin(ids)``, right after the device hash op and before A
   is queued, copies the ids (non-blocking) into the slot's pinned host ids
   buffer and records an event behind the copy, so waiting for the ids waits
   for the hash op only, not for A. With ``early=True`` a worker waits on that
   event and gathers as soon as the ids land.
2. ``Ticket.rows()``, after A is queued, waits for the ids and gathers (or
   waits for the early gather): with NumPy on a bounded thread pool into a
   free slot of the token bucket, in ``engram_host.pack_rows``'s layout. It
   then uploads the slot with one raw H2D and returns the slot's device
   buffer as program B's input.
3. ``Ticket.record_consumer(event)``, after B is queued, with an event
   recorded behind B (``SplitStaging.make_consumer_event()``): the slot is not
   overwritten until B completes. B's output tensors are accepted too, but
   they pin their HBM until the slot's next upload.

Ids that are -1 or outside the table stage as zero payload with invalid (255)
scales, which ``engram_host.unpack_rows`` reads as 0: the HBM lookup path's
padding. Valid ids give exactly ``pack_rows``'s bytes.

Each bucket has two slots (``engram_host.PreparedEngramUpload``, the host
path's double buffer). ``rows()`` returns the slot's device tensor itself: the
same tensor object comes back every other step of a bucket, which is how the
host Engram path already feeds its compiled programs; the H2D runs between
programs, outside any trace. The buffer holds this step's rows until its
recorded consumer completes: a slot whose consumer is not recorded is never
reused (a third ticket on a bucket raises), and the next upload into a slot
first waits for the consumer recorded on it.

Failures. A slot is released for reuse only when every writer of it (the
gather chunks, the early gather, the ids copy, the H2D) is shown to have
completed. On every other path (an interrupt, a chunk or early-gather submit
or an H2D submit that may have enqueued work before raising, a wait that
fails or times out) the slot is quarantined for good: never reused, counted
in ``stats.quarantined``; ``rows()`` raises ``SlotQuarantinedError`` (the
original error as its cause) or re-raises the original error. Either way the
ticket ends released, so ownership never leaks; a bucket whose two slots are
quarantined refuses ``begin()``. Cleanup never blocks past
``drain_timeout_s``: it polls the ids event's ``query()`` (or waits for it on a
helper thread) until then, and quarantines whatever is still unfinished. An
early gather that does not finish in time disables early mode for this
``SplitStaging`` (``stats.early_disabled``, with the reason): queued early
gathers are cancelled and later tickets gather in ``rows()``, so a stuck
early worker cannot stall the healthy slot. Ticket transitions are locked: a
``rows()`` or ``abort()`` on a ticket whose ``rows()`` is in progress raises.

Precondition: the layer's host table is never released while a
``SplitStaging`` uses it. The caller must exclude the split layer from
SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES; this module cannot make a
concurrent release safe (``engram_hbm.release_host_tables`` marks the
embedding released only after it drops the pages). ``begin()`` and
``rows()`` check the mark as best-effort detection and raise once it is set.

Cross-rank coordination is the caller's: under attention DP every rank must
run the same programs, so every rank calls ``begin``/``rows`` on every split
target step with the same bucket (an idle rank with -1 ids). After a failed
``rows()`` the caller must not queue B on any rank: it calls ``abort()`` on
its ticket and agrees on the outcome with the other ranks (for example
through the step's existing DP sync) before falling back. This module runs no
collective.
"""

from __future__ import annotations

import concurrent.futures
import logging
import mmap
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from sglang_tpu.models.deepseek_v41.engram_host import (
    _INVALID_SCALE,
    PreparedEngramUpload,
    _row_payload_bytes,
    collect_output_tensors,
    packed_row_words,
)

logger = logging.getLogger(__name__)

# Tokens below which a gather is not split across threads: below it, the thread
# handoff costs more than the gather work it saves.
_MIN_TOKENS_PER_CHUNK = 64
# How long a failure waits for the slot's other writers before quarantining it.
_DRAIN_TIMEOUT_S = 30.0


class SlotQuarantinedError(RuntimeError):
    """A staging failure after which a writer may still touch the slot; the
    slot is never reused. The original error is the ``__cause__``."""


class BucketExhaustedError(SlotQuarantinedError):
    """Every slot of the token bucket is quarantined: ``begin()`` can never stage
    that bucket again in this process (the guard treats it as persistent)."""


class StagingDeadlineError(SlotQuarantinedError):
    """``Ticket.rows(deadline_s=...)`` passed its deadline before the rows were
    on the device (ids copy, early gather, consumer wait or H2D still running):
    the slot is quarantined like any other unsettled failure. A distinct type so
    the caller can tell a late host path from a failed one."""


class _DeadlineCall:
    """One call handed to a ``_DeadlineWorker``: completion is an Event set by
    the worker with the result (or error) and its monotonic completion time."""

    __slots__ = ("fn", "done", "ok", "value", "finished_at")

    def __init__(self, fn) -> None:
        self.fn = fn
        self.done = threading.Event()
        self.ok = False
        self.value: Any = None
        self.finished_at: float | None = None


class _DeadlineWorker:
    """A persistent daemon thread running deadline-bounded calls one at a time.
    Daemon: a call stuck forever on a device wait never blocks interpreter exit.
    Abandoned (never reused) once a call outlives its deadline."""

    def __init__(self) -> None:
        import queue

        self._queue: Any = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._run, name="engram-split-deadline", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        while True:
            call = self._queue.get()
            if call is None:
                return
            try:
                call.value = call.fn()
                call.ok = True
            except BaseException as e:  # noqa: BLE001 - re-raised on the caller
                call.value = e
            call.finished_at = time.monotonic()
            call.done.set()

    def submit(self, fn) -> _DeadlineCall:
        call = _DeadlineCall(fn)
        self._queue.put(call)
        return call

    def stop(self) -> None:
        """Ask an idle worker to exit; a stuck one is simply left (daemon)."""
        self._queue.put(None)


def _bounded(fn, deadline: float | None, what: str, staging: SplitStaging):
    """``fn()``, or with a ``deadline`` (time.monotonic()) ``fn()`` on the
    staging's persistent daemon deadline worker, waited for until then.

    - A deadline already passed raises StagingDeadlineError without calling
      ``fn``.
    - ``fn`` not finished by the deadline: StagingDeadlineError; the worker is
      abandoned (replaced only if it is still the installed one) and the caller
      quarantines the slot.
    - ``fn`` finished, but after the deadline: StagingDeadlineError marked
      settled (its writes are complete, so the slot need not be quarantined).
    - ``fn``'s own exception is re-raised as is.
    - A failure while handing the call over, or an interrupt while waiting
      with ``fn`` unfinished, raises unsettled (quarantine)."""
    if deadline is None:
        return fn()
    if deadline - time.monotonic() <= 0:
        raise StagingDeadlineError(f"Engram split staging: {what} past the deadline")
    worker = staging._deadline_worker()
    try:
        call = worker.submit(fn)
    except BaseException as e:
        # The call may or may not have been queued: its writes are unprovable.
        staging._abandon_deadline_worker(worker)
        raise _unsettled(e, f"handing over {what} failed")
    try:
        landed = call.done.wait(max(0.0, deadline - time.monotonic()))
    except BaseException as e:
        if call.done.is_set() and call.ok:
            # The call finished cleanly, so its writes are settled; the interrupt
            # itself is still the caller's to see (not swallowed by the completion).
            raise
        if call.done.is_set():
            # The call finished with an error that may leave writes outstanding
            # (e.g. an H2D queued before it raised): keep the slot quarantined.
            raise _unsettled(e, f"interrupted after {what} failed")
        staging._abandon_deadline_worker(worker)
        raise _unsettled(e, f"interrupted while {what} still ran")
    if not landed:
        staging._abandon_deadline_worker(worker)
        raise StagingDeadlineError(f"Engram split staging: {what} past the deadline")
    if not call.ok:
        raise call.value
    if call.finished_at is not None and call.finished_at > deadline:
        late = StagingDeadlineError(
            f"Engram split staging: {what} finished past the deadline"
        )
        late._engram_split_settled = True
        raise late
    return call.value


def _unsettled(error: BaseException | None, what: str) -> BaseException:
    """The exception to raise when a writer of the slot may still run: a
    SlotQuarantinedError, or an interrupt (KeyboardInterrupt, SystemExit)
    itself, marked so the ticket still quarantines its slot."""
    if error is not None and not isinstance(error, Exception):
        error._engram_split_unsettled = True
        return error
    quarantined = SlotQuarantinedError(f"Engram split staging: {what}")
    quarantined.__cause__ = error
    return quarantined


def _is_unsettled(error: BaseException) -> bool:
    return isinstance(error, SlotQuarantinedError) or getattr(
        error, "_engram_split_unsettled", False
    )


def _wait_event(event: Any, deadline: float) -> bool:
    """Whether ``event`` completes by ``deadline`` (time.monotonic()), without
    blocking past it: poll ``query()`` if it works, else ``synchronize()`` on a
    helper thread joined until the deadline (left behind if it hangs)."""
    query = getattr(event, "query", None)
    if query is not None:
        try:
            while not query():
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.0005)
            return True
        except Exception:  # noqa: BLE001 - fall back to a bounded synchronize
            pass
    outcome: list[bool] = []

    def wait() -> None:
        try:
            event.synchronize()
            outcome.append(True)
        except BaseException:  # noqa: BLE001 - reported as not completed
            outcome.append(False)

    waiter = threading.Thread(target=wait, name="engram-split-cleanup", daemon=True)
    waiter.start()
    waiter.join(max(0.0, deadline - time.monotonic()))
    return bool(outcome and outcome[0])


def _wait_event_until(event: Any, deadline: float) -> bool:
    """Like ``_wait_event`` but a failed wait raises its error instead of
    reading as a timeout: True if ``event`` completed by ``deadline``, False if
    the deadline passed first."""
    query = getattr(event, "query", None)
    if query is not None:
        try:
            while not query():
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.0005)
            return True
        except Exception:  # noqa: BLE001 - fall back to a bounded synchronize
            pass
    outcome: list[BaseException | None] = []

    def wait() -> None:
        try:
            event.synchronize()
            outcome.append(None)
        except BaseException as e:  # noqa: BLE001 - re-raised on the caller
            outcome.append(e)

    waiter = threading.Thread(target=wait, name="engram-split-ids-wait", daemon=True)
    waiter.start()
    waiter.join(max(0.0, deadline - time.monotonic()))
    if not outcome:
        return False
    if outcome[0] is not None:
        raise outcome[0]
    return True


@dataclass
class StagingStats:
    """Counters over every ``Ticket.rows()`` of one ``SplitStaging``.

    ``ids_late``: calls whose ids were not on the host at rows() entry (only
    when the event has a working ``query()``). ``early_late``: early gathers
    not finished at rows() entry. The ``*_ns`` fields are the time rows()
    spent blocked in each phase (an early gather's wait counts as gather)."""

    rows_calls: int = 0
    ids_late: int = 0
    ids_wait_ns: int = 0
    gather_ns: int = 0
    h2d_ns: int = 0
    max_rows_ns: int = 0
    failures: int = 0
    aborts: int = 0
    quarantined: int = 0
    early_used: int = 0
    early_late: int = 0
    early_fallbacks: int = 0
    early_fallback_reason: str | None = None
    early_disabled: int = 0
    early_disabled_reason: str | None = None
    query_errors: int = 0
    # rows(deadline_s=...) calls that passed their deadline (also counted in
    # failures and quarantined).
    deadlines: int = 0
    # Deadline executors abandoned with a call still running (replaced).
    deadline_executors_replaced: int = 0

    def summary(self) -> str:
        n = max(1, self.rows_calls)
        return (
            f"rows={self.rows_calls} ids_late={self.ids_late} "
            f"ids_wait_us={self.ids_wait_ns / n / 1e3:.1f} "
            f"gather_us={self.gather_ns / n / 1e3:.1f} "
            f"h2d_us={self.h2d_ns / n / 1e3:.1f} "
            f"max_rows_us={self.max_rows_ns / 1e3:.1f} "
            f"early={self.early_used} early_late={self.early_late} "
            f"early_fallbacks={self.early_fallbacks} "
            f"early_disabled={self.early_disabled} "
            f"failures={self.failures} aborts={self.aborts} "
            f"quarantined={self.quarantined} deadlines={self.deadlines} "
            f"deadline_executors_replaced={self.deadline_executors_replaced}"
        )


class _Slot:
    """One double-buffer slot: its upload, its host ids buffer and the ticket
    holding it."""

    def __init__(self, upload: PreparedEngramUpload, ids_host: torch.Tensor) -> None:
        self.upload = upload
        self.ids_host = ids_host
        self.owner: Ticket | None = None
        self.quarantined = False


class Ticket:
    """One split step's layer rows, from ``begin`` to ``record_consumer``."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"  # rows() or abort() running
    STAGED = "staged"
    CONSUMED = "consumed"
    ABORTED = "aborted"
    FAILED = "failed"

    def __init__(
        self,
        staging: SplitStaging,
        slot: _Slot,
        *,
        tokens: int,
        padded_tokens: int,
        begin_ns: int,
    ) -> None:
        self._staging = staging
        self._slot: _Slot | None = slot
        self.tokens = tokens
        self.padded_tokens = padded_tokens
        self._event: Any = None
        self._early: concurrent.futures.Future | None = None
        self.state = self.PENDING
        self.timestamps: dict[str, int | None] = {
            "begin": begin_ns,
            "rows_called": None,
            "ids_ready": None,
            "gathered": None,
            "h2d_done": None,
        }

    @property
    def done(self) -> bool:
        """The slot is released or quarantined (consumed, aborted or failed)."""
        return self._slot is None

    def _enter(self, allowed: tuple[str, ...], what: str) -> bool:
        """Move to IN_PROGRESS from ``allowed``; False on a released ticket."""
        with self._staging._lock:
            if self.state in allowed:
                self.state = self.IN_PROGRESS
                return True
            if self.state == self.IN_PROGRESS:
                raise RuntimeError(f"Engram split {what}: the ticket is in progress")
            return False

    def _ids(self) -> np.ndarray:
        return (
            self._slot.ids_host[: self.tokens * self._staging.heads]
            .numpy()
            .reshape(self.tokens, self._staging.heads)
        )

    def _wait_ids(self, deadline: float | None = None) -> None:
        """Wait for the ids copy (until ``deadline``: StagingDeadlineError); a
        failed wait leaves it unsettled."""
        event = self._event
        if event is None:
            return
        staging = self._staging
        query = getattr(event, "query", None)
        if query is not None:
            try:
                ready = bool(query())
            except Exception:  # noqa: BLE001 - query is diagnostics only
                staging._count(query_errors=1)
                ready = True
            if not ready:
                staging._count(ids_late=1)
        if deadline is not None:
            try:
                with torch.profiler.record_function("engram_split::ids_wait"):
                    landed = _wait_event_until(event, deadline)
            except BaseException as e:
                # A failed wait or an interrupt while joining: unsettled, as below.
                raise _unsettled(e, "the ids copy did not complete")
            if not landed:
                raise StagingDeadlineError(
                    "Engram split staging: the ids copy past the deadline"
                )
            self._event = None
            return
        try:
            with torch.profiler.record_function("engram_split::ids_wait"):
                event.synchronize()
        except BaseException as e:
            raise _unsettled(e, "the ids copy did not complete")
        self._event = None

    def rows(self, deadline_s: float | None = None) -> torch.Tensor:
        """This step's packed rows on the device, int32 [padded_tokens * row_words].

        Waits for the ids, gathers (or waits for the early gather), uploads
        and waits for the upload. On any failure (KeyboardInterrupt included)
        the slot is released only if every writer is shown to have stopped,
        else quarantined, and the error re-raised; the caller must not queue
        B and should ``abort()`` (a no-op then).

        ``deadline_s`` (None: unbounded): seconds from entry by which the rows
        must be on the device. The ids wait, the early gather wait, the wait for
        the slot's previous consumer and the H2D wait each stop at it and raise
        StagingDeadlineError with the slot quarantined (none of those writers
        is proven complete); a late early gather also disables early mode. The
        host gather itself runs to completion (it reads memory, it cannot hang)."""
        staging = self._staging
        staging._check_table()
        if not self._enter((self.PENDING,), "rows()"):
            raise RuntimeError(
                f"Engram split rows() needs a pending ticket, not {self.state}"
            )
        upload = self._slot.upload
        try:
            t0 = time.monotonic_ns()
            self.timestamps["rows_called"] = t0
            deadline = None if deadline_s is None else time.monotonic() + deadline_s
        except BaseException:
            # Nothing of this call started; an early gather from begin() may still
            # run, so release only what is shown stopped.
            try:
                settled = self._settle()
            except BaseException:
                settled = False
            self._finish(self.FAILED, quarantine=not settled, failures=1)
            raise
        t_ids = t0
        try:
            gathered = False
            if self._early is not None:
                gathered = self._finish_early(deadline)
            if not gathered:
                self._wait_ids(deadline)
                t_ids = time.monotonic_ns()
                self.timestamps["ids_ready"] = t_ids
                staging._check_table()
                staging._gather(self._ids(), upload.acquire(), self.padded_tokens)
                self.timestamps["gathered"] = time.monotonic_ns()
            # Best-effort: a release racing the gather may have staged zeros.
            staging._check_table()
            t_gather = time.monotonic_ns()
            if deadline is None:
                self._upload(upload)
            else:
                # One bounded hand-off for the consumer wait, the submit and the
                # H2D wait (each hand-off costs a thread round trip).
                _bounded(
                    lambda: self._upload(upload),
                    deadline,
                    "the consumer wait / H2D",
                    staging,
                )
            t_h2d = time.monotonic_ns()
            self.timestamps["h2d_done"] = t_h2d
        except BaseException as e:
            late = isinstance(e, StagingDeadlineError)
            try:
                settled_late = getattr(e, "_engram_split_settled", False)
                quarantine = (
                    _is_unsettled(e) and not settled_late
                ) or not self._settle()
            except BaseException:
                quarantine = True  # writers not shown stopped
            if not quarantine:
                # The caller queues no program on these rows (an upload that
                # completed past the deadline set this), so the released slot
                # owes no consumer; abort() is a no-op once rows() released it.
                upload.needs_consumer = False
            # Release (or quarantine) first: a failing log line must not keep
            # the ticket in progress with its slot owned.
            self._finish(
                self.FAILED, quarantine=quarantine, failures=1, deadlines=int(late)
            )
            if late:
                try:
                    staging._log_deadline(self.padded_tokens, deadline_s, e)
                except Exception:  # noqa: BLE001 - logging must not mask the failure
                    try:
                        logger.exception("Engram split staging: deadline log failed")
                    except Exception:  # noqa: BLE001
                        pass
            raise
        with staging._lock:
            stats = staging.stats
            stats.rows_calls += 1
            stats.ids_wait_ns += t_ids - t0
            stats.gather_ns += t_gather - t_ids
            stats.h2d_ns += t_h2d - t_gather
            stats.max_rows_ns = max(stats.max_rows_ns, t_h2d - t0)
            self.state = self.STAGED
        return upload.device

    @staticmethod
    def _upload(upload) -> None:
        """Wait for the slot's previous consumer, submit the H2D and wait for it;
        a failure leaves the transfer unsettled."""
        try:
            # Waits for the consumer recorded on this slot by its previous
            # ticket, then submits the H2D.
            upload.start()
        except BaseException as e:
            # A failed submit may still have enqueued part of the transfer.
            raise _unsettled(e, "the H2D submit failed")
        try:
            upload.activate()
        except BaseException as e:
            raise _unsettled(e, "the H2D did not complete")

    def _finish_early(self, deadline: float | None = None) -> bool:
        """Wait for the early gather: True if it gathered, False to gather here.
        ``_early`` is cleared only once the future is done (or cancelled before
        it started); on any exception it stays for ``_settle()``. Past
        ``deadline`` it disables early mode (as a stuck worker does) and raises
        StagingDeadlineError."""
        future = self._early
        staging = self._staging
        if not future.done() and staging._early_disabled and future.cancel():
            # Queued behind an unresolved early worker: gather here instead.
            self._early = None
            staging._early_fallback("early gather disabled")
            return False
        late = not future.done()
        try:
            # Re-raises the early gather's error.
            if deadline is None:
                kind, reason = future.result()
            else:
                try:
                    kind, reason = future.result(
                        timeout=max(0.0, deadline - time.monotonic())
                    )
                except concurrent.futures.TimeoutError:
                    if future.done():
                        raise  # the early gather's own TimeoutError, not the deadline
                    staging._disable_early("an early gather passed a rows() deadline")
                    raise StagingDeadlineError(
                        "Engram split staging: the early gather past the deadline"
                    ) from None
        except concurrent.futures.CancelledError:
            if not future.cancelled():
                raise
            self._early = None
            staging._early_fallback("early gather cancelled")
            return False
        self._early = None
        if kind == "gathered":
            staging._count(early_used=1, early_late=int(late))
            return True
        staging._early_fallback(reason)
        return False

    def _settle(self) -> bool:
        """Show, within ``drain_timeout_s``, that every writer of the slot has
        stopped: the early gather, the ids copy and the slot's H2D. False
        (quarantine) if any of them cannot be shown complete by then; it
        never blocks past that deadline."""
        staging = self._staging
        deadline = time.monotonic() + staging.drain_timeout_s
        settled = True
        future = self._early
        if future is not None:
            # A queued early gather that never started can simply be cancelled.
            if not future.done() and not future.cancel():
                try:
                    future.result(timeout=max(0.0, deadline - time.monotonic()))
                except BaseException:  # noqa: BLE001 - judged by done() below
                    pass
            if future.done():
                self._early = None
                if not future.cancelled():
                    try:
                        error = future.exception(timeout=0)
                    except BaseException:  # noqa: BLE001 - unknown outcome
                        error = None
                        settled = False
                    if error is not None and _is_unsettled(error):
                        settled = False
            else:
                settled = False
                staging._disable_early(
                    f"an early gather did not finish within {staging.drain_timeout_s} s"
                )
        if self._event is not None:
            if _wait_event(self._event, deadline):
                self._event = None
            else:
                settled = False
        if self._slot.upload.pending is not None:
            # An H2D whose completion was not waited for: not provable here.
            settled = False
        return settled

    def record_consumer(self, consumer: Any) -> None:
        """After program B is queued: an event recorded behind B (preferred,
        ``SplitStaging.make_consumer_event()``), or B's output tensors (a
        pytree). The slot's next upload waits for it."""
        with self._staging._lock:
            if self.state != self.STAGED:
                raise RuntimeError(
                    "Engram split record_consumer() needs a ticket whose rows() "
                    f"returned, not {self.state}"
                )
            upload = self._slot.upload
            if hasattr(consumer, "synchronize") and not isinstance(
                consumer, torch.Tensor
            ):
                upload.record_consumer_event(consumer)
            else:
                tensors = collect_output_tensors(consumer, device=upload.device.device)
                upload.record_consumers(tensors)
            self.state = self.CONSUMED
            self._slot.owner = None
            self._slot = None

    def abort(self) -> None:
        """Release the slot of a ticket whose rows were not handed to a queued
        program: before rows(), after a failed rows(), or after rows() when B
        was not queued. Once B is queued, call record_consumer instead.
        A no-op on a released ticket; raises while rows() is in progress.
        Quarantines the slot if the ids copy, early gather or H2D cannot be
        shown to have stopped."""
        if not self._enter((self.PENDING, self.STAGED), "abort()"):
            return
        try:
            settled = self._settle()
        except BaseException:
            self._finish(self.ABORTED, quarantine=True, aborts=1)
            raise
        # No program read the buffer, so nothing guards its reuse.
        self._slot.upload.needs_consumer = False
        self._finish(self.ABORTED, quarantine=not settled, aborts=1)

    def bucket_exhausted(self) -> bool:
        """Every slot of this ticket's bucket is quarantined (e.g. this ticket's
        failure took the last usable one): begin() can never stage it again."""
        staging = self._staging
        with staging._lock:
            slots = staging._slots.get(self.padded_tokens) or []
            return bool(slots) and all(s.quarantined for s in slots)

    def consumer_failed(self) -> None:
        """rows() returned but queuing program B on them raised: release the slot
        quarantined (a partly queued program may still read it). A no-op unless
        the ticket is STAGED."""
        if not self._enter((self.STAGED,), "consumer_failed()"):
            return
        self._finish(self.FAILED, quarantine=True, failures=1)

    def _finish(self, state: str, *, quarantine: bool = False, **counts: int) -> None:
        staging = self._staging
        with staging._lock:
            for name, n in counts.items():
                setattr(staging.stats, name, getattr(staging.stats, name) + n)
            if quarantine:
                self._slot.quarantined = True
                staging.stats.quarantined += 1
            self._slot.owner = None
            self._slot = None
            self.state = state
        if quarantine:
            # After the terminal transition: a failing log handler cannot keep the
            # slot owned or the ticket in progress.
            try:
                logger.error(
                    "Engram split staging: quarantined a slot of bucket %d",
                    self.padded_tokens,
                )
            except Exception:  # noqa: BLE001 - diagnostics must not change ownership
                pass


class SplitStaging:
    """Double-buffered host staging of one shared-host-table Engram layer.

    ``embedding``: the layer's ``EngramEmbedding`` with a shared (per node)
    host table: ``weight`` [rows, row bytes] (FP8, or MXFP4 pairs) and
    ``scale`` [rows, dim // 32] E8M0, every row of the table mapped in this
    process, so ids are table rows (``row_start`` 0, as the host coordinator
    packs). It must not be released while this object is in use.
    ``buckets``: the padded token counts the split target compiles.
    ``heads``: hash columns per token. ``threads``: gather concurrency, the
    gathering thread included (a pool of ``threads - 1`` workers).
    ``early``: gather on a worker as soon as the ids land (one more thread;
    a gather in rows() can then run beside another ticket's early gather).
    ``batch_transfer_mod`` / ``layout_mod`` / ``sync_fn`` / ``event_cls`` are
    PreparedEngramUpload's and the host coordinator's injection points.
    """

    def __init__(
        self,
        embedding: Any,
        *,
        buckets: Sequence[int],
        device: torch.device | str,
        threads: int,
        heads: int = 24,
        early: bool = False,
        batch_transfer_mod: Any = None,
        layout_mod: Any = None,
        sync_fn: Any = None,
        event_cls: Any = None,
    ) -> None:
        if sys.byteorder != "little":
            raise RuntimeError("Packed Engram staging requires a little-endian host")
        if not getattr(embedding, "_shared", False):
            raise ValueError(
                "Engram split staging needs the shared (per-node) host table"
            )
        if threads < 1 or heads < 1:
            raise ValueError("Engram split staging needs threads >= 1 and heads >= 1")
        self._embedding = embedding
        self._check_table()
        self.buckets = tuple(sorted({int(b) for b in buckets}))
        if not self.buckets or self.buckets[0] <= 0:
            raise ValueError("Engram split staging needs positive token buckets")
        weight, scale = embedding.weight, embedding.scale
        if weight.device.type != "cpu" or scale.device.type != "cpu":
            raise ValueError("Engram split staging needs the host table on the CPU")
        self.mxfp4 = bool(getattr(embedding, "mxfp4", False))
        self.dim = int(embedding.dim)
        self.heads = int(heads)
        self.device = torch.device(device)
        self.threads = int(threads)
        self.early = bool(early)
        self.drain_timeout_s = _DRAIN_TIMEOUT_S
        self._weight = weight.detach().view(torch.uint8).numpy()
        self._scale = scale.detach().view(torch.uint8).numpy()
        rows, payload = self._weight.shape
        if payload != _row_payload_bytes(self.dim, self.mxfp4):
            raise ValueError("Engram table row bytes do not match its dim")
        if self._scale.shape[0] != rows:
            raise ValueError("Engram scale rows do not match the table")
        self.rows_in_table = rows
        self._raw_bytes = self.heads * payload
        self._scale_bytes = self.heads * self._scale.shape[1]
        self.row_words = packed_row_words(self.heads, self.dim, 1, mxfp4=self.mxfp4)
        self._row_bytes = self.row_words * 4
        self._batch_transfer_mod = batch_transfer_mod
        self._layout_mod = layout_mod
        self._sync_fn = sync_fn
        if sync_fn is None and self.device.type != "cpu":
            from torch_tpu._internal.sync.sync import synchronize as sync_fn

            self._sync_fn = sync_fn
        if event_cls is None and self.device.type != "cpu":
            event_cls = torch.get_device_module(self.device.type).Event
        self._event_cls = event_cls
        self._pool = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=self.threads - 1, thread_name_prefix="engram-split"
            )
            if self.threads > 1
            else None
        )
        self._early_pool = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="engram-split-early"
            )
            if self.early
            else None
        )
        self._lock = threading.RLock()
        # rows(deadline_s=...)'s bounded H2D calls: one persistent worker,
        # replaced (never joined) when a call passes its deadline.
        self._deadline: _DeadlineWorker | None = None
        # null_rows(): one read-only upload per bucket.
        self._null_uploads: dict[int, PreparedEngramUpload] = {}
        self._deadline_logged = 0
        # Set once an early gather could not be shown finished: its worker may
        # be stuck, so later tickets gather in rows() instead.
        self._early_disabled = False
        self._early_futures: set[concurrent.futures.Future] = set()
        # Slots are allocated per bucket on its first begin() (warmup).
        self._slots: dict[int, list[_Slot]] = {}
        self._last_slot: dict[int, _Slot] = {}
        self.stats = StagingStats()

    def _deadline_worker(self) -> _DeadlineWorker:
        with self._lock:
            if self._deadline is None:
                self._deadline = _DeadlineWorker()
            return self._deadline

    def start_deadline_worker(self) -> None:
        """Start the deadline worker now (call it at warmup) instead of at the
        first bounded rows(); the same worker serves that call."""
        self._deadline_worker()

    def _abandon_deadline_worker(self, worker: _DeadlineWorker) -> None:
        """A bounded call on ``worker`` outlived its deadline (or its hand-over
        failed): never reuse that worker. Replaces it only if it is still the
        installed one, so a late timeout on an already abandoned worker cannot
        drop its successor."""
        with self._lock:
            if self._deadline is worker:
                self._deadline = None
                self.stats.deadline_executors_replaced += 1

    def _log_deadline(self, padded_tokens: int, deadline_s, error) -> None:
        """First 10 deadline misses, then every 1000th (stats.deadlines counts all)."""
        with self._lock:
            self._deadline_logged += 1
            n = self._deadline_logged
        if n <= 10 or n % 1000 == 0:
            logger.error(
                "Engram split staging: rows() of bucket %d passed its %.3f s "
                "deadline (%s; miss #%d)",
                padded_tokens,
                deadline_s,
                error,
                n,
            )

    def _count(self, **counts: int) -> None:
        with self._lock:
            for name, n in counts.items():
                setattr(self.stats, name, getattr(self.stats, name) + n)

    def _early_fallback(self, reason: str | None) -> None:
        with self._lock:
            self.stats.early_fallbacks += 1
            self.stats.early_fallback_reason = reason

    def _disable_early(self, reason: str) -> None:
        """Stop early submission and cancel the early gathers still queued (the
        single early worker may be stuck); their tickets gather in rows()."""
        with self._lock:
            if not self._early_disabled:
                self._early_disabled = True
                self.stats.early_disabled += 1
                self.stats.early_disabled_reason = reason
                logger.error("Engram split staging: early gather disabled: %s", reason)
            queued = list(self._early_futures)
        for future in queued:
            future.cancel()

    def _check_table(self) -> None:
        if getattr(self._embedding, "tpu_host_released", False):
            raise RuntimeError(
                "Engram split staging: the layer's host table was released "
                "(SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES); the split "
                "layer's table must stay mapped while split staging is in use"
            )

    # Setup.

    def prefault(self) -> float:
        """Touch every page of the layer's host weight and scale arrays once in
        this process (a page read per 4 KiB, split over the gather threads);
        returns seconds. Page tables are per process, so every rank calls it,
        once its host tables are loaded."""
        t0 = time.perf_counter()
        pages = self._touch_pages(self._weight) + self._touch_pages(self._scale)
        seconds = time.perf_counter() - t0
        logger.debug(
            "Engram split staging prefault: %d pages (%.2f GiB) in %.2f s",
            pages,
            (self._weight.nbytes + self._scale.nbytes) / 2**30,
            seconds,
        )
        return seconds

    def _touch_pages(self, array: np.ndarray) -> int:
        flat = array.reshape(-1)
        if not flat.size:
            return 0
        step = mmap.PAGESIZE
        pages = -(-flat.size // step)

        def touch(lo: int, hi: int) -> int:
            # A read per page; the sum keeps NumPy from skipping it.
            return int(flat[lo * step : min(hi * step, flat.size) : step].sum())

        self._run(touch, self._split(pages, 1))
        # The last page may start mid-array when the base is not page aligned.
        int(flat[-1])
        return pages

    def bucket_for(self, tokens: int) -> int:
        for bucket in self.buckets:
            if bucket >= tokens:
                return bucket
        raise ValueError(
            f"Engram split staging: {tokens} tokens exceed the largest bucket "
            f"{self.buckets[-1]}"
        )

    def num_words(self, padded_tokens: int) -> int:
        return padded_tokens * self.row_words

    def null_rows(self, padded_tokens: int) -> torch.Tensor:
        """The bucket's rows with every token padded (zero payload, invalid 255
        scales: what -1 ids stage, which unpack_rows reads as 0), on the device.
        Built once per bucket (call it at warmup: it allocates and uploads) through
        the slots' own allocation and transfer path (PreparedEngramUpload), so
        program B sees the same device layout as a slot buffer; never written
        again. A split step whose staging failed binds it so program B still runs
        on every rank (engram_split_guard)."""
        if padded_tokens not in self.buckets:
            raise ValueError(
                f"Engram split staging: {padded_tokens} is not a bucket {self.buckets}"
            )
        with self._lock:
            upload = self._null_uploads.get(padded_tokens)
            if upload is None:
                upload = PreparedEngramUpload(
                    self.num_words(padded_tokens),
                    self.device,
                    batch_transfer_mod=self._batch_transfer_mod,
                    layout_mod=self._layout_mod,
                    sync_fn=self._sync_fn,
                )
                self._gather(
                    np.empty((0, self.heads), dtype=np.int32),
                    upload.acquire(),
                    padded_tokens,
                )
                upload.start()
                upload.activate()
                # Read-only from here: nothing guards its reuse because it is
                # never uploaded into again.
                upload.needs_consumer = False
                self._null_uploads[padded_tokens] = upload
            return upload.device

    def make_consumer_event(self) -> Any:
        """An event recorded now (right after program B is queued), for
        ``Ticket.record_consumer``; None without a device event class."""
        if self._event_cls is None:
            return None
        event = self._event_cls()
        event.record()
        return event

    def _bucket_slots(self, padded_tokens: int) -> list[_Slot]:
        slots = self._slots.get(padded_tokens)
        if slots is None:
            pin = self.device.type != "cpu"
            slots = [
                _Slot(
                    PreparedEngramUpload(
                        self.num_words(padded_tokens),
                        self.device,
                        batch_transfer_mod=self._batch_transfer_mod,
                        layout_mod=self._layout_mod,
                        sync_fn=self._sync_fn,
                    ),
                    torch.empty(
                        padded_tokens * self.heads,
                        dtype=torch.int32,
                        device="cpu",
                        pin_memory=pin,
                    ),
                )
                for _ in range(2)
            ]
            self._slots[padded_tokens] = slots
        return slots

    # Per step.

    def begin(self, ids: torch.Tensor, *, padded_tokens: int | None = None) -> Ticket:
        """Start one step: ``ids`` is the layer's int32 hash ids [T * heads] on
        the device, right after the hash op is queued and before program A.
        ``padded_tokens`` forces the bucket (it must be one); by default the
        smallest bucket holding T. Every DP rank must use the same bucket."""
        begin_ns = time.monotonic_ns()
        self._check_table()
        if self.early and self._early_pool is None:
            raise RuntimeError("Engram split staging is closed")
        if ids.dim() != 1 or ids.dtype != torch.int32:
            raise ValueError("Engram split staging needs flat int32 ids")
        if ids.numel() % self.heads:
            raise ValueError(
                f"Engram split staging: {ids.numel()} ids are not whole tokens "
                f"of {self.heads} heads"
            )
        tokens = ids.numel() // self.heads
        if padded_tokens is None:
            padded_tokens = self.bucket_for(tokens)
        elif padded_tokens not in self.buckets or padded_tokens < tokens:
            raise ValueError(
                f"Engram split staging: bucket {padded_tokens} does not hold "
                f"{tokens} tokens or is not one of {self.buckets}"
            )
        with self._lock:
            slots = self._bucket_slots(padded_tokens)
            free = [s for s in slots if s.owner is None and not s.quarantined]
            if not free:
                held = sum(s.owner is not None for s in slots)
                if not held:
                    raise BucketExhaustedError(
                        f"Engram split staging: no usable slot in bucket {padded_tokens} "
                        f"(0 held, {len(slots)} quarantined): every slot is quarantined"
                    )
                raise RuntimeError(
                    f"Engram split staging: no usable slot in bucket {padded_tokens} "
                    f"({held} held, {2 - held} quarantined); record the consumer "
                    "(or abort) of an earlier ticket before reusing its slot"
                )
            # Alternate: the slot used last may still be read by the program queued last.
            last = self._last_slot.get(padded_tokens)
            slot = next((s for s in free if s is not last), free[0])
            ticket = Ticket(
                self,
                slot,
                tokens=tokens,
                padded_tokens=padded_tokens,
                begin_ns=begin_ns,
            )
            slot.owner = ticket
            self._last_slot[padded_tokens] = slot
        try:
            ids_host = slot.ids_host[: ids.numel()]
            # Non-blocking only when an event will track the copy; otherwise rows() could read stale ids.
            ids_host.copy_(
                ids.detach(),
                non_blocking=ids.device.type != "cpu" and self._event_cls is not None,
            )
            if self._event_cls is not None:
                # Behind the copy and ahead of program A: waits for the hash op only.
                ticket._event = self._event_cls()
                ticket._event.record()
        except BaseException:
            # A device copy may be queued without an event to wait for it; a
            # CPU copy is synchronous, so it has stopped.
            ticket._finish(Ticket.FAILED, quarantine=ids.device.type != "cpu")
            raise
        if self._early_pool is not None and not self._early_disabled:
            try:
                future = self._early_pool.submit(self._early_gather, ticket)
                ticket._early = future
                with self._lock:
                    self._early_futures.add(future)
                future.add_done_callback(self._forget_early)
            except BaseException:
                # The early gather may have been queued without a future.
                ticket._finish(Ticket.FAILED, quarantine=True, failures=1)
                raise
        return ticket

    def _forget_early(self, future: concurrent.futures.Future) -> None:
        with self._lock:
            self._early_futures.discard(future)

    def _early_gather(self, ticket: Ticket) -> tuple[str, str | None]:
        """Worker: wait for the ids off the calling thread, then gather.
        ("gathered", None), or ("fallback", reason) for rows() to do both."""
        slot = ticket._slot
        if slot is None:  # its begin() failed after queuing this
            return "fallback", "ticket released"
        event = ticket._event
        if event is not None:
            try:
                event.synchronize()
            except BaseException as e:  # noqa: BLE001 - rows() waits again
                return "fallback", f"event.synchronize off-thread: {e!r}"
            ticket._event = None
        ticket.timestamps["ids_ready"] = time.monotonic_ns()
        upload = slot.upload
        if upload.pending is not None:
            return "fallback", "slot H2D still pending"
        ids = (
            slot.ids_host[: ticket.tokens * self.heads]
            .numpy()
            .reshape(ticket.tokens, self.heads)
        )
        self._gather(ids, upload.host_words, ticket.padded_tokens)
        ticket.timestamps["gathered"] = time.monotonic_ns()
        return "gathered", None

    def _gather(
        self, ids: np.ndarray, host_words: torch.Tensor, padded_tokens: int
    ) -> None:
        """Packed rows of ``ids`` [T, heads] into ``host_words``, split by tokens
        over the gather threads: ``pack_rows``'s bytes for table rows; -1 and
        ids outside the table, and tokens past T, are zero payload + 255 scales."""
        packed = (
            host_words.view(torch.uint8).numpy().reshape(padded_tokens, self._row_bytes)
        )
        tokens = ids.shape[0]
        raw_bytes = self._raw_bytes
        scale_bytes = self._scale_bytes
        rows = self.rows_in_table
        weight, scale = self._weight, self._scale

        def fill(lo: int, hi: int) -> None:
            pad_lo = max(lo, tokens)
            if pad_lo < hi:
                packed[pad_lo:hi, :raw_bytes] = 0
                packed[pad_lo:hi, raw_bytes:] = _INVALID_SCALE
            hi = min(hi, tokens)
            if lo >= hi:
                return
            if not rows:
                packed[lo:hi, :raw_bytes] = 0
                packed[lo:hi, raw_bytes:] = _INVALID_SCALE
                return
            local = ids[lo:hi].astype(np.int64).reshape(-1)
            owned = (local >= 0) & (local < rows)
            np.clip(local, 0, rows - 1, out=local)
            payload = np.take(weight, local, axis=0)
            scales = np.take(scale, local, axis=0)
            if not owned.all():
                payload[~owned] = 0
                scales[~owned] = _INVALID_SCALE
            packed[lo:hi, :raw_bytes] = payload.reshape(hi - lo, raw_bytes)
            packed[lo:hi, raw_bytes : raw_bytes + scale_bytes] = scales.reshape(
                hi - lo, scale_bytes
            )
            packed[lo:hi, raw_bytes + scale_bytes :] = _INVALID_SCALE

        self._run(fill, self._split(padded_tokens, _MIN_TOKENS_PER_CHUNK))

    def _split(self, n: int, min_chunk: int) -> list[tuple[int, int]]:
        parts = max(1, min(self.threads, n // max(1, min_chunk)))
        bounds = np.linspace(0, n, parts + 1).astype(np.int64)
        return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]

    def _run(self, fn, chunks: list[tuple[int, int]]) -> list[Any]:
        """``fn(lo, hi)`` for every chunk, the last one on the calling thread.

        On any error (a chunk, or submitting one) it first waits for every
        submitted chunk, so no worker writes into the slot after it is
        released; if that cannot be shown within ``drain_timeout_s``, it
        raises SlotQuarantinedError."""
        if self._pool is None or len(chunks) == 1:
            return [fn(lo, hi) for lo, hi in chunks]
        futures: list[concurrent.futures.Future] = []
        error: BaseException | None = None
        last = None
        submitted = False
        try:
            for lo, hi in chunks[:-1]:
                futures.append(self._pool.submit(fn, lo, hi))
            submitted = True
            last = fn(*chunks[-1])
        except BaseException as e:  # noqa: BLE001 - re-raised after the workers
            error = e
        # A failed submit may have queued its chunk without returning a future
        # (ThreadPoolExecutor enqueues before starting a thread): not provable.
        settled = submitted
        try:
            _, pending = concurrent.futures.wait(futures, timeout=self.drain_timeout_s)
            # A chunk that never started can be cancelled; a running one cannot.
            settled = all([f.cancel() for f in pending]) and settled
        except BaseException as e:  # noqa: BLE001 - the wait itself failed
            settled = False
            error = error or e
        if not settled:
            raise _unsettled(error, "a gather worker may still be writing")
        for future in futures:
            if error is None and not future.cancelled() and future.exception():
                error = future.exception()
        if error is not None:
            raise error
        return [f.result() for f in futures] + [last]

    def close(self) -> None:
        """Stop the worker pools (the slots stay allocated)."""
        if self._early_pool is not None:
            # A stuck early worker (early gather disabled) must not hang close().
            self._early_pool.shutdown(
                wait=not self._early_disabled, cancel_futures=True
            )
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        if self._deadline is not None:
            # Never wait on a bounded call (it may be stuck on a device wait);
            # the worker is a daemon, so a stuck one does not block exit.
            self._deadline.stop()
        self._pool = self._early_pool = self._deadline = None
