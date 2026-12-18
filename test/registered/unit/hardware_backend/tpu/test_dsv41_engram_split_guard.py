"""engram_split_guard.SplitStepGuard (CPU, no TPU): one rank's lockstep and
failure policy for the Engram split. These pin the single-rank contract a
multi-rank run builds on.

- rows(): a healthy ticket's rows pass through; any staging failure (an error,
  SlotQuarantinedError, StagingDeadlineError) never raises, aborts the ticket,
  returns the bucket's null rows and poisons the step's requests; interrupts
  abort and re-raise; the deadline is forwarded.
- Policy: a request's first poisoning -> requeue, its second -> abort;
  forget() resets a finished request.
- local_flag()/on_sync(): FLAG_FAILED until the next sync; FLAG_PERSISTENT at
  ``persistent_after`` consecutive failures; on_sync decides the same for the
  same flags on every rank, and a decided shutdown is sticky.
- Every event is logged on the site=engram_split_cut line as a bare word.
"""

import logging
import sys

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.models.deepseek_v41 import engram_split_guard as g
from sglang_tpu.models.deepseek_v41 import engram_split_staging as ess

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class Ticket:
    def __init__(self, rows="ROWS", error=None):
        self._rows, self._error = rows, error
        self.aborted = 0
        self.deadlines = []

    def rows(self, deadline_s=None):
        self.deadlines.append(deadline_s)
        if self._error is not None:
            raise self._error
        return self._rows

    def abort(self):
        self.aborted += 1


def _guard(**kw):
    kw.setdefault("null_rows", lambda t: ("NULL", t))
    return g.SplitStepGuard(**kw)


def test_healthy_rows_pass_through_and_reset_consecutive():
    guard = _guard(persistent_after=2)
    guard.rows(Ticket(error=RuntimeError("x")), step=1, padded_tokens=8)
    t = Ticket()
    assert guard.rows(t, step=2, padded_tokens=8, rids=["r"]) == ("ROWS", True)
    assert t.aborted == 0 and t.deadlines == [None]
    guard.rows(Ticket(error=RuntimeError("x")), step=3, padded_tokens=8)
    assert guard.local_flag() == g.FLAG_FAILED  # 1 consecutive, not 2
    assert guard.take_poisoned() == {}


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("gather failed"),
        ess.SlotQuarantinedError("quarantined"),
        ess.StagingDeadlineError("late"),
    ],
)
def test_failure_returns_null_rows_aborts_and_poisons(error, caplog):
    guard = _guard()
    t = Ticket(error=error)
    with caplog.at_level(logging.WARNING):
        rows, ok = guard.rows(t, step=5, padded_tokens=64, rids=["a", "b"], graph="g")
    assert (rows, ok) == (("NULL", 64), False)
    assert t.aborted == 1
    assert guard.take_poisoned() == {"a": g.REQUEUE, "b": g.REQUEUE}
    assert guard.take_poisoned() == {}  # cleared
    lines = [r.getMessage() for r in caplog.records]
    assert sum("site=engram_split_cut poisoned rid=a step=5" in m for m in lines) == 1
    assert sum("site=engram_split_cut requeued rid=b" in m for m in lines) == 1
    assert guard.stats.poisoned == 2 and guard.stats.requeued == 2


def test_second_poisoning_of_a_request_aborts_it_and_forget_resets():
    guard = _guard(persistent_after=10)
    fail = RuntimeError("x")
    guard.rows(Ticket(error=fail), step=1, padded_tokens=8, rids=["r", "s"])
    assert guard.take_poisoned() == {"r": g.REQUEUE, "s": g.REQUEUE}
    guard.forget("s")  # s finished in between
    guard.rows(Ticket(error=fail), step=2, padded_tokens=8, rids=["r", "s"])
    assert guard.take_poisoned() == {"r": g.ABORT, "s": g.REQUEUE}
    assert guard.stats.aborted == 1


def test_interrupt_aborts_the_ticket_and_reraises():
    guard = _guard()
    t = Ticket(error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        guard.rows(t, step=1, padded_tokens=8, rids=["r"])
    assert t.aborted == 1 and guard.take_poisoned() == {}


def test_abort_failure_is_swallowed_and_null_rows_still_returned():
    class BadAbort(Ticket):
        def abort(self):
            raise RuntimeError("abort failed")

    guard = _guard()
    assert (
        guard.rows(BadAbort(error=RuntimeError("x")), step=1, padded_tokens=8)[1]
        is False
    )


def test_deadline_is_forwarded():
    guard = _guard(deadline_s=0.25)
    t = Ticket()
    guard.rows(t, step=1, padded_tokens=8)
    assert t.deadlines == [0.25]


def test_flags_and_coordinated_shutdown_identical_on_every_rank(caplog):
    ranks = [_guard(persistent_after=2) for _ in range(4)]
    fail = RuntimeError("x")
    # Step 1: rank 2 fails; everyone else is healthy.
    for r, guard in enumerate(ranks):
        guard.rows(Ticket(error=fail if r == 2 else None), step=1, padded_tokens=8)
    flags = [guard.local_flag() for guard in ranks]
    assert flags == [0, 0, g.FLAG_FAILED, 0]
    decisions = {guard.on_sync(flags, step=2) for guard in ranks}
    assert decisions == {g.SyncDecision()}  # transient: continue
    assert [guard.local_flag() for guard in ranks] == [0, 0, 0, 0]  # reset by the sync
    # Steps 2: rank 2 fails again -> persistent at the next sync, same boundary everywhere.
    for r, guard in enumerate(ranks):
        guard.rows(Ticket(error=fail if r == 2 else None), step=2, padded_tokens=8)
    flags = [guard.local_flag() for guard in ranks]
    assert flags[2] == g.FLAG_FAILED | g.FLAG_PERSISTENT
    with caplog.at_level(logging.ERROR):
        decisions = [guard.on_sync(flags, step=3) for guard in ranks]
    assert len(set(decisions)) == 1
    d = decisions[0]
    assert d.shutdown and d.at_step == 3 and "ranks [2]" in d.reason
    assert (
        sum(
            "site=engram_split_cut shutdown step=3" in r.getMessage()
            for r in caplog.records
        )
        == 4
    )
    # Sticky: a later sync returns the same decision.
    assert all(guard.on_sync([0, 0, 0, 0], step=4) == d for guard in ranks)
    assert all(guard.stats.shutdown == 1 for guard in ranks)


def test_idle_rank_failure_counts_toward_persistence():
    guard = _guard(persistent_after=1)
    rows, ok = guard.rows(
        Ticket(error=RuntimeError("x")), step=1, padded_tokens=8, rids=[]
    )
    assert not ok and guard.take_poisoned() == {}
    assert guard.local_flag() == g.FLAG_FAILED | g.FLAG_PERSISTENT


def test_persistent_after_must_be_positive():
    with pytest.raises(ValueError):
        _guard(persistent_after=0)


def test_failure_before_a_ticket_counts_toward_persistence():
    """Two quarantined slots make the third begin() raise; that
    failure must still advance persistence and return null rows."""
    guard = _guard(persistent_after=3)
    fail = ess.StagingDeadlineError("late")
    for step in (1, 2):
        assert (
            guard.rows(Ticket(error=fail), step=step, padded_tokens=8, rids=["r"])[1]
            is False
        )
    rows = guard.failed(
        RuntimeError("both slots of bucket 8 are quarantined"),
        step=3,
        padded_tokens=8,
        rids=["r"],
    )
    assert rows == ("NULL", 8)
    assert guard.local_flag() == g.FLAG_FAILED | g.FLAG_PERSISTENT
    assert guard.take_poisoned() == {"r": g.ABORT}  # third poisoning of r
    assert guard.stats.steps == 3 and guard.stats.failed_steps == 3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
