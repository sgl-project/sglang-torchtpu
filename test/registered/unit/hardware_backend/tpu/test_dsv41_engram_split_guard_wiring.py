"""SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD wiring (CPU, no TPU): v1, abort-only.

Model side (compile_policy._guarded_split_step):
- every call runs the head and then the tail, whether begin() raises, rows()
  raises, or staging succeeds;
- a failure binds the bucket's null rows for the tail, records the step for the
  scheduler (take_step_failure), and records no consumer; success records the
  consumer and leaves no failure mark;
- an exception from the head aborts the ticket and propagates.
Scheduler side (sglang_tpu.hooks.engram_split_guard):
- run_batch: a failed step marks every request of the batch and of a mixed
  step's verify part skip_radix_cache_insert + discarded with a 503
  FINISH_ABORT, makes a chunked request the pending chunked abort, and tags the
  result; a healthy step changes nothing;
- process_batch_result: each poisoned request still in the batch is aborted
  through the retirer with checkpoint=False before the original runs; a
  request already gone is skipped; one 'aborted' line per request;
- the persistent count sets gracefully_exit (the MLP-sync shutdown vote) once,
  with one 'shutdown' line;
- hook_specs registers nothing with the env off.
"""

import logging
import sys
from types import SimpleNamespace

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import engram_split_guard as g
from sglang_tpu.models.deepseek_v41 import engram_split_staging as ess

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


# -- model side ----------------------------------------------------------------


class FakeTicket:
    def __init__(self, error=None):
        self.error = error
        self.aborted = self.consumed = 0

    def rows(self, deadline_s=None):
        if self.error is not None:
            raise self.error
        return "ROWS"

    def abort(self):
        self.aborted += 1

    def record_consumer(self, consumer):
        self.consumed += 1

    def consumer_failed(self):
        self.consumer_failures = getattr(self, "consumer_failures", 0) + 1


class FakeStaging:
    def __init__(self, ticket=None, begin_error=None):
        self.ticket, self.begin_error = ticket, begin_error
        self.buckets = [8]

    def begin(self, ids, padded_tokens):
        if self.begin_error is not None:
            raise self.begin_error
        return self.ticket

    def null_rows(self, padded):
        return ("NULL", padded)

    def make_consumer_event(self):
        return None


def _run_step(monkeypatch, staging, head_error=None, tail_error=None):
    from sglang_tpu.models.deepseek_v41 import compile_policy as cp

    calls = []

    def head(*a, **k):
        calls.append("head")
        if head_error is not None:
            raise head_error

    def tail(*a, **k):
        calls.append("tail")
        if tail_error is not None:
            raise tail_error
        return "OUT"

    bound = []
    monkeypatch.setattr(
        cp,
        "_with_cut_rows",
        lambda index, rows, run, *a, **k: (bound.append(rows), run())[1],
    )
    monkeypatch.setattr(cp, "_log_split_staging", lambda staging: None)
    monkeypatch.setattr(
        cp, "_split_timing", lambda staging: SimpleNamespace(observe=lambda *a: None)
    )
    guard = g.SplitStepGuard(null_rows=staging.null_rows, persistent_after=3)
    g.take_step_failure()
    out = cp._guarded_split_step(
        guard, staging, 1, "IDS", 8, head, tail, "graph", (), {}
    )
    return out, calls, bound, guard


def test_healthy_step_runs_head_tail_with_staged_rows(monkeypatch):
    ticket = FakeTicket()
    out, calls, bound, _ = _run_step(monkeypatch, FakeStaging(ticket))
    assert out == "OUT" and calls == ["head", "tail"] and bound == ["ROWS"]
    assert ticket.consumed == 1 and ticket.aborted == 0
    assert g.take_step_failure() is None


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("gather"),
        ess.SlotQuarantinedError("q"),
        ess.StagingDeadlineError("late"),
    ],
)
def test_failed_rows_still_runs_the_tail_on_null_rows(monkeypatch, error):
    ticket = FakeTicket(error=error)
    out, calls, bound, guard = _run_step(monkeypatch, FakeStaging(ticket))
    assert calls == ["head", "tail"] and bound == [("NULL", 8)]
    assert ticket.consumed == 0 and ticket.aborted == 1
    assert type(error).__name__ in g.take_step_failure()
    assert guard.stats.failed_steps == 1


def test_failed_begin_still_runs_head_and_tail(monkeypatch):
    staging = FakeStaging(begin_error=RuntimeError("both slots quarantined"))
    out, calls, bound, guard = _run_step(monkeypatch, staging)
    assert calls == ["head", "tail"] and bound == [("NULL", 8)]
    assert "both slots quarantined" in g.take_step_failure()


def test_head_error_aborts_the_ticket_and_propagates(monkeypatch):
    ticket = FakeTicket()
    with pytest.raises(ValueError):
        _run_step(monkeypatch, FakeStaging(ticket), head_error=ValueError("head"))
    assert ticket.aborted == 1


# -- scheduler side ------------------------------------------------------------


class Req:
    def __init__(self, rid):
        self.rid = rid
        self.skip_radix_cache_insert = False
        self.discard_output_reason = None
        self.done = False

    def finished(self):
        return self.done

    def request_discard(self, reason):
        self.discard_output_reason = reason


class Retirer:
    def __init__(self, scheduler):
        self.scheduler, self.calls = scheduler, []

    def abort(self, req, *, reason=None, finished_reason=None, checkpoint=False):
        self.calls.append((req.rid, reason, finished_reason, checkpoint))
        self.scheduler.running.discard(req)
        if req in self.scheduler.waiting_queue:
            self.scheduler.waiting_queue.remove(req)
        req.done = True


class Scheduler:
    def __init__(self, reqs, chunked=None):
        self.running = set(reqs)
        self.waiting_queue = []
        self.chunked_req = chunked
        self._pending_chunked_abort_req = None
        self.gracefully_exit = False
        self.request_retirer = Retirer(self)

    def still_in_batch(self, req):
        return req in self.running


def _hooks():
    from sglang_tpu.hooks import engram_split_guard as hooks

    return hooks


def test_run_batch_hook_marks_a_failed_step(caplog):
    hooks = _hooks()
    reqs = [Req("a"), Req("b")]
    mixed = Req("m")
    batch = SimpleNamespace(
        reqs=reqs, forward_iter=7, mixed_verify_batch=SimpleNamespace(reqs=[mixed])
    )
    sched = Scheduler(reqs + [mixed], chunked=reqs[1])
    result = SimpleNamespace()
    g.take_step_failure()
    g.register(None)

    def original(scheduler, batch):
        g.note_step_failure("RuntimeError: gather")
        return result

    with caplog.at_level(logging.ERROR):
        out = hooks.guarded_run_batch(original, sched, batch)
    assert out is result
    for r in reqs + [mixed]:
        assert r.skip_radix_cache_insert
        assert r.discard_output_reason.status_code == 503
        assert "no token from the step was kept" in r.discard_output_reason.message
    assert sched._pending_chunked_abort_req is reqs[1]
    step, reason, poisoned = result._engram_split_poisoned
    assert step == 7 and poisoned == reqs + [mixed]
    assert any(
        "site=engram_split_cut poisoned_step step=7 requests=3" in r.getMessage()
        for r in caplog.records
    )
    assert g.take_step_failure() is None  # consumed


def test_run_batch_hook_leaves_a_healthy_step_alone():
    hooks = _hooks()
    reqs = [Req("a")]
    batch = SimpleNamespace(reqs=reqs, forward_iter=1, mixed_verify_batch=None)
    sched = Scheduler(reqs)
    result = SimpleNamespace()
    g.take_step_failure()
    g.register(None)
    hooks.guarded_run_batch(lambda s, b: result, sched, batch)
    assert not reqs[0].skip_radix_cache_insert and reqs[0].discard_output_reason is None
    assert not hasattr(result, "_engram_split_poisoned")
    assert sched._pending_chunked_abort_req is None and not sched.gracefully_exit


def test_process_hook_aborts_poisoned_requests_without_checkpoint(caplog):
    hooks = _hooks()
    a, b, gone = Req("a"), Req("b"), Req("gone")
    sched = Scheduler([a, b])  # 'gone' already left the batch
    result = SimpleNamespace(
        _engram_split_poisoned=(9, "RuntimeError: x", [a, b, gone])
    )
    seen = []

    def original(scheduler, batch, result):
        # The original runs after the aborts: the poisoned rows are no longer in the batch.
        seen.append([scheduler.still_in_batch(r) for r in (a, b)])
        return "processed"

    with caplog.at_level(logging.ERROR):
        out = hooks.guarded_process_batch_result(original, sched, "BATCH", result)
    assert out == "processed" and seen == [[False, False]]
    assert [c[0] for c in sched.request_retirer.calls] == ["a", "b"]
    assert all(c[3] is False for c in sched.request_retirer.calls)  # checkpoint=False
    assert all(c[1].status_code == 503 for c in sched.request_retirer.calls)
    assert sched.request_retirer.calls[0][2]["type"] == "abort"
    assert a.skip_radix_cache_insert and b.skip_radix_cache_insert
    lines = [r.getMessage() for r in caplog.records]
    assert (
        sum(
            "site=engram_split_cut aborted rid=a step=9 where=batch" in m for m in lines
        )
        == 1
    )
    assert not any("rid=gone" in m for m in lines)


def test_process_hook_passes_unmarked_results_through():
    hooks = _hooks()
    sched = Scheduler([])
    assert (
        hooks.guarded_process_batch_result(
            lambda s, b, r: "ok", sched, "BATCH", SimpleNamespace()
        )
        == "ok"
    )
    assert sched.request_retirer.calls == []


def test_persistent_failure_votes_shutdown_at_the_next_ingest(caplog):
    """gracefully_exit must be set before an MLP-sync gather
    (top of the next iteration), not after this iteration's gather; poisoned
    requests still owed an abort get it first."""
    hooks = _hooks()
    hooks._PENDING_SHUTDOWN[0] = None
    hooks._SHUTDOWN_LOGGED[0] = False
    hooks._OUTSTANDING.clear()
    guard = g.SplitStepGuard(null_rows=lambda t: None, persistent_after=2)
    guard.failed(RuntimeError("x"), step=1, padded_tokens=8)
    g.register(guard)
    owed = Req("owed")
    sched = Scheduler([owed])
    batch = SimpleNamespace(reqs=[owed], forward_iter=3, mixed_verify_batch=None)
    g.take_step_failure()

    def failing(scheduler, batch):
        guard.failed(RuntimeError("y"), step=2, padded_tokens=8)  # 2nd consecutive
        return SimpleNamespace()

    hooks.guarded_run_batch(failing, sched, batch)
    assert sched.gracefully_exit is False  # not after this iteration's gather
    with caplog.at_level(logging.ERROR):
        hooks.guarded_ingest_requests(lambda s: None, sched)
        hooks.guarded_ingest_requests(lambda s: None, sched)
    assert sched.gracefully_exit is True
    assert [c[0] for c in sched.request_retirer.calls] == ["owed"]
    lines = [r.getMessage() for r in caplog.records]
    assert sum("site=engram_split_cut shutdown step=3" in m for m in lines) == 1
    g.register(None)
    hooks._PENDING_SHUTDOWN[0] = None


def test_a_retracted_poisoned_request_is_aborted_from_the_waiting_queue(caplog):
    """A retraction before the result is processed moved the
    request to the waiting queue; it must still be aborted (not re-prefilled)."""
    hooks = _hooks()
    req = Req("r")
    sched = Scheduler([])
    sched.waiting_queue.append(req)
    result = SimpleNamespace(_engram_split_poisoned=(4, "RuntimeError: x", [req]))
    with caplog.at_level(logging.ERROR):
        hooks.guarded_process_batch_result(lambda s, b, r: None, sched, "B", result)
    assert (
        sched.request_retirer.calls[0][0] == "r"
        and sched.request_retirer.calls[0][3] is False
    )
    assert req not in sched.waiting_queue
    assert any(
        "aborted rid=r step=4 where=waiting" in r.getMessage() for r in caplog.records
    )


def test_streaming_sessions_are_refused_while_the_guard_is_on(monkeypatch):
    hooks = _hooks()
    import sglang.srt.runtime_context as rc

    monkeypatch.setattr(
        rc,
        "get_parallel",
        lambda: SimpleNamespace(pp_rank=0, tp_rank=0, attn_cp_rank=0),
    )
    called = []
    out = hooks.guarded_open_session(
        lambda s, r: called.append(r),
        "SCHED",
        SimpleNamespace(streaming=True, session_id="s1"),
    )
    assert out.success is False and out.session_id == "s1" and called == []
    plain = SimpleNamespace(streaming=False, session_id="s2")
    hooks.guarded_open_session(lambda s, r: called.append(r), "SCHED", plain)
    assert called == [plain]


def test_hook_specs_empty_with_the_env_off():
    hooks = _hooks()
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD.override(False):
        assert hooks.hook_specs() == []
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD.override(True):
        names = [spec[0] for spec in hooks.hook_specs()]
    assert names == [
        "sglang.srt.managers.scheduler.Scheduler.run_batch",
        "sglang.srt.managers.scheduler.Scheduler.process_batch_result",
        "sglang.srt.managers.scheduler.Scheduler.ingest_requests",
        "sglang.srt.managers.scheduler.Scheduler.open_session",
        "sglang.srt.managers.scheduler_components.invariant_checker."
        "SchedulerInvariantChecker._check_idle_pools",
        "sglang.srt.managers.scheduler.Scheduler.run_event_loop",
    ]


def test_a_failure_recorded_outside_run_batch_never_poisons_a_step(caplog):
    hooks = _hooks()
    reqs = [Req("a")]
    batch = SimpleNamespace(reqs=reqs, forward_iter=1, mixed_verify_batch=None)
    sched = Scheduler(reqs)
    result = SimpleNamespace()
    g.register(None)
    g.note_step_failure("RuntimeError: from a warmup forward")
    with caplog.at_level(logging.WARNING):
        hooks.guarded_run_batch(lambda s, b: result, sched, batch)
    assert not reqs[0].skip_radix_cache_insert and not hasattr(
        result, "_engram_split_poisoned"
    )
    assert any("stale_failure_dropped" in r.getMessage() for r in caplog.records)


def test_idle_accounting_line_is_rate_limited(caplog):
    hooks = _hooks()
    hooks._IDLE_LAST_LOG[0] = float("-inf")
    with caplog.at_level(logging.INFO):
        for _ in range(1000):
            hooks.logged_check_idle_pools(lambda c: None, "CHECKER")
    assert (
        sum("kv_accounting phase=idle" in r.getMessage() for r in caplog.records) == 1
    )


def test_coordinated_shutdown_fails_the_event_loop_to_stop_the_server():
    hooks = _hooks()
    hooks._SHUTDOWN_APPLIED[0] = False
    assert hooks.guarded_run_event_loop(lambda s: "done", "S") == "done"
    hooks._SHUTDOWN_APPLIED[0] = True
    with pytest.raises(RuntimeError, match="persistent host staging failure"):
        hooks.guarded_run_event_loop(lambda s: None, "S")
    hooks._SHUTDOWN_APPLIED[0] = False


def test_chunked_poisoned_request_is_logged_as_aborted(caplog):
    hooks = _hooks()
    chunk = Req("c")
    batch = SimpleNamespace(reqs=[chunk], forward_iter=11, mixed_verify_batch=None)
    sched = Scheduler([chunk], chunked=chunk)
    g.take_step_failure()
    g.register(None)

    def run(scheduler, batch):
        g.note_step_failure("RuntimeError: injected")
        return SimpleNamespace()

    with caplog.at_level(logging.ERROR):
        hooks.guarded_run_batch(run, sched, batch)
    assert sched._pending_chunked_abort_req is chunk
    assert any(
        "aborted rid=c step=11 where=chunked" in r.getMessage() for r in caplog.records
    )


def test_tail_error_releases_the_staged_ticket_and_propagates(monkeypatch):
    """Queuing the tail raised after rows() returned: the ticket is released
    (consumer_failed: quarantined) instead of keeping its slot forever."""
    ticket = FakeTicket()
    with pytest.raises(ValueError):
        _run_step(monkeypatch, FakeStaging(ticket), tail_error=ValueError("tail"))
    assert ticket.consumer_failures == 1 and ticket.consumed == 0


def test_tail_error_after_a_failed_rows_does_not_release_twice(monkeypatch):
    ticket = FakeTicket(error=RuntimeError("gather"))
    with pytest.raises(ValueError):
        _run_step(monkeypatch, FakeStaging(ticket), tail_error=ValueError("tail"))
    assert ticket.aborted == 1 and not hasattr(ticket, "consumer_failures")


def test_an_exhausted_bucket_is_persistent_at_once(caplog):
    """Two isolated misses can quarantine both slots of a bucket while other
    buckets keep succeeding (resetting the consecutive count): a bucket with no
    usable slot is persistent immediately, and the scheduler hook votes the
    coordinated shutdown with that reason."""
    hooks = _hooks()
    hooks._PENDING_SHUTDOWN[0] = None
    hooks._SHUTDOWN_LOGGED[0] = False
    hooks._OUTSTANDING.clear()
    guard = g.SplitStepGuard(null_rows=lambda t: ("NULL", t), persistent_after=3)
    guard.failed(RuntimeError("held"), step=1, padded_tokens=8)
    guard.rows(FakeTicket(), step=2, padded_tokens=16)  # another bucket succeeds
    assert not guard.should_shutdown()
    with caplog.at_level(logging.ERROR):
        rows = guard.failed(
            ess.BucketExhaustedError("every slot of bucket 8"), step=3, padded_tokens=8
        )
    assert rows == ("NULL", 8)
    assert guard.should_shutdown() and guard.local_flag() & g.FLAG_PERSISTENT
    assert "bucket 8 has no usable staging slot" in guard.shutdown_reason()
    assert any(
        "bucket_exhausted step=3 bucket=8" in r.getMessage() for r in caplog.records
    )
    # A later success does not clear it.
    guard.rows(FakeTicket(), step=4, padded_tokens=16)
    assert guard.should_shutdown()
    g.register(guard)
    sched = Scheduler([])
    batch = SimpleNamespace(reqs=[], forward_iter=5, mixed_verify_batch=None)
    hooks.guarded_run_batch(lambda s, b: SimpleNamespace(), sched, batch)
    assert "no usable staging slot" in hooks._PENDING_SHUTDOWN[0][1]
    hooks.guarded_ingest_requests(lambda s: None, sched)
    assert sched.gracefully_exit is True
    g.register(None)
    hooks._PENDING_SHUTDOWN[0] = None


def test_one_ranks_guard_shutdown_stops_every_dp_rank_at_one_boundary(monkeypatch):
    """Process-local guard state, cluster-wide stop: rank 3's persistent failure
    sets only its own gracefully_exit (guarded_ingest_requests, top of the
    iteration); that iteration's MLP-sync gather carries the vote
    (DPShutdownVote via the real SchedulerDPAttnAdapter.prepare_mlp_sync_batch) and every
    other DP rank runs Scheduler.handle_peer_shutdown in the same gather, so all
    8 leave the event loop at the same step boundary ("Scheduler exiting with
    its DP peers" on every rank)."""
    from sglang.srt.managers import scheduler as core_scheduler
    from sglang.srt.managers.scheduler_components import dp_attn

    hooks = _hooks()
    world = 8
    scheds = [Scheduler([]) for _ in range(world)]
    # Rank 3's guard reached its persistent count; the hook's state is per process,
    # so only rank 3's process holds a pending shutdown.
    hooks._PENDING_SHUTDOWN[0] = (7, "3 consecutive failing split steps on this rank")
    hooks._SHUTDOWN_LOGGED[0] = False
    hooks._OUTSTANDING.clear()
    hooks.guarded_ingest_requests(lambda s: None, scheds[3])
    hooks._PENDING_SHUTDOWN[0] = None
    assert [s.gracefully_exit for s in scheds] == [r == 3 for r in range(world)]

    # One MLP-sync gather: each rank's vote, OR-ed across ranks.
    votes = [s.gracefully_exit for s in scheds]

    def gather(*args, shutdown_vote=None, **kwargs):
        shutdown_vote.any = any(votes)
        return None

    monkeypatch.setattr(dp_attn, "prepare_mlp_sync_batch_raw", gather)
    monkeypatch.setattr(dp_attn, "cuda_graph_fully_disabled", lambda: True)
    monkeypatch.setattr(dp_attn, "require_mlp_tp_gather", lambda **k: False)
    monkeypatch.setattr(
        dp_attn,
        "get_schedule",
        lambda: SimpleNamespace(disable_overlap_schedule=False),
    )
    monkeypatch.setattr(
        dp_attn, "get_parallel", lambda: SimpleNamespace(dwdp_size=1, num_dp_ranks=8)
    )
    for rank, sched in enumerate(scheds):
        adapter = object.__new__(dp_attn.SchedulerDPAttnAdapter)
        for name, value in dict(
            spec_algorithm=SimpleNamespace(
                is_eagle=lambda: False, is_standalone=lambda: False
            ),
            model_runner=None,
            offload_tags=set(),
            sync_wait_carry=dp_attn.DPSyncWaitCarry(),
            get_shutting_down=lambda s=sched: s.gracefully_exit,
            on_peer_shutdown=lambda s=sched: (
                core_scheduler.Scheduler.handle_peer_shutdown(s)
            ),
            get_drain_state=lambda: 0,
            on_drain_rows=None,
            shutdown_vote_sent=dp_attn.DPShutdownVoteSent(),
        ).items():
            object.__setattr__(adapter, name, value)
        adapter.prepare_mlp_sync_batch(None)
    assert all(s.gracefully_exit for s in scheds)


@pytest.mark.parametrize("where", ["event", "record"])
def test_consumer_recording_failure_in_the_guarded_step_keeps_the_ranks_in_step(
    monkeypatch, where
):
    """After the tail ran on every rank, make_consumer_event() / record_consumer()
    failing quarantines the slot (consumer_failed) and the step returns its
    output instead of failing this rank alone; an event failure falls back to
    recording the output tensors."""
    ticket = FakeTicket()
    staging = FakeStaging(ticket)
    if where == "event":
        calls = []

        def boom():
            calls.append(1)
            if len(calls) == 2:  # the consumer event (the first is behind the head)
                raise RuntimeError("event failed")
            return None

        staging.make_consumer_event = boom
        out, run_calls, bound, guard = _run_step(monkeypatch, staging)
        assert out == "OUT" and ticket.consumed == 1  # recorded the output instead
        assert not hasattr(ticket, "consumer_failures")
    else:

        def boom_record(consumer):
            raise RuntimeError("record failed")

        ticket.record_consumer = boom_record
        out, run_calls, bound, guard = _run_step(monkeypatch, staging)
        assert out == "OUT" and ticket.consumer_failures == 1


def test_head_done_event_failure_in_the_guarded_step_still_runs_the_tail(monkeypatch):
    """The event behind the head is timing only: its failure is contained, the
    tail runs on the staged rows and the consumer is recorded (no rank skips the
    tail its peers enter)."""
    ticket = FakeTicket()
    staging = FakeStaging(ticket)
    calls = []

    def first_fails():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("event failed")
        return None

    staging.make_consumer_event = first_fails
    out, run_calls, bound, guard = _run_step(monkeypatch, staging)
    assert out == "OUT" and run_calls == ["head", "tail"] and bound == ["ROWS"]
    assert ticket.consumed == 1 and ticket.aborted == 0


def test_a_rows_failure_that_quarantines_the_last_slot_is_persistent_at_once():
    """A failed rows() whose quarantine leaves the bucket with no usable slot:
    the guard is persistent in that same step (not only at the next begin()
    refusal); a failure that leaves a slot is not."""

    class LastSlotTicket(FakeTicket):
        def __init__(self, error, exhausted):
            super().__init__(error=error)
            self.exhausted = exhausted

        def bucket_exhausted(self):
            return self.exhausted

    guard = g.SplitStepGuard(null_rows=lambda t: ("NULL", t), persistent_after=3)
    rows, ok = guard.rows(
        LastSlotTicket(ess.StagingDeadlineError("late"), False), step=1, padded_tokens=8
    )
    assert not ok and not guard.should_shutdown()
    rows, ok = guard.rows(
        LastSlotTicket(ess.SlotQuarantinedError("q"), True), step=2, padded_tokens=8
    )
    assert rows == ("NULL", 8) and not ok
    assert guard.should_shutdown() and guard.local_flag() & g.FLAG_PERSISTENT
    assert "bucket 8 has no usable staging slot" in guard.shutdown_reason()
    g.take_step_failure()


def test_timing_observe_failure_in_the_guarded_step_aborts_the_ticket(monkeypatch):
    """observe() runs after rows() returned and before the tail: its failure
    aborts the ticket (the tail has not read the rows)."""
    from sglang_tpu.models.deepseek_v41 import compile_policy as cp

    ticket = FakeTicket()

    def boom(*a, **k):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        monkeypatch.setattr(
            cp, "_split_timing", lambda staging: SimpleNamespace(observe=boom)
        )
        guard = g.SplitStepGuard(null_rows=lambda t: ("NULL", t), persistent_after=3)
        monkeypatch.setattr(cp, "_log_split_staging", lambda staging: None)
        cp._guarded_split_step(
            guard,
            FakeStaging(ticket),
            1,
            "IDS",
            8,
            lambda *a, **k: None,
            lambda *a, **k: "OUT",
            "graph",
            (),
            {},
        )
    assert ticket.aborted == 1 and ticket.consumed == 0


class _RaisingHandler(logging.Handler):
    def emit(self, record):
        raise RuntimeError("log handler failed")


def test_a_raising_log_handler_never_stops_the_null_row_tail():
    """Guard diagnostics are contained: with a raising log handler a failed
    rows() still returns the null rows, counts the failure and (on the last
    slot) marks the bucket exhausted, so every rank still runs the tail."""

    class LastSlotTicket(FakeTicket):
        def bucket_exhausted(self):
            return True

    guard = g.SplitStepGuard(null_rows=lambda t: ("NULL", t), persistent_after=3)
    handler = _RaisingHandler()
    log = logging.getLogger(g.__name__)
    log.addHandler(handler)
    old_raise, logging.raiseExceptions = logging.raiseExceptions, True
    try:
        rows, ok = guard.rows(
            LastSlotTicket(error=ess.SlotQuarantinedError("q")),
            step=1,
            padded_tokens=8,
            rids=["r1"],
        )
    finally:
        log.removeHandler(handler)
        logging.raiseExceptions = old_raise
    assert rows == ("NULL", 8) and not ok
    assert guard.stats.failed_steps == 1 and guard.should_shutdown()
    g.take_step_failure()
    guard.take_poisoned()


def test_a_failing_cleanup_never_replaces_the_original_error(monkeypatch):
    """A head failure whose ticket abort raises: the head's own error
    propagates (the cleanup failure is logged, not raised over it)."""

    class AbortRaises(FakeTicket):
        def abort(self):
            self.aborted += 1
            raise RuntimeError("cleanup failed")

    ticket = AbortRaises()
    with pytest.raises(ValueError, match="head"):
        _run_step(monkeypatch, FakeStaging(ticket), head_error=ValueError("head"))
    assert ticket.aborted == 1


def test_timing_observe_exception_in_the_guarded_step_still_runs_the_tail(monkeypatch):
    from sglang_tpu.models.deepseek_v41 import compile_policy as cp

    ticket = FakeTicket()

    def boom(*a, **k):
        raise RuntimeError("observe failed")

    monkeypatch.setattr(
        cp, "_split_timing", lambda staging: SimpleNamespace(observe=boom)
    )
    monkeypatch.setattr(cp, "_log_split_staging", lambda staging: None)
    monkeypatch.setattr(cp, "_with_cut_rows", lambda index, rows, run, *a, **k: run())
    guard = g.SplitStepGuard(null_rows=lambda t: ("NULL", t), persistent_after=3)
    out = cp._guarded_split_step(
        guard,
        FakeStaging(ticket),
        1,
        "IDS",
        8,
        lambda *a, **k: None,
        lambda *a, **k: "OUT",
        "graph",
        (),
        {},
    )
    assert out == "OUT" and ticket.consumed == 1 and ticket.aborted == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
