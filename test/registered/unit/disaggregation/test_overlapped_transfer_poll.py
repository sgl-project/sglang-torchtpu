"""The decode's overlapped transfer poll (SGLANG_ENABLE_DISAGGREGATION_OVERLAP_TRANSFER_POLL).

Each scheduler iteration applies the transfer-status round issued on the
previous one and issues the next. Every rank must apply the same states to the
same requests, and a desync, a missing rank or an abort in between must never
leave a rank waiting in a collective or commit what the synchronous poll would
not.
"""

import multiprocessing
import os
import sys
import tempfile
import time
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch.distributed as dist

from sglang.srt.disaggregation import decode as decode_mod
from sglang.srt.disaggregation import utils as disagg_utils
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.utils import OverlappedTransferPoll
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

WORLD_SIZE = 4
CAPACITY = disagg_utils._POLL_REDUCE_CAPACITY
EXIT_OK = 0
EXIT_RAISED = 7
EXIT_COUNT_MISMATCH = 10
EXIT_IDENTITY_MISMATCH = 11
EXIT_TIMEOUT = 12
EXIT_WRONG_RESULT = 13

S, T, B, F = (
    int(KVPoll.Success),
    int(KVPoll.Transferring),
    int(KVPoll.Bootstrapping),
    int(KVPoll.Failed),
)


def _exit(code):
    # A normal exit joins gloo's worker threads, which never return while a
    # peer is missing from an in-flight collective.
    sys.stderr.flush()
    os._exit(code)


def _rank_main(rank, rendezvous, scenario, timeout_s, done, started):
    os.environ["SGLANG_DISAGGREGATION_POLL_ALLREDUCE_TIMEOUT"] = str(timeout_s)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=600),
    )
    poll = OverlappedTransferPoll(dist.group.WORLD)
    odd = WORLD_SIZE - 1
    entries = [SimpleNamespace(rid=f"r{i}") for i in range(3)]
    states = [S, S, S]
    if scenario == "agree" and rank == odd:
        states = [S, B, S]  # one rank's second transfer is behind
    keys = [e.rid for e in entries]
    snapshot = tuple(entries)
    if scenario == "count_mismatch" and rank == 0:
        snapshot, states, keys = snapshot[:2], states[:2], keys[:2]
    elif scenario == "identity_mismatch" and rank == 0:
        keys = list(reversed(keys))
    elif scenario == "mixed" and rank == 0:
        # Past the capacity on one rank: it reduces synchronously, its peers
        # issue; the fused collective has one length, so they still pair.
        snapshot = tuple(SimpleNamespace(rid=f"r{i}") for i in range(CAPACITY + 1))
        states, keys = [S] * len(snapshot), [e.rid for e in snapshot]
    elif scenario == "over_capacity":
        entries = [SimpleNamespace(rid=f"r{i}") for i in range(CAPACITY + 1)]
        snapshot, keys = tuple(entries), [e.rid for e in entries]
        states = [S] * len(entries)
        if rank == odd:
            states[-1] = B  # the one state past the fused capacity
    dist.barrier()
    if rank == 0:
        started.value = time.monotonic()
    try:
        if scenario == "never_issues" and rank == odd:
            time.sleep(1e9)
        if scenario == "quiesce" and rank == odd:
            time.sleep(1.5)  # within the bound
        if not poll.issue(snapshot, states, [None] * len(states), keys):
            reduced = poll.sync_round(states, [None] * len(states), keys)
            if scenario != "over_capacity":
                _exit(EXIT_WRONG_RESULT)  # a count mismatch must raise here
            if reduced != [S] * CAPACITY + [B] or poll.pending:
                print(
                    f"rank {rank}: reduced {reduced[-3:]}", file=sys.stderr, flush=True
                )
                _exit(EXIT_WRONG_RESULT)
            done.set()
            time.sleep(1e9)
        if scenario == "over_capacity":
            _exit(EXIT_WRONG_RESULT)  # past the capacity, nothing is issued
        if scenario == "abort":
            poll.note_abort(entries[1])  # the same iteration on every rank
        if scenario == "pause":
            time.sleep(timeout_s + 1)  # a pause longer than the round's bound
        if scenario == "quiesce":
            began = time.monotonic()
            poll.quiesce()
            if rank != odd and time.monotonic() - began < 1.0:
                _exit(EXIT_WRONG_RESULT)  # returned before the lagging peer issued
        applied = poll.apply(lambda entry: True)
    except RuntimeError as e:
        msg = str(e)
        code = (
            EXIT_COUNT_MISMATCH
            if "poll count differs" in msg
            else EXIT_IDENTITY_MISMATCH
            if "queues differ" in msg
            else EXIT_TIMEOUT
            if "did not complete within its bound" in msg
            else EXIT_RAISED
        )
        print(f"rank {rank}: {msg}", file=sys.stderr, flush=True)
        _exit(code)
    want = {
        "agree": [S, B, S],
        "abort": [S, T, S],
        "pause": [S, S, S],
        "quiesce": [S, S, S],
    }[scenario]
    got = [state for _, state in applied]
    if got != want or [e for e, _ in applied] != list(entries) or poll.pending:
        print(f"rank {rank}: applied {got}", file=sys.stderr, flush=True)
        _exit(EXIT_WRONG_RESULT)
    done.set()
    time.sleep(1e9)  # keep the gloo connections open, as a serving rank does


@unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
class TestOverlappedTransferPollRanks(CustomTestCase):
    def _run(self, scenario, timeout_s=30.0, wait_s=60.0, idle=()):
        """Per rank: exit code (None while lingering after success), and the
        seconds from the ranks' barrier; ranks in ``idle`` are not waited for."""
        ctx = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = os.path.join(tmp, "rendezvous")
            done = [ctx.Event() for _ in range(WORLD_SIZE)]
            started = ctx.Value("d", 0.0)
            procs = [
                ctx.Process(
                    target=_rank_main,
                    args=(r, rendezvous, scenario, timeout_s, done[r], started),
                )
                for r in range(WORLD_SIZE)
            ]
            start = time.monotonic()
            for p in procs:
                p.start()
            deadline = start + wait_s
            while time.monotonic() < deadline:
                if all(
                    d.is_set() or p.exitcode is not None or r in idle
                    for r, (d, p) in enumerate(zip(done, procs))
                ):
                    break
                time.sleep(0.2)
            elapsed = time.monotonic() - started.value  # since the barrier
            codes = [None if d.is_set() else p.exitcode for d, p in zip(done, procs)]
            for p in procs:
                p.kill()
                p.join()
        return codes, elapsed

    def test_ranks_apply_the_reduced_states_one_iteration_later(self):
        codes, _ = self._run("agree")
        self.assertEqual(codes, [None] * WORLD_SIZE)

    def test_count_mismatch_raises_on_every_rank_at_apply(self):
        codes, _ = self._run("count_mismatch")
        self.assertEqual(codes, [EXIT_COUNT_MISMATCH] * WORLD_SIZE)

    def test_identity_mismatch_raises_on_every_rank_at_apply(self):
        codes, _ = self._run("identity_mismatch")
        self.assertEqual(codes, [EXIT_IDENTITY_MISMATCH] * WORLD_SIZE)

    def test_a_rank_past_the_capacity_and_its_peers_all_raise(self):
        codes, _ = self._run("mixed")
        self.assertEqual(codes, [EXIT_COUNT_MISMATCH] * WORLD_SIZE)

    def test_a_queue_past_the_capacity_reduces_every_state_synchronously(self):
        codes, _ = self._run("over_capacity")
        self.assertEqual(codes, [None] * WORLD_SIZE)

    def test_a_rank_that_never_issues_makes_its_peers_raise_within_the_bound(self):
        timeout_s = 3.0
        codes, elapsed = self._run(
            "never_issues", timeout_s=timeout_s, wait_s=40.0, idle=(WORLD_SIZE - 1,)
        )
        self.assertEqual(codes[:-1], [EXIT_TIMEOUT] * (WORLD_SIZE - 1))
        self.assertIsNone(codes[-1])  # still asleep, killed by the harness
        self.assertLess(elapsed, timeout_s + 5)

    def test_an_abort_between_issue_and_apply_holds_back_its_success(self):
        codes, _ = self._run("abort")
        self.assertEqual(codes, [None] * WORLD_SIZE)

    def test_a_completed_round_survives_a_pause_longer_than_its_bound(self):
        codes, _ = self._run("pause", timeout_s=2.0)
        self.assertEqual(codes, [None] * WORLD_SIZE)

    def test_quiesce_waits_for_a_round_a_lagging_peer_completes(self):
        codes, _ = self._run("quiesce")
        self.assertEqual(codes, [None] * WORLD_SIZE)


class _Queue:
    """The transfer queue's surface the overlapped path reads."""

    def __init__(self, entries):
        self.entries = list(entries)

    def items(self):
        return list(self.entries)

    def __bool__(self):
        return bool(self.entries)


@unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
class TestMoveTransferredOverlapped(CustomTestCase):
    """DecodeTransferQueue._move_transferred_overlapped on one rank, with the
    conclusion stubbed: what is concluded, when, and with which states."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        if not dist.is_initialized():
            dist.init_process_group(
                "gloo",
                init_method=f"file://{os.path.join(cls._tmp.name, 'rdv')}",
                rank=0,
                world_size=1,
            )

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()
        cls._tmp.cleanup()

    def _queue(self, entries):
        q = decode_mod.DecodeTransferQueue.__new__(decode_mod.DecodeTransferQueue)
        q.queue = _Queue(entries)
        q.scheduler = SimpleNamespace(enable_decode_hicache=False)
        q.metadata_buffers = None
        q._overlap_poll = OverlappedTransferPoll(dist.group.WORLD)
        q.concluded = []

        def conclude(queue, polls, dst, rids_to_check=None):
            q.concluded.append(([e.req.rid for e in queue], list(polls)))
            done = [e for e, p in zip(queue, polls) if p in (S, F)]
            q.queue.entries = [e for e in q.queue.entries if e not in done]
            return [e.req for e, p in zip(queue, polls) if p == S], {}

        q._conclude_transfers = conclude
        return q

    @staticmethod
    def _entry(rid, state, receiver=None):
        receiver = receiver or SimpleNamespace(poll=lambda: state)
        return SimpleNamespace(req=SimpleNamespace(rid=rid), kv_receiver=receiver)

    def _move(self, q):
        with patch.object(decode_mod, "_apply_metadata_gate", lambda *a: None):
            return q._move_transferred_overlapped(dst=None)

    def test_success_is_committed_one_iteration_after_the_local_poll(self):
        a, b = self._entry("a", S), self._entry("b", T)
        q = self._queue([a, b])
        self.assertEqual(self._move(q), ([], {}))  # issues only
        self.assertEqual(q.concluded, [])
        self.assertIsNotNone(q._overlap_poll.pending)
        transferred, _ = self._move(q)
        self.assertEqual(q.concluded, [(["a", "b"], [S, T])])
        self.assertEqual(transferred, [a.req])
        self.assertEqual([e.req.rid for e in q._overlap_poll.pending.snapshot], ["b"])

    def test_removed_entries_are_skipped_and_new_ones_wait_a_round(self):
        quiesced = []
        released = SimpleNamespace(
            poll=lambda: F,
            group_failure_requires_drain=True,
            quiesce_group_failure=lambda: quiesced.append("a"),
            drained=lambda: True,
        )
        a, b = self._entry("a", F, released), self._entry("b", S)
        q = self._queue([a, b])
        self._move(q)
        c = self._entry("c", S)
        q.queue.entries = [b, c]  # a left, c was admitted since the issue
        self._move(q)
        self.assertEqual(q.concluded, [(["b", "c"], [S, T])])
        self.assertEqual(quiesced, [])  # a left receiver is not drain-gated
        self.assertEqual([e.req.rid for e in q._overlap_poll.pending.snapshot], ["c"])

    def test_an_empty_queue_issues_nothing(self):
        q = self._queue([])
        with patch.object(dist, "all_reduce") as all_reduce:
            self.assertEqual(self._move(q), ([], {}))
        all_reduce.assert_not_called()
        self.assertIsNone(q._overlap_poll.pending)

    def test_the_overlap_is_off_without_the_flag_or_on_unsupported_layouts(self):
        q = decode_mod.DecodeTransferQueue.__new__(decode_mod.DecodeTransferQueue)
        q.gloo_group = dist.group.WORLD
        q.enable_staging = False
        parallel = SimpleNamespace(pp_size=1)
        with patch.object(decode_mod, "get_parallel", lambda: parallel):
            for flag, check, staging, expect_on in (
                ("0", "1", False, False),
                ("1", "0", False, False),
                ("1", "1", True, False),
                ("1", "1", False, False),  # a one-rank group
            ):
                q.enable_staging = staging
                env = {
                    "SGLANG_ENABLE_DISAGGREGATION_OVERLAP_TRANSFER_POLL": flag,
                    "SGLANG_DISAGGREGATION_POLL_CHECK_COUNT": check,
                }
                with patch.dict(os.environ, env):
                    made = q._make_overlap_poll(None)
                self.assertEqual(made is not None, expect_on, (flag, check, staging))


if __name__ == "__main__":
    unittest.main()
