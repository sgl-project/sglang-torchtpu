"""Transfer-status polling must fail, not hang, when attention ranks diverge.

The prefill scheduler MIN-reduces every queued request's KV-transfer status
across its attention TP/CP ranks on each loop iteration. A rank that never
reaches that collective (blocked in a native poll, holding a lock) or that
reaches it with a different number of requests parks every peer in the gloo
all_reduce until the CPU group's multi-hour timeout; forwards stop, nothing
is logged, and health endpoints that bypass generation keep answering.
"""

import multiprocessing
import os
import sys
import tempfile
import time
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.disaggregation import utils as disagg_utils
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.utils import poll_and_all_reduce_attn_cp_tp_group
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=225, suite="base-a-test-cpu")

WORLD_SIZE = 4
EXIT_COMPLETED = 0
EXIT_RAISED = 7
EXIT_POLL_RAISED = 8
EXIT_WRONG_RESULT = 9
EXIT_COUNT_MISMATCH = 10
CAPACITY = disagg_utils._POLL_REDUCE_CAPACITY
LONG_QUEUE = CAPACITY + 44


class _Poller:
    def __init__(self, state=KVPoll.WaitingForInput, block=False, raise_=False):
        self._state = state
        self._block = block
        self._raise = raise_

    def poll(self):
        if self._block:
            time.sleep(1e9)
        if self._raise:
            raise RuntimeError("native poll failed")
        return self._state


def _rank_main(
    rank, rendezvous, ready, done, scenario, reduce_timeout_s, check_count, linger
):
    os.environ["SGLANG_DISAGGREGATION_POLL_ALLREDUCE_TIMEOUT"] = str(reduce_timeout_s)
    os.environ["SGLANG_DISAGGREGATION_POLL_CHECK_COUNT"] = "1" if check_count else "0"
    # Mirrors production, where the CPU group's own timeout is hours.
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=600),
    )
    long_queue = scenario in (
        "long",
        "long_mismatch",
        "crossing_mismatch",
        "grid_mismatch",
    )
    pollers = [_Poller() for _ in range(LONG_QUEUE if long_queue else 3)]
    odd_rank = WORLD_SIZE - 1
    expected = None
    if scenario == "blocked" and rank == odd_rank:
        pollers[1] = _Poller(block=True)
    elif scenario == "raise" and rank == odd_rank:
        pollers[1] = _Poller(raise_=True)
    elif scenario in ("mismatch", "long_mismatch") and rank == 0:
        pollers.pop()
    elif scenario == "crossing_mismatch" and rank == 0:
        # Below the capacity on one rank, above it on the others.
        del pollers[CAPACITY // 2 :]
    elif scenario == "grid_mismatch":
        # At the capacity everywhere but rank 0, one past it there.
        del pollers[CAPACITY + (1 if rank == 0 else 0) :]
    if scenario in ("none", "long"):
        # One rank lags on a request inside the fused slots and, on a long
        # queue, one past them: every rank must see that rank's state there.
        late = [1] if scenario == "none" else [1, LONG_QUEUE - 20]
        if rank == odd_rank:
            for i in late:
                pollers[i] = _Poller(state=KVPoll.Bootstrapping)
        expected = [
            int(KVPoll.Bootstrapping if i in late else KVPoll.WaitingForInput)
            for i in range(len(pollers))
        ]
    # One CP rank per TP rank, as in the incident topology; new_group is itself
    # a collective, so every rank creates every singleton.
    singletons = [dist.new_group([r]) for r in range(WORLD_SIZE)]
    # A 2x2 TP x CP grid: TP pairs {0, 1}, {2, 3}; CP pairs {0, 2}, {1, 3}.
    tp_pairs = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    cp_pairs = [dist.new_group([0, 2]), dist.new_group([1, 3])]
    if scenario == "grid_mismatch":
        cp_group, tp_group = cp_pairs[rank % 2], tp_pairs[rank // 2]
    else:
        cp_group, tp_group = singletons[rank], dist.group.WORLD
    dist.barrier()
    ready.set()
    try:
        polls = poll_and_all_reduce_attn_cp_tp_group(pollers, cp_group, tp_group)
    except RuntimeError as e:
        if "native poll failed" in str(e):
            code = EXIT_POLL_RAISED
        elif "poll count differs" in str(e):
            code = EXIT_COUNT_MISMATCH
        else:
            code = EXIT_RAISED
        print(f"rank {rank}: {e}", file=sys.stderr, flush=True)
        sys.exit(code)
    if expected is not None and [int(p) for p in polls] != expected:
        print(f"rank {rank}: reduced {polls}", file=sys.stderr, flush=True)
        sys.exit(EXIT_WRONG_RESULT)
    done.set()
    if linger:
        # A production rank that completes keeps running its loop, so its gloo
        # connections stay open; exiting here would instead make the peers'
        # collective fail with "connection closed by peer".
        time.sleep(1e9)
    sys.exit(EXIT_COMPLETED)


@unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
class TestTransferPollRankDesync(CustomTestCase):
    def _run(self, scenario, *, reduce_timeout_s, check_count, wait_s, linger=False):
        """Per rank (exit code, completed): exit code is None for a rank still
        running wait_s after every rank has initialized and is about to poll."""
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = str(Path(directory) / "rendezvous")
            ready = [context.Event() for _ in range(WORLD_SIZE)]
            done = [context.Event() for _ in range(WORLD_SIZE)]
            processes = [
                context.Process(
                    target=_rank_main,
                    args=(
                        rank,
                        rendezvous,
                        ready[rank],
                        done[rank],
                        scenario,
                        reduce_timeout_s,
                        check_count,
                        linger,
                    ),
                )
                for rank in range(WORLD_SIZE)
            ]
            try:
                for process in processes:
                    process.start()
                for event in ready:
                    self.assertTrue(event.wait(timeout=120), "rank did not start")
                deadline = time.monotonic() + wait_s
                while time.monotonic() < deadline and any(
                    p.is_alive() for p in processes
                ):
                    time.sleep(0.1)
                return [p.exitcode for p in processes], [e.is_set() for e in done]
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=5)

    def test_agreeing_ranks_complete(self):
        codes, _ = self._run("none", reduce_timeout_s=5, check_count=True, wait_s=30)
        self.assertEqual(codes, [EXIT_COMPLETED] * WORLD_SIZE)

    def test_blocked_rank_hangs_every_peer_without_bound(self):
        """The failure mode: no rank returns, raises or logs."""
        codes, _ = self._run("blocked", reduce_timeout_s=0, check_count=False, wait_s=6)
        self.assertEqual(codes, [None] * WORLD_SIZE)

    def test_blocked_rank_makes_peers_raise_within_bound(self):
        codes, _ = self._run(
            "blocked", reduce_timeout_s=2, check_count=False, wait_s=30
        )
        self.assertEqual(codes[:-1], [EXIT_RAISED] * (WORLD_SIZE - 1))
        self.assertIsNone(codes[-1])

    def test_poll_count_mismatch_hangs_longer_ranks_without_check(self):
        """Gloo completes the shortest rank with a bogus result; peers wait."""
        codes, done = self._run(
            "mismatch", reduce_timeout_s=0, check_count=False, wait_s=6, linger=True
        )
        self.assertEqual(codes, [None] * WORLD_SIZE)
        self.assertEqual(done, [True] + [False] * (WORLD_SIZE - 1))

    def test_poll_count_mismatch_raises_on_every_rank_with_check(self):
        codes, _ = self._run(
            "mismatch", reduce_timeout_s=5, check_count=True, wait_s=30
        )
        self.assertEqual(codes, [EXIT_COUNT_MISMATCH] * WORLD_SIZE)

    def test_agreeing_ranks_with_a_queue_past_the_fused_capacity_complete(self):
        codes, _ = self._run("long", reduce_timeout_s=5, check_count=True, wait_s=30)
        self.assertEqual(codes, [EXIT_COMPLETED] * WORLD_SIZE)

    def test_long_queue_count_mismatch_raises_on_every_rank(self):
        codes, _ = self._run(
            "long_mismatch", reduce_timeout_s=5, check_count=True, wait_s=30
        )
        self.assertEqual(codes, [EXIT_COUNT_MISMATCH] * WORLD_SIZE)

    def test_count_mismatch_across_the_fused_capacity_raises_on_every_rank(self):
        codes, _ = self._run(
            "crossing_mismatch", reduce_timeout_s=5, check_count=True, wait_s=30
        )
        self.assertEqual(codes, [EXIT_COUNT_MISMATCH] * WORLD_SIZE)

    def test_count_mismatch_inside_one_tp_group_raises_across_the_cp_grid(self):
        """Ranks 2 and 3 agree within their TP pair; only the CP leg tells them
        that rank 0 polls one more, and none may enter the tail collective."""
        codes, _ = self._run(
            "grid_mismatch", reduce_timeout_s=5, check_count=True, wait_s=30
        )
        self.assertEqual(codes, [EXIT_COUNT_MISMATCH] * WORLD_SIZE)

    def test_raising_poll_makes_peers_raise_within_bound(self):
        codes, _ = self._run("raise", reduce_timeout_s=2, check_count=True, wait_s=30)
        self.assertEqual(codes[:-1], [EXIT_RAISED] * (WORLD_SIZE - 1))
        self.assertEqual(codes[-1], EXIT_POLL_RAISED)


class TestPollReduceCollectives(CustomTestCase):
    """How many collectives one poll costs, with each group's reduction
    stubbed (one rank stands for all of them)."""

    def _reduce(self, n, *, groups=1, peer_count=None, calls=None):
        calls = [] if calls is None else calls

        def stub(tensor, group):
            calls.append((group, tuple(tensor.shape), tensor.dtype))
            if peer_count is not None and group == 0 and tensor.dtype == torch.int32:
                # A peer in the first group polls peer_count requests.
                tensor[0] = min(int(tensor[0]), peer_count)
                tensor[1] = min(int(tensor[1]), -peer_count)

        polls = [KVPoll.Success, KVPoll.Transferring] * (n // 2) + [KVPoll.Failed] * (
            n % 2
        )
        with (
            patch.object(disagg_utils, "_all_reduce_min_bounded", side_effect=stub),
            patch.object(disagg_utils.dist, "get_world_size", return_value=4),
            patch.object(
                envs.SGLANG_DISAGGREGATION_POLL_CHECK_COUNT,
                "get",
                return_value=True,
            ),
        ):
            reduced = disagg_utils._reduce_status_and_gate_group_failure(
                list(polls), [object()] * n, list(range(groups))
            )
            self.assertEqual([int(p) for p in reduced], [int(p) for p in polls])
        return calls

    def test_one_collective_of_one_length_up_to_the_capacity(self):
        # The length must not follow the queue, or drifted ranks hang.
        (shape,) = [call[1] for call in self._reduce(0)]
        for n in (1, 7, CAPACITY):
            with self.subTest(n=n):
                calls = self._reduce(n)
                self.assertEqual([call[1] for call in calls], [shape])

    def test_a_longer_queue_reduces_only_its_tail_in_a_second_collective(self):
        calls = self._reduce(CAPACITY + 3)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][1:], ((3,), torch.uint8))

    def test_a_mismatch_in_one_group_still_joins_the_next_groups_collective(self):
        """A rank raising before a later group's collective strands that
        group's peers in it."""
        calls = []
        with self.assertRaisesRegex(RuntimeError, "poll count differs"):
            self._reduce(4, groups=2, peer_count=3, calls=calls)
        self.assertEqual([group for group, _, _ in calls], [0, 1])


if __name__ == "__main__":
    unittest.main()
