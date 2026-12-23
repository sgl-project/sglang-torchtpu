"""Prefill side of the offload under pipeline parallelism
(stage_agreement.py, stage_prefill_workers.py): the stages publish their votes
to stage zero, which adds its verdict to the pipeline's release consensus, and
every stage takes each step of a push or a recall in the same iteration,
whatever the timing of its own transfers.

The pipeline is simulated as scheduler_pp_mixin runs it: a stage's votes reach
stage zero some iterations late, and the consensus stage zero decides reaches
every stage in that iteration."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

try:
    from sglang.test.ci.ci_register import register_cpu_ci
except ImportError:  # run on its own, without the engine's dependencies

    def register_cpu_ci(**kwargs):
        pass


register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# The modules are transport- and torch-free; load them by path so the test also
# runs where the engine's dependencies are not installed.
_DIR = (
    Path(__file__).resolve().parents[5]
    / "sglang_tpu/disaggregation/decode_dram_offload"
)
_PACKAGE = "sglang_tpu.disaggregation.decode_dram_offload"


def _load(name, package=_PACKAGE, directory=_DIR):
    full = f"{package}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    for depth in range(1, 4):
        parent = ".".join(package.split(".")[:depth])
        sys.modules.setdefault(parent, types.ModuleType(parent))
    spec = importlib.util.spec_from_file_location(full, directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


try:
    from sglang_tpu.disaggregation.decode_dram_offload import (
        stage_agreement as agreement,
    )
    from sglang_tpu.disaggregation.decode_dram_offload import (
        stage_prefill_workers as workers,
    )
    from sglang_tpu.testing.stage_votes import LaggedVoteStores
except ImportError:
    agreement = _load("stage_agreement")
    workers = _load("stage_prefill_workers")
    LaggedVoteStores = _load(
        "stage_votes", "sglang_tpu.testing", _DIR.parents[1] / "testing"
    ).LaggedVoteStores


class _Ops:
    """One stage's side effects, recorded with the slot they happened in."""

    def __init__(self, ring, stage):
        self.ring, self.stage = ring, stage
        self.log = []
        # Local facts the test sets.
        self.pick_result = None
        self.begin_ok = True
        self.outcomes = {}
        self.offers = {}
        # Room -> pages its request resumes from without a recall.
        self.coverage = {}
        self.lacking = set()
        self.start_ok = True
        self.slow = False
        self.read_outcomes = {}

    def _did(self, *what):
        self.log.append((self.ring.slot, *what))

    # push
    def pick(self, limit=1):
        picked = self.pick_result or []
        return ([picked] if isinstance(picked, tuple) else list(picked))[:limit]

    def has_room(self, leaf):
        return leaf not in self.ring.no_room

    def still_pushable(self, leaf):
        return leaf not in self.ring.evicted

    def begin(self, leaf, seq):
        self._did("begin", leaf, seq)
        return self.begin_ok

    def outcome(self, key):
        return (
            self.outcomes if isinstance(key, int) and key < 1000 else self.read_outcomes
        ).get(key)

    def finish(self, seq, stored):
        self._did("finish", seq, stored)

    # recall
    def covered(self, room):
        return self.coverage.get(room, 0)

    def held_offer(self, room):
        return self.offers.get(room, 0)

    def decline(self, room):
        self._did("decline", room)
        del self.offers[room]

    def offer(self, room):
        return self.offers.get(room, 0)

    def lacks(self, room, pages):
        self._did("lacks", room, pages)
        return room in self.lacking

    def start(self, room, pages):
        self._did("start", room, pages)
        return self.start_ok

    def too_slow(self, room, pages, started):
        return self.slow

    def skipped(self):
        self._did("skipped")

    def commit(self, room):
        self._did("commit", room)

    def abandon(self, room):
        self._did("abandon", room)

    def resolve(self, room):
        self._did("resolve", room)


class _Ring:
    def __init__(self, stages=4, lag=3, max_inflight_pages=100):
        self.slot = 0
        self.evicted = set()
        # Leaves whose push cannot begin beside the pushes in flight; a fact
        # of the tree and of those pushes, so the same on every stage.
        self.no_room = set()
        self.rooms = [1000]
        self.ops = [_Ops(self, s) for s in range(stages)]
        self.stages = [
            workers.StagePrefillWorkers(
                workers.StagePushCore(ops),
                workers.StageRecallCore(ops, max_inflight_pages=max_inflight_pages),
            )
            for ops in self.ops
        ]
        self._stores = LaggedVoteStores(stages, lag)
        self._ballots = [
            agreement.StageBallot(self._stores.store(s), stage=s, stages=stages)
            for s in range(stages)
        ]

    def step(self, n=1):
        for _ in range(n):
            for stage, ballot in zip(self.stages, self._ballots):
                ballot.cast(stage.cast(self.rooms))
            # The verdict travels beside the vote ids of concluded transfers.
            consensus = {3: False, 4: True, **self._ballots[0].decide()}
            verdict = agreement.Verdict.of(consensus)
            for stage in self.stages:
                stage.apply(verdict)
            self._stores.step()
            self.slot += 1

    def logs(self, *kinds):
        return [[e for e in ops.log if e[1] in kinds] for ops in self.ops]

    def same_on_every_stage(self, test, *kinds):
        logs = self.logs(*kinds)
        for log in logs[1:]:
            test.assertEqual(log, logs[0])
        return logs[0]


class TestBallot(unittest.TestCase):
    def _ballots(self, stages=2, lag=0):
        stores = LaggedVoteStores(stages, lag)
        return stores, [
            agreement.StageBallot(stores.store(s), stage=s, stages=stages)
            for s in range(stages)
        ]

    def test_a_verdict_travels_among_transfer_vote_ids(self):
        votes = agreement.Votes(all_of={"push!1", "push?a"}, any_of={"push-1"})
        _, (first, second) = self._ballots()
        first.cast(votes)
        second.cast(agreement.Votes(all_of={"push!1", "push?a"}))
        self.assertEqual(first.decide(), {})
        first._store._stores.step()
        verdict = agreement.Verdict.of({7: True, 8: False, **first.decide()})
        self.assertEqual(verdict.all_of, {"push!1", "push?a"})
        self.assertEqual(verdict.any_of, {"push-1"})
        self.assertEqual(agreement.Verdict.of({7: True}), agreement.Verdict())

    def test_a_failure_arrives_with_the_vote_it_belongs_to(self):
        """Published as one value: stage zero cannot see that a stage settled
        and not that it failed."""
        stores, (first, second) = self._ballots(lag=2)
        first.cast(agreement.Votes(all_of={"recall!5"}))
        second.cast(agreement.Votes(all_of={"recall!5"}, any_of={"recall-5"}))
        seen = []
        for _ in range(4):
            seen.append(agreement.Verdict.of(first.decide()))
            stores.step()
        self.assertEqual([v.any_of for v in seen if v.all_of], [{"recall-5"}] * 2)

    def test_a_withdrawn_vote_no_longer_counts(self):
        stores, (first, second) = self._ballots()
        for ballot in (first, second):
            ballot.cast(agreement.Votes(all_of={"push?a"}))
        stores.step()
        self.assertTrue(first.decide())
        second.cast(agreement.Votes())
        stores.step()
        self.assertEqual(first.decide(), {})


class TestPush(unittest.TestCase):
    def _propose(self, ring, key="k1", leaf="leaf1", stages=None):
        for ops in ring.ops if stages is None else [ring.ops[s] for s in stages]:
            ops.pick_result = (key, leaf)

    def _started(self, ring):
        # A stage that began a push no longer picks its leaf.
        for ops in ring.ops:
            ops.pick_result = None

    def test_all_stages_begin_the_same_push_in_the_same_slot_once(self):
        ring = _Ring()
        self._propose(ring)
        ring.step(12)
        begun = ring.same_on_every_stage(self, "begin")
        self.assertEqual([e[1:] for e in begun], [("begin", "leaf1", 1)])
        self.assertTrue(all(s.push.has_pushes_in_flight() for s in ring.stages))

    def test_nothing_begins_until_every_stage_proposes_the_same_branch(self):
        ring = _Ring()
        self._propose(ring, stages=(0, 1, 2))
        ring.ops[3].pick_result = ("other", "leaf9")
        ring.step(10)
        self.assertEqual(ring.logs("begin"), [[], [], [], []])
        self._propose(ring)
        ring.step(5)
        self.assertEqual(len(ring.same_on_every_stage(self, "begin")), 1)

    def test_a_leaf_evicted_before_the_verdict_is_not_pushed(self):
        ring = _Ring()
        self._propose(ring)
        ring.step(1)
        ring.evicted.add("leaf1")
        ring.step(4)
        self._started(ring)
        ring.step(10)
        self.assertEqual(ring.logs("begin"), [[], [], [], []])
        self.assertEqual([s.push.stats["stale"] for s in ring.stages], [1] * 4)

    def test_stored_only_when_every_stage_stored_its_share(self):
        for failing in (None, 2):
            with self.subTest(failing=failing):
                ring = _Ring()
                self._propose(ring)
                ring.step(4)
                self._started(ring)
                # Outcomes arrive at different times.
                for stage, ops in enumerate(ring.ops):
                    ops.outcomes[1] = stage != failing
                    ring.step(2)
                    if stage < 3:
                        self.assertEqual(ring.logs("finish"), [[], [], [], []])
                ring.step(6)
                finished = ring.same_on_every_stage(self, "finish")
                self.assertEqual(
                    [e[1:] for e in finished], [("finish", 1, failing is None)]
                )
                self.assertFalse(
                    any(s.push.has_pushes_in_flight() for s in ring.stages)
                )

    def test_a_stage_that_cannot_send_its_share_declines_for_all(self):
        ring = _Ring()
        ring.ops[1].begin_ok = False
        self._propose(ring)
        ring.step(4)
        self._started(ring)
        for ops in ring.ops:
            ops.outcomes[1] = True
        ring.step(6)
        finished = ring.same_on_every_stage(self, "finish")
        self.assertEqual([e[1:] for e in finished], [("finish", 1, False)])

    def test_no_more_pushes_at_once_than_the_bound(self):
        ring = _Ring()
        for n in range(workers.MAX_INFLIGHT + 2):
            self._propose(ring, key=f"k{n}", leaf=f"leaf{n}")
            ring.step(5)
        begun = ring.same_on_every_stage(self, "begin")
        self.assertEqual(len(begun), workers.MAX_INFLIGHT)
        self.assertEqual([e[3] for e in begun], [1, 2, 3, 4])

    def test_a_push_over_the_bound_begins_once_one_in_flight_settled(self):
        """Held back at the verdict, the branch is not given up: it was not
        stale, and its key is not spent."""
        ring = _Ring()
        for n in range(workers.MAX_INFLIGHT + 1):
            self._propose(ring, key=f"k{n}", leaf=f"leaf{n}")
            ring.step(5)
        self.assertEqual(len(ring.same_on_every_stage(self, "begin")), 4)
        self.assertEqual([s.push.stats["stale"] for s in ring.stages], [0] * 4)
        for ops in ring.ops:
            ops.outcomes[1] = True
        ring.step(8)
        begun = ring.same_on_every_stage(self, "begin")
        self.assertEqual(begun[-1][1:], ("begin", f"leaf{workers.MAX_INFLIGHT}", 5))

    def test_a_push_without_room_begins_once_the_room_is_back(self):
        ring = _Ring()
        ring.no_room.add("leaf1")
        self._propose(ring)
        ring.step(10)
        self.assertEqual(ring.logs("begin"), [[], [], [], []])
        self.assertEqual([s.push.stats["stale"] for s in ring.stages], [0] * 4)
        ring.no_room.clear()
        ring.step(5)
        begun = ring.same_on_every_stage(self, "begin")
        self.assertEqual([e[1:] for e in begun], [("begin", "leaf1", 1)])

    def test_branches_proposed_together_begin_together(self):
        ring = _Ring()
        for ops in ring.ops:
            ops.pick_result = [("k1", "leaf1"), ("k2", "leaf2")]
        ring.step(6)
        begun = ring.same_on_every_stage(self, "begin")
        self.assertEqual(
            [e[1:] for e in begun], [("begin", "leaf1", 1), ("begin", "leaf2", 2)]
        )
        self.assertEqual(begun[0][0], begun[1][0])

    def test_a_stage_proposes_no_more_than_pushes_may_begin(self):
        ring = _Ring()
        many = [(f"k{n}", f"leaf{n}") for n in range(workers.MAX_INFLIGHT + 3)]
        for ops in ring.ops:
            ops.pick_result = many
        ring.step(12)
        begun = ring.same_on_every_stage(self, "begin")
        self.assertEqual(len(begun), workers.MAX_INFLIGHT)

    def _push_once(self, ring):
        """Propose, begin and store the branch; then nobody proposes it."""
        self._propose(ring)
        ring.step(6)
        self._started(ring)
        seq = ring.same_on_every_stage(self, "begin")[-1][3]
        for ops in ring.ops:
            ops.outcomes[seq] = True
        ring.step(6)
        return seq

    def test_a_branch_that_comes_back_at_the_same_length_is_pushed_again(self):
        """A session evicted and computed again, or filled again after a
        cache reset, has the key it had. A key remembered for good dropped
        every verdict for it from then on, without a count or a log line:
        on a ladder that reuses its sessions no push began after the first
        point."""
        ring = _Ring()
        self.assertEqual(self._push_once(ring), 1)
        # Long after its verdict stopped coming, the same key is proposed.
        ring.step(workers._FORGET_AFTER + 2)
        self.assertEqual(self._push_once(ring), 2)
        self.assertEqual([s.push.stats["started"] for s in ring.stages], [2] * 4)
        self.assertEqual([s.push.stats["stale"] for s in ring.stages], [0] * 4)

    def test_a_repeated_verdict_is_still_applied_once(self):
        ring = _Ring(lag=9)
        self._propose(ring)
        # Every stage keeps casting the key for many slots.
        ring.step(40)
        self.assertEqual(len(ring.same_on_every_stage(self, "begin")), 1)

    def test_a_stale_branch_can_be_proposed_again_later(self):
        ring = _Ring()
        self._propose(ring)
        ring.step(1)
        ring.evicted.add("leaf1")
        ring.step(4)
        self._started(ring)
        ring.step(10)
        self.assertEqual([s.push.stats["stale"] for s in ring.stages], [1] * 4)
        ring.evicted.clear()
        ring.step(workers._FORGET_AFTER + 2)
        self._propose(ring)
        ring.step(6)
        self.assertEqual(len(ring.same_on_every_stage(self, "begin")), 1)

    def test_a_cache_reset_makes_every_branch_new(self):
        ring = _Ring()
        self.assertEqual(self._push_once(ring), 1)
        for stage in ring.stages:
            stage.push.reset()
        self.assertEqual(self._push_once(ring), 2)


class TestRecall(unittest.TestCase):
    ROOM = 1000

    def _offer(self, ring, pages=5, stages=None):
        for ops in ring.ops if stages is None else [ring.ops[s] for s in stages]:
            ops.offers[self.ROOM] = pages

    def test_every_stage_pulls_when_any_stage_lacks_the_prefix(self):
        ring = _Ring()
        ring.ops[2].lacking.add(self.ROOM)
        # The offer reaches the stages at different times.
        for stage in range(4):
            self._offer(ring, stages=(stage,))
            ring.step(2)
        ring.step(8)
        self.assertEqual(
            [e[1:] for e in ring.same_on_every_stage(self, "lacks", "start")],
            [("lacks", self.ROOM, 5), ("start", self.ROOM, 5)],
        )
        self.assertEqual(ring.logs("commit", "resolve"), [[], [], [], []])
        # Reads settle one stage at a time; the insert waits for the last.
        for stage, ops in enumerate(ring.ops):
            ops.read_outcomes[self.ROOM] = True
            ring.step(4)
            if stage < 3:
                self.assertEqual(ring.logs("commit"), [[], [], [], []])
        done = ring.same_on_every_stage(self, "commit", "abandon", "resolve")
        self.assertEqual([e[1] for e in done], ["commit", "resolve"])
        self.assertEqual([s.recall.stats["pulled_pages"] for s in ring.stages], [5] * 4)

    def test_a_request_stops_waiting_for_a_recall_slower_than_computing(self):
        """One slow stage is enough: every stage lets the request go in the
        same iteration, and keeps the landing until all reads settled."""
        for lands in (True, False):
            with self.subTest(lands=lands):
                ring = _Ring()
                for ops in ring.ops:
                    ops.lacking.add(self.ROOM)
                self._offer(ring)
                ring.step(10)
                self.assertEqual(ring.logs("resolve"), [[], [], [], []])
                ring.ops[3].slow = True
                ring.step(6)
                done = ring.same_on_every_stage(self, "commit", "abandon", "resolve")
                self.assertEqual([e[1] for e in done], ["resolve"])
                self.assertTrue(all(s.busy() for s in ring.stages))
                for ops in ring.ops:
                    ops.read_outcomes[self.ROOM] = lands
                ring.step(6)
                done = ring.same_on_every_stage(self, "commit", "abandon", "resolve")
                self.assertEqual(
                    [e[1] for e in done], ["resolve", "commit" if lands else "abandon"]
                )
                self.assertFalse(any(s.busy() for s in ring.stages))
                self.assertEqual([s.recall.stats["late"] for s in ring.stages], [1] * 4)

    def test_a_recall_expected_to_be_slower_is_not_begun(self):
        ring = _Ring()
        for ops in ring.ops:
            ops.lacking.add(self.ROOM)
        ring.ops[1].slow = True
        self._offer(ring)
        ring.step(12)
        done = ring.same_on_every_stage(self, "start", "skipped", "resolve")
        self.assertEqual([e[1] for e in done], ["skipped", "resolve"])

    def test_no_pull_when_every_stage_holds_the_prefix(self):
        ring = _Ring()
        self._offer(ring)
        ring.step(12)
        done = ring.same_on_every_stage(self, "start", "commit", "abandon", "resolve")
        self.assertEqual([e[1] for e in done], ["resolve"])
        self.assertEqual([s.recall.stats["held"] for s in ring.stages], [1] * 4)

    def test_a_read_that_fails_on_one_stage_is_abandoned_on_all(self):
        for failure in ("read", "start"):
            with self.subTest(failure=failure):
                ring = _Ring()
                for ops in ring.ops:
                    ops.lacking.add(self.ROOM)
                    ops.read_outcomes[self.ROOM] = True
                if failure == "read":
                    ring.ops[3].read_outcomes[self.ROOM] = False
                else:
                    ring.ops[0].start_ok = False
                self._offer(ring)
                ring.step(16)
                done = ring.same_on_every_stage(self, "commit", "abandon", "resolve")
                self.assertEqual([e[1] for e in done], ["abandon", "resolve"])
                self.assertFalse(any(s.busy() for s in ring.stages))

    def test_stages_offered_different_lengths_do_not_pull(self):
        ring = _Ring()
        self._offer(ring, pages=5, stages=(0, 1, 2))
        self._offer(ring, pages=4, stages=(3,))
        ring.step(12)
        self.assertEqual(ring.logs("lacks", "start"), [[], [], [], []])

    def test_a_pull_over_the_in_flight_budget_waits_for_room(self):
        """Its request is in bootstrap anyway; giving the offer up computed
        the whole prompt again."""
        ring = _Ring(max_inflight_pages=6)
        ring.rooms = [1000, 1001]
        for ops in ring.ops:
            ops.lacking.update((1000, 1001))
            ops.offers.update({1000: 5, 1001: 5})
        ring.step(12)
        started = ring.same_on_every_stage(self, "start")
        self.assertEqual([e[2] for e in started], [1000])
        self.assertEqual(ring.same_on_every_stage(self, "resolve"), [])
        self.assertEqual([s.recall.stats["waited"] for s in ring.stages], [1] * 4)
        # The first pull lands: the second one starts.
        for ops in ring.ops:
            ops.read_outcomes[1000] = True
        ring.step(12)
        started = ring.same_on_every_stage(self, "start")
        self.assertEqual([e[2] for e in started], [1000, 1001])
        for ops in ring.ops:
            ops.read_outcomes[1001] = True
        ring.step(12)
        committed = ring.same_on_every_stage(self, "commit")
        self.assertEqual([e[2] for e in committed], [1000, 1001])
        self.assertEqual([s.recall.stats["over_budget"] for s in ring.stages], [0] * 4)
        self.assertEqual([s.recall.stats["waited"] for s in ring.stages], [1] * 4)

    def test_a_pull_larger_than_the_whole_budget_is_given_up(self):
        ring = _Ring(max_inflight_pages=4)
        for ops in ring.ops:
            ops.lacking.add(1000)
            ops.offers[1000] = 5
        ring.step(12)
        self.assertEqual(ring.logs("start"), [[], [], [], []])
        resolved = ring.same_on_every_stage(self, "resolve")
        self.assertEqual([e[2] for e in resolved], [1000])
        self.assertEqual([s.recall.stats["over_budget"] for s in ring.stages], [1] * 4)


class TestLagAndStageCount(unittest.TestCase):
    def test_any_ring_depth_gives_the_same_steps(self):
        for stages, lag in ((1, 1), (2, 1), (8, 9), (8, 16)):
            with self.subTest(stages=stages, lag=lag):
                ring = _Ring(stages=stages, lag=lag)
                for ops in ring.ops:
                    ops.pick_result = ("k", "leaf")
                    ops.lacking.add(1000)
                    ops.offers[1000] = 3
                    ops.read_outcomes[1000] = True
                    ops.outcomes[1] = True
                ring.step(6 * lag + 6)
                log = ring.same_on_every_stage(
                    self, "begin", "finish", "start", "commit", "resolve"
                )
                self.assertEqual(
                    sorted(e[1] for e in log if e[1] != "begin" or e[3] == 1),
                    ["begin", "commit", "finish", "resolve", "start"],
                )


if __name__ == "__main__":
    unittest.main()
