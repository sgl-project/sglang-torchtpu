"""PP consensus on the outcome of PD prefill KV transfers.

Each PP stage of a disaggregated prefill sends the KV of its own layers. A
client abort that lands after the first stage finished sending fails only the
later stages, so the stages must agree not only on which transfers concluded
but also on whether each one failed. Every stage publishes its votes to the
first stage, which decides; the others take that decision from the pipeline.
"""

import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.managers import scheduler_pp_mixin
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# The release consensus: {pp_transfer_vote_key / pp_drain_vote_key: failed}.
Consensus = dict[tuple, bool]


def K(i: int) -> tuple[str, int]:
    """The request key of a stage's i-th queued transfer."""
    return (f"r{i}", 0)


def SK(i: int) -> str:
    """Its vote store key: seen in queue order, so sequence i + 1."""
    return f"transfer|r{i}|0|{i + 1}"


class _Votes:
    """PPConsensusStore for in-process stages: one map per stage, collected
    by the first stage."""

    def __init__(self, maps: list[dict[str, int]], rank: int):
        self.maps = maps
        self.rank = rank
        self.local = maps[rank]

    def __contains__(self, key: str) -> bool:
        return key in self.local

    def get(self, key: str) -> Optional[int]:
        return self.local.get(key)

    def __setitem__(self, key: str, value: int) -> None:
        self.local[key] = value

    def pop(self, key: str) -> Optional[int]:
        return self.local.pop(key, None)

    def collect(self, key: str) -> list[Optional[int]]:
        return [stage_map.get(key) for stage_map in self.maps]


def _req(poll: KVPoll, rid: str) -> SimpleNamespace:
    # The sender stands in for its reduced poll.
    return SimpleNamespace(disagg_kv_sender=poll, rid=rid, bootstrap_room=0)


class _TPBroadcast:
    """attn_cp_tp_broadcast_pyobj over one stage's TP group, ranks called in
    order: every rank gets rank 0's object."""

    def __init__(self) -> None:
        self.sent: Optional[Consensus] = None

    def __call__(self, obj: Consensus, rank: int) -> Consensus:
        if rank == 0:
            self.sent = obj
        return self.sent


class _Stage(SchedulerPPMixin):
    """A PP stage whose senders report the given polls, in queue order."""

    def __init__(
        self,
        maps: list[dict[str, int]],
        rank: int,
        polls: list[KVPoll],
        prev: Optional["_Stage"] = None,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        broadcast: Optional[_TPBroadcast] = None,
    ):
        self.pp_group = SimpleNamespace(is_first_rank=rank == 0)
        self.disagg_prefill_transfer_queue = [
            _req(poll, f"r{i}") for i, poll in enumerate(polls)
        ]
        self._deferred_chunked_sender_aborts: list[SimpleNamespace] = []
        self.attn_cp_cpu_group = None
        self.attn_tp_cpu_group = None
        # Only attention TP rank 0 owns a vote store.
        self._pp_transfer_votes = _Votes(maps, rank) if tp_rank == 0 else None
        self._pp_vote_seq = 0
        self._pp_vote_keys: dict[tuple[int, str], tuple[tuple, str]] = {}
        self.process_disagg_prefill_transfer_queue = Mock(return_value=[])
        self._prev = prev
        self.parallel = SimpleNamespace(
            pp_size=len(maps),
            pp_rank=rank,
            attn_tp_size=tp_size,
            attn_tp_rank=tp_rank,
            attn_cp_size=1,
            attn_cp_rank=0,
        )
        self._broadcast = broadcast or _TPBroadcast()

    def _pp_recv_pyobj_from_prev_stage(self) -> Consensus:
        return self._prev.consensus()

    def set_polls(self, polls: list[KVPoll]) -> None:
        for req, poll in zip(self.disagg_prefill_transfer_queue, polls, strict=True):
            req.disagg_kv_sender = poll

    def store_keys(self) -> list[str]:
        return [store_key for _, store_key in self._pp_vote_keys.values()]

    def consensus(self) -> Consensus:
        rank = self.parallel.attn_tp_rank
        with (
            patch.object(
                scheduler_pp_mixin,
                "poll_and_all_reduce_attn_cp_tp_group",
                side_effect=lambda senders, *groups: list(senders),
            ),
            patch.object(
                scheduler_pp_mixin, "get_parallel", return_value=self.parallel
            ),
            patch.object(
                scheduler_pp_mixin,
                "attn_cp_tp_broadcast_pyobj",
                side_effect=lambda obj: self._broadcast(obj, rank),
            ),
        ):
            return self._pp_pd_get_prefill_transferred_ids()


def _tp_pipeline(*stage_polls: list[KVPoll], tp_size: int = 2) -> list[list[_Stage]]:
    """stages[pp_rank][tp_rank]; TP rank r receives from TP rank r of the
    previous stage, and every TP rank sees the same reduced polls."""
    maps: list[dict[str, int]] = [{} for _ in stage_polls]
    stages: list[list[_Stage]] = []
    for rank, polls in enumerate(stage_polls):
        broadcast = _TPBroadcast()
        stages.append(
            [
                _Stage(
                    maps,
                    rank,
                    polls,
                    stages[-1][tp_rank] if stages else None,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    broadcast=broadcast,
                )
                for tp_rank in range(tp_size)
            ]
        )
    return stages


def _pipeline(*stage_polls: list[KVPoll]) -> list[_Stage]:
    return [pp_stages[0] for pp_stages in _tp_pipeline(*stage_polls, tp_size=1)]


S, F, T = KVPoll.Success, KVPoll.Failed, KVPoll.Transferring


class TestPPPrefillTransferOutcomeConsensus(CustomTestCase):
    def test_single_stage_reports_its_own_outcomes(self):
        (stage,) = _pipeline([S, F, T])
        self.assertEqual(stage.consensus(), {K(0): False, K(1): True})

    def test_store_keys_follow_queue_order_and_stick(self):
        (stage,) = _pipeline([T, T])
        stage.consensus()
        stage.disagg_prefill_transfer_queue.reverse()
        stage.consensus()
        self.assertEqual(stage.store_keys(), [SK(0), SK(1)])
        self.assertEqual(stage._pp_vote_seq, 2)

    def test_failure_on_any_stage_fails_the_transfer_on_every_stage(self):
        # Transfer 0 failed on stage 1 only; transfer 1 is in flight on stage 2.
        stages = _pipeline([S, S], [F, S], [S, T])
        self.assertEqual(stages[2].consensus(), {K(0): True})
        stages[2].set_polls([S, S])
        self.assertEqual(stages[2].consensus(), {K(0): True, K(1): False})

    def test_only_transfers_concluded_on_every_stage_are_released(self):
        stages = _pipeline([S, S], [T, S])
        self.assertEqual(stages[1].consensus(), {K(1): False})

    def test_first_stage_decides_before_later_stages_vote(self):
        """The first stage runs the iteration first: a later stage's vote counts
        from the next decision on."""
        stages = _pipeline([S], [S])
        self.assertEqual(stages[0].consensus(), {})
        self.assertEqual(stages[1].consensus(), {K(0): False})

    def test_failure_after_a_success_vote_wins(self):
        """An abort after a stage voted success turns its vote into a failure."""
        stages = _pipeline([S], [S], [T])
        stages[2].consensus()
        stages[1].set_polls([F])
        stages[2].set_polls([S])
        self.assertEqual(stages[2].consensus(), {K(0): True})

    def test_a_later_success_poll_keeps_the_vote(self):
        stages = _pipeline([S], [S])
        self.assertEqual(stages[1].consensus(), {K(0): False})
        self.assertEqual(stages[1].consensus(), {K(0): False})
        self.assertEqual(stages[1]._pp_transfer_votes.maps, [{SK(0): 0}, {SK(0): 0}])

    def test_held_drains_get_their_own_keys(self):
        stages = _pipeline([T], [T])
        for stage in stages:
            held = _req(F, "h")
            stage._deferred_chunked_sender_aborts.append(held)
        self.assertEqual(stages[1].consensus(), {("drained", "h", 0): True})
        for stage in stages:
            self.assertEqual(stage.store_keys(), [SK(0), "drained|h|0|2"])

    def test_release_drops_only_released_votes_and_slots(self):
        stages = _pipeline([S, S], [S, T])
        released = stages[1].consensus()
        self.assertEqual(released, {K(0): False})
        for stage in stages:
            stage._pp_pd_release(released)
            stage.process_disagg_prefill_transfer_queue.assert_called_once_with(
                released
            )
            self.assertEqual(stage.store_keys(), [SK(1)])
        self.assertEqual(stages[0]._pp_transfer_votes.maps, [{SK(1): 0}, {}])

    def test_empty_release_still_polls_the_queue(self):
        (stage,) = _pipeline([T])
        stage.consensus()
        stage._pp_pd_release({})
        stage.process_disagg_prefill_transfer_queue.assert_called_once_with({})
        self.assertEqual(stage.store_keys(), [SK(0)])


class TestPPPrefillConsensusUnderAttentionTP(CustomTestCase):
    """Attention TP ranks reduce their polls; only rank 0 of each stage votes,
    and PP0's decision is broadcast to its TP ranks before it travels on."""

    def test_vote_store_only_on_attention_rank_0(self):
        pp_group = SimpleNamespace()
        scheduler = SimpleNamespace(pp_group=pp_group)
        for tp_rank, cp_rank, has_store in ((0, 0, True), (1, 0, False), (0, 1, False)):
            parallel = SimpleNamespace(
                pp_size=2, pp_rank=1, attn_tp_rank=tp_rank, attn_cp_rank=cp_rank
            )
            with (
                self.subTest(tp_rank=tp_rank, cp_rank=cp_rank),
                patch.object(scheduler_pp_mixin, "get_parallel", return_value=parallel),
                patch.object(scheduler_pp_mixin, "PPConsensusStore") as store,
            ):
                votes = SchedulerPPMixin._pp_pd_create_transfer_votes(scheduler)
                if has_store:
                    store.assert_called_once_with(2, 1, pp_group)
                    self.assertIs(votes, store.return_value)
                else:
                    store.assert_not_called()
                    self.assertIsNone(votes)

    def test_every_tp_rank_gets_the_same_consensus(self):
        stages = _tp_pipeline([S, F, S], [S, S, T])
        decisions = [stage.consensus() for stage in stages[1]]
        self.assertEqual(decisions, [{K(0): False, K(1): True}] * 2)
        self.assertEqual([stage.consensus() for stage in stages[0]], decisions)
        # Rank 1 assigns the same keys but never writes a vote.
        for pp_stages in stages:
            self.assertIsNone(pp_stages[1]._pp_transfer_votes)
            self.assertEqual(
                [stage.store_keys() for stage in pp_stages],
                [[SK(0), SK(1), SK(2)]] * 2,
            )
        self.assertEqual(
            stages[0][0]._pp_transfer_votes.maps,
            [{SK(0): 0, SK(1): 1, SK(2): 0}, {SK(0): 0, SK(1): 0}],
        )

    def test_rank_0_decision_overrides_rank_1_local_view(self):
        """PP0 rank 1 has no store, so its own view is empty; it releases what
        rank 0 decided."""
        stages = _tp_pipeline([S], [S])
        stages[1][0].consensus()
        self.assertEqual(stages[0][1].consensus(), {K(0): False})

    def test_release_without_a_store_drops_only_its_slots(self):
        stages = _tp_pipeline([S], [S])
        released = [stage.consensus() for stage in stages[1]]
        for pp_stages in stages:
            for stage, decision in zip(pp_stages, released):
                stage._pp_pd_release(decision)
                self.assertEqual(stage.store_keys(), [])
        self.assertEqual(stages[0][0]._pp_transfer_votes.maps, [{}, {}])


if __name__ == "__main__":
    unittest.main()
