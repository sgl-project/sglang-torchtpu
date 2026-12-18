"""PP consensus on the outcome of PD prefill KV transfers.

Each PP stage of a disaggregated prefill sends the KV of its own layers. A
client abort that lands after the first stage finished sending fails only the
later stages, so the stages must agree not only on which transfers concluded
but also on whether each one failed.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.managers import scheduler_pp_mixin
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _stage(first_rank: bool, succeeded, failed, prev=None):
    """A PP stage whose own senders report `succeeded` / `failed` rids."""
    polls = {
        **dict.fromkeys(succeeded, KVPoll.Success),
        **dict.fromkeys(failed, KVPoll.Failed),
    }
    return SimpleNamespace(
        pp_group=SimpleNamespace(is_first_rank=first_rank),
        disagg_prefill_transfer_queue=[
            SimpleNamespace(rid=rid, bootstrap_room=0, disagg_kv_sender=poll)
            for rid, poll in polls.items()
        ],
        _deferred_chunked_sender_aborts=[],
        attn_cp_cpu_group=None,
        attn_tp_cpu_group=None,
        _pp_recv_pyobj_from_prev_stage=lambda: prev,
    )


def _consensus(stage):
    # Each request's sender stands in for its reduced poll.
    with patch.object(
        scheduler_pp_mixin,
        "poll_and_all_reduce_attn_cp_tp_group",
        side_effect=lambda senders, *groups: list(senders),
    ):
        return SchedulerPPMixin._pp_pd_get_prefill_transferred_ids(stage)


class TestPPPrefillTransferOutcomeConsensus(CustomTestCase):
    def test_first_stage_reports_its_own_outcomes(self):
        stage = _stage(first_rank=True, succeeded=["a"], failed=["b"])
        self.assertEqual(_consensus(stage), {("a", 0): False, ("b", 0): True})

    def test_failure_on_any_stage_fails_the_transfer_on_every_stage(self):
        # Stage 0 finished sending before the abort; stage 1 had not.
        stage1 = _stage(
            first_rank=False,
            succeeded=["c"],
            failed=["r"],
            prev={("r", 0): False, ("c", 0): False},
        )
        self.assertEqual(_consensus(stage1), {("r", 0): True, ("c", 0): False})
        # The failure is carried on even where this stage itself succeeded.
        stage2 = _stage(
            first_rank=False, succeeded=["r"], failed=[], prev={("r", 0): True}
        )
        self.assertEqual(_consensus(stage2), {("r", 0): True})

    def test_only_transfers_concluded_on_every_stage_are_released(self):
        # "a" has not concluded on the previous stages yet.
        stage = _stage(
            first_rank=False, succeeded=["a", "b"], failed=[], prev={("b", 0): False}
        )
        self.assertEqual(_consensus(stage), {("b", 0): False})

    def test_unconcluded_on_this_stage_is_held_back(self):
        # The previous stages concluded "a", this stage's sender is still transferring.
        stage = _stage(first_rank=False, succeeded=[], failed=[], prev={("a", 0): True})
        self.assertEqual(_consensus(stage), {})


if __name__ == "__main__":
    unittest.main()
