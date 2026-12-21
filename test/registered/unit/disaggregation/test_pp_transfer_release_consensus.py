"""PP prefill: every stage releases a consensus-concluded transfer the same way."""

import contextlib
import logging
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

from parameterized import parameterized

from sglang.srt.disaggregation import prefill as prefill_module
from sglang.srt.disaggregation import utils as disagg_utils
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.conn import KVTransferError
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import pp_drain_vote_key, pp_transfer_vote_key
from sglang.srt.managers import scheduler_pp_mixin
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import request_retirer
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# The release consensus: {pp_transfer_vote_key / pp_drain_vote_key: failed}.
Consensus = dict[tuple, bool]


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


class _Stage(SchedulerDisaggregationPrefillMixin):
    """One PP stage with only what the transfer-queue conclusion touches."""

    _defer_aborted_page_release = Scheduler._defer_aborted_page_release
    _release_consensus_sender_aborts = Scheduler._release_consensus_sender_aborts
    _pp_pd_get_prefill_transferred_ids = (
        SchedulerPPMixin._pp_pd_get_prefill_transferred_ids
    )
    _pp_pd_vote_key = SchedulerPPMixin._pp_pd_vote_key
    _pp_pd_release = SchedulerPPMixin._pp_pd_release

    def __init__(
        self,
        reqs,
        *,
        retirer=None,
        prev_stage=None,
        num_stages=1,
        tp_rank: int = 0,
        tp_size: int = 1,
        broadcast: Optional[dict[str, Consensus]] = None,
    ):
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        move(reqs, self.disagg_prefill_transfer_queue)
        self._deferred_chunked_sender_aborts = []
        self.pp_group = SimpleNamespace(is_first_rank=prev_stage is None)
        self._pp_recv_pyobj_from_prev_stage = lambda: prev_stage.vote()
        if prev_stage is None:
            self.maps: list[dict[str, int]] = [{} for _ in range(num_stages)]
            self.pp_rank = 0
        else:
            self.maps = prev_stage.maps
            self.pp_rank = prev_stage.pp_rank + 1
        # Only attention TP rank 0 owns a vote store.
        self._pp_transfer_votes = (
            _Votes(self.maps, self.pp_rank) if tp_rank == 0 else None
        )
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        # One stage's TP group: rank 0 broadcasts, the other ranks receive.
        self.broadcast = {} if broadcast is None else broadcast
        self._pp_vote_seq = 0
        self._pp_vote_keys = {}
        self.attn_cp_cpu_group = None
        self.attn_tp_cpu_group = None
        self.request_retirer = retirer or Mock()
        self.output_streamer = Mock()
        self.metrics_reporter = SimpleNamespace(enable_metrics=False)
        self.metrics_collector = Mock()
        self.req_to_metadata_buffer_idx_allocator = Mock()
        self.batch_result_processor = Mock()
        self._release_mm_inputs = Mock()
        self.handle_bootstrap_failure = Mock()
        self.scheduler_stage_metrics = None

    def conclude(self, *, local_poll, rids_to_check):
        with self._local_polls(local_poll):
            return self.process_disagg_prefill_transfer_queue(rids_to_check)

    def release(self, *, local_poll, consensus):
        """The PP loop's release: conclude the consensus, then drop its votes."""
        with self._local_polls(local_poll):
            self._pp_pd_release(consensus)

    def _local_polls(self, local_poll):
        stack = contextlib.ExitStack()
        stack.enter_context(
            patch.object(
                prefill_module,
                "poll_and_all_reduce_attn_cp_tp_group",
                return_value=[local_poll] * len(self.disagg_prefill_transfer_queue),
            )
        )
        stack.enter_context(
            patch.object(prefill_module, "maybe_release_metadata_buffer")
        )
        stack.enter_context(get_parallel().override(tp_rank=0, pp_rank=1, pp_size=2))
        return stack

    def store_key(self, req, kind="transfer") -> str:
        return self._pp_pd_vote_key(req, kind)[1]

    def vote(self):
        """Publish this stage's senders' polls (through the drain gate of a
        single-rank attention group) and return the first stage's consensus."""

        def poll(pollers, *groups):
            polls = [poller.poll() for poller in pollers]
            return disagg_utils._gate_group_failure_on_drain(polls, pollers, [])

        def broadcast(obj: Consensus) -> Consensus:
            if self.tp_rank == 0:
                self.broadcast["sent"] = obj
            return self.broadcast["sent"]

        parallel = SimpleNamespace(attn_tp_size=self.tp_size, attn_cp_size=1)
        with (
            patch.object(
                scheduler_pp_mixin,
                "poll_and_all_reduce_attn_cp_tp_group",
                side_effect=poll,
            ),
            patch.object(scheduler_pp_mixin, "get_parallel", return_value=parallel),
            patch.object(
                scheduler_pp_mixin, "attn_cp_tp_broadcast_pyobj", side_effect=broadcast
            ),
        ):
            return self._pp_pd_get_prefill_transferred_ids()


# The transfer vote key of _req()'s default transfer.
R0 = ("r0", 0)


def _req(rid="r0", *, room=0, pending_bootstrap=False, sender=None):
    if sender is None:
        sender = Mock()
        sender.failure_exception.side_effect = RuntimeError("peer went away")
    sender.get_transfer_metric.return_value = None
    req = SimpleNamespace(
        rid=rid,
        owner_list=None,
        exit_via=None,
        pending_bootstrap=pending_bootstrap,
        disagg_kv_sender=sender,
        finished_reason=None,
        return_routed_experts=False,
        return_logprob=False,
        time_stats=Mock(),
        bootstrap_room=room,
        bootstrap_host=FAKE_BOOTSTRAP_HOST,
        kv=SimpleNamespace(holds_kv=True, holds_mamba=False, retraction_backup=None),
        cache_request_handle=None,
        session=None,
        get_mm_token_counts=Mock(),
        release_mm_inputs_on_abort=Mock(),
    )
    req.finish_outside_step = lambda reason: setattr(req, "finished_reason", reason)
    return req


def _polled_reqs(polls, *, rooms):
    """Transfers of rid r0 in the given bootstrap rooms whose senders report polls."""
    reqs = []
    for room, poll in zip(rooms, polls, strict=True):
        sender = Mock(group_failure_requires_drain=False)
        sender.poll.return_value = poll
        reqs.append(_req(room=room, sender=sender))
    return reqs


def _drain_gated_sender(*, drained=False, reason="decode went away"):
    """An aborted sender whose pages a remote read still uses until drained()."""
    sender = Mock()
    sender.group_failure_requires_drain = True
    sender.poll.return_value = KVPoll.Failed
    sender.drained.return_value = drained
    sender.peek_failure_exception.return_value = (
        None if reason is None else KVTransferError(0, reason)
    )
    return sender


def _plain_sender():
    """A sender without the drain gate, whose abort recorded the failure reason."""
    sender = Mock()
    sender.failure_exception.side_effect = KVTransferError(0, "Aborted by AbortReq.")
    return sender


def _retirer():
    return release_only_retirer(tree_cache=SimpleNamespace(finish=lambda *a: None))


def _release_checkpoints(stage):
    return [
        c.kwargs["checkpoint"] for c in stage.request_retirer.release.call_args_list
    ]


class TestPPTransferReleaseConsensus(CustomTestCase):
    """A stage whose own sender changed state after it reported a terminal poll must
    still release the request through the consensus path, like every other stage."""

    def test_late_failure_on_one_stage_releases_like_the_others(self):
        stages = [_Stage([_req()]), _Stage([_req()])]
        stages[0].conclude(local_poll=KVPoll.Success, rids_to_check={R0: False})
        done = stages[1].conclude(local_poll=KVPoll.Failed, rids_to_check={R0: False})

        self.assertEqual(len(done), 1)
        self.assertEqual(_release_checkpoints(stages[0]), [True])
        self.assertEqual(_release_checkpoints(stages[1]), [True])

    def test_transient_poll_after_success_consensus_still_releases(self):
        stage = _Stage([_req()])
        done = stage.conclude(local_poll=KVPoll.Transferring, rids_to_check={R0: False})
        self.assertEqual(len(done), 1)
        self.assertEqual(_release_checkpoints(stage), [True])

    def test_failure_consensus_aborts_an_unfinished_local_sender(self):
        stage = _Stage([_req()])
        done = stage.conclude(local_poll=KVPoll.Transferring, rids_to_check={R0: True})
        self.assertEqual(len(done), 1)
        sender = stage.disagg_prefill_transfer_queue[0].disagg_kv_sender
        sender.abort.assert_called_once()
        self.assertEqual(_release_checkpoints(stage), [False])

    def test_failure_consensus_overrides_a_local_success(self):
        stage = _Stage([_req()])
        stage.conclude(local_poll=KVPoll.Success, rids_to_check={R0: True})
        stage.disagg_prefill_transfer_queue[
            0
        ].disagg_kv_sender.abort.assert_not_called()
        self.assertEqual(_release_checkpoints(stage), [False])

    @parameterized.expand(
        [
            ("failed_first", (KVPoll.Failed, KVPoll.Success), {R0: True}),
            ("failed_last", (KVPoll.Success, KVPoll.Failed), {R0: True}),
            ("both_succeeded", (KVPoll.Success, KVPoll.Success), {R0: False}),
            ("success_in_flight", (KVPoll.Success, KVPoll.Transferring), {}),
            ("failure_in_flight", (KVPoll.Failed, KVPoll.Transferring), {}),
            ("in_flight_then_success", (KVPoll.Transferring, KVPoll.Success), {}),
            ("in_flight_then_failure", (KVPoll.Transferring, KVPoll.Failed), {}),
        ]
    )
    def test_transfers_sharing_a_vote_key_conclude_together(
        self, name, polls, expected
    ):
        """Queued transfers sharing a rid and a bootstrap room are released by one
        request key: none while either is undecided, failed if either failed, in
        either queue order. Each still votes under its own store key."""
        stage = _Stage(_polled_reqs(polls, rooms=(0, 0)))
        self.assertEqual(stage.vote(), expected)
        first, second = stage.disagg_prefill_transfer_queue
        self.assertNotEqual(stage.store_key(first), stage.store_key(second))

    @parameterized.expand(
        [
            (
                "failed_and_succeeded",
                (KVPoll.Failed, KVPoll.Success),
                {("r0", 0): True, ("r0", 1): False},
            ),
            (
                "one_in_flight",
                (KVPoll.Success, KVPoll.Transferring),
                {("r0", 0): False},
            ),
        ]
    )
    def test_a_retry_reusing_the_rid_votes_apart(self, name, polls, expected):
        """A retry reusing a rid has its own bootstrap room and its own vote, so it
        concludes neither with nor after the earlier transfer."""
        self.assertEqual(_Stage(_polled_reqs(polls, rooms=(0, 1))).vote(), expected)

    @parameterized.expand([("transferred", KVPoll.Success), ("failed", KVPoll.Failed)])
    def test_a_consensus_never_concludes_a_retry_queued_after_the_vote(
        self, name, first_poll
    ):
        """The host-channel PP loop votes, then processes batch results, which can
        queue a retry reusing the rid and start its send, then applies the
        consensus. The consensus on the earlier transfer leaves the retry alone."""
        (first,) = _polled_reqs((first_poll,), rooms=(0,))
        stage = _Stage([first], retirer=_retirer())
        consensus = stage.vote()
        retry = _req(room=1)
        move([retry], stage.disagg_prefill_transfer_queue)
        with patch.object(request_retirer, "release_kv_cache"):
            done = stage.conclude(
                local_poll=KVPoll.Transferring, rids_to_check=consensus
            )
        self.assertEqual(done, [first])
        self.assertEqual(list(stage.disagg_prefill_transfer_queue), [retry])
        retry.disagg_kv_sender.abort.assert_not_called()
        self.assertIsNone(retry.finished_reason)

    def test_stale_votes_never_conclude_a_retry_after_the_release(self):
        """A retry reusing the rid and the bootstrap room, queued once the earlier
        transfer was released, votes under a fresh store key: a later stage's old
        vote, its delete not yet replicated, does not conclude it."""
        stage0 = _Stage(
            _polled_reqs((KVPoll.Success,), rooms=(0,)),
            retirer=_retirer(),
            num_stages=2,
        )
        stage1 = _Stage(
            _polled_reqs((KVPoll.Success,), rooms=(0,)),
            retirer=_retirer(),
            prev_stage=stage0,
        )
        stages = (stage0, stage1)
        old = stage1.vote()
        self.assertEqual(old, {R0: False})
        old_key = stage0.store_key(stage0.disagg_prefill_transfer_queue[0])
        with patch.object(request_retirer, "release_kv_cache") as free:
            stage0.release(local_poll=KVPoll.Success, consensus=old)
            # Stage 1 concluded too, but its vote is still in the store.
            stage1.conclude(local_poll=KVPoll.Success, rids_to_check=old)
            for stage in stages:
                self.assertEqual(list(stage.disagg_prefill_transfer_queue), [])
            self.assertEqual(stage0.maps, [{}, {old_key: 0}])
            self.assertEqual(stage0._pp_vote_keys, {})

            retries = []
            for stage, poll in zip(stages, (KVPoll.Success, KVPoll.Transferring)):
                (retry,) = _polled_reqs((poll,), rooms=(0,))
                move([retry], stage.disagg_prefill_transfer_queue)
                retries.append(retry)
            self.assertEqual(stage1.vote(), {})
            new_keys = [stage.store_key(r) for stage, r in zip(stages, retries)]
            self.assertEqual(new_keys[0], new_keys[1])
            self.assertNotEqual(new_keys[0], old_key)
            for stage in stages:
                self.assertEqual(
                    stage.conclude(local_poll=KVPoll.Success, rids_to_check={}), []
                )
        self.assertEqual(free.call_count, 2)

    def test_release_drops_only_the_released_votes_and_slots(self):
        stage0 = _Stage(
            _polled_reqs((KVPoll.Success, KVPoll.Success), rooms=(0, 1)),
            num_stages=2,
        )
        stage1 = _Stage(
            _polled_reqs((KVPoll.Success, KVPoll.Transferring), rooms=(0, 1)),
            prev_stage=stage0,
        )
        consensus = stage1.vote()
        self.assertEqual(consensus, {R0: False})
        kept = [
            stage.store_key(stage.disagg_prefill_transfer_queue[1])
            for stage in (stage0, stage1)
        ]
        for stage in (stage0, stage1):
            stage.release(local_poll=KVPoll.Success, consensus=consensus)
            self.assertEqual(
                [request_key for request_key, _ in stage._pp_vote_keys.values()],
                [("r0", 1)],
            )
        self.assertEqual(stage0.maps, [{kept[0]: 0}, {}])
        self.assertEqual(kept[0], kept[1])

    def test_failure_after_a_success_vote_wins(self):
        """An abort after a stage voted success turns its vote into a failure, and
        a later success poll does not turn it back."""
        stage0 = _Stage(_polled_reqs((KVPoll.Success,), rooms=(0,)), num_stages=3)
        stage1 = _Stage(_polled_reqs((KVPoll.Success,), rooms=(0,)), prev_stage=stage0)
        (last,) = _polled_reqs((KVPoll.Transferring,), rooms=(0,))
        stage2 = _Stage([last], prev_stage=stage1)
        self.assertEqual(stage2.vote(), {})
        stage1.disagg_prefill_transfer_queue[
            0
        ].disagg_kv_sender.poll.return_value = KVPoll.Failed
        last.disagg_kv_sender.poll.return_value = KVPoll.Success
        self.assertEqual(stage2.vote(), {R0: True})
        stage1.disagg_prefill_transfer_queue[
            0
        ].disagg_kv_sender.poll.return_value = KVPoll.Success
        self.assertEqual(stage2.vote(), {R0: True})

    def test_every_stage_votes_under_its_own_rank(self):
        """Three stages: the first decides only once the last one voted too."""
        stage0 = _Stage(_polled_reqs((KVPoll.Success,), rooms=(0,)), num_stages=3)
        stage1 = _Stage(_polled_reqs((KVPoll.Success,), rooms=(0,)), prev_stage=stage0)
        (last,) = _polled_reqs((KVPoll.Transferring,), rooms=(0,))
        stage2 = _Stage([last], prev_stage=stage1)
        self.assertEqual(
            [stage._pp_transfer_votes.rank for stage in (stage0, stage1, stage2)],
            [0, 1, 2],
        )
        self.assertEqual(stage2.vote(), {})
        key = stage0.store_key(stage0.disagg_prefill_transfer_queue[0])
        self.assertEqual(key, "transfer|r0|0|1")
        self.assertEqual(stage0.maps, [{key: 0}, {key: 0}, {}])
        last.disagg_kv_sender.poll.return_value = KVPoll.Success
        self.assertEqual(stage2.vote(), {R0: False})

    def test_every_attention_tp_rank_releases_the_same_requests(self):
        """Under attention TP 2 only rank 0 of a stage votes; PP0 broadcasts its
        decision, so every rank of every stage frees the same requests alike."""
        polls = {
            0: (KVPoll.Success, KVPoll.Success),
            1: (KVPoll.Success, KVPoll.Failed),
        }
        stages: list[list[_Stage]] = []
        for pp_rank in range(2):
            broadcast: dict[str, Consensus] = {}
            stages.append(
                [
                    _Stage(
                        _polled_reqs(polls[pp_rank], rooms=(0, 1)),
                        prev_stage=stages[0][tp_rank] if stages else None,
                        num_stages=2,
                        tp_rank=tp_rank,
                        tp_size=2,
                        broadcast=broadcast,
                    )
                    for tp_rank in range(2)
                ]
            )
        decisions = [stage.vote() for stage in stages[1]]
        decisions = [stage.vote() for stage in stages[0]] + decisions
        self.assertEqual(decisions, [{("r0", 0): False, ("r0", 1): True}] * 4)
        for pp_stages in stages:
            self.assertIsNone(pp_stages[1]._pp_transfer_votes)
        keys = ["transfer|r0|0|1", "transfer|r0|1|2"]
        self.assertEqual(
            stages[0][0].maps, [{keys[0]: 0, keys[1]: 0}, {keys[0]: 0, keys[1]: 1}]
        )
        for pp_stages, pp_decisions in zip(stages, (decisions[:2], decisions[2:])):
            for stage, decision in zip(pp_stages, pp_decisions):
                stage.release(local_poll=KVPoll.Success, consensus=decision)
                self.assertEqual(_release_checkpoints(stage), [True, False])
                self.assertEqual(stage._pp_vote_keys, {})
        self.assertEqual(stages[0][0].maps, [{}, {}])

    def test_first_stage_concludes_once_every_stage_voted(self):
        """The first stage decides from every stage's vote, and every stage gets
        that decision in the same iteration, a failure on any stage winning."""
        stage0 = _Stage(_polled_reqs((KVPoll.Success,), rooms=(0,)), num_stages=2)
        (later,) = _polled_reqs((KVPoll.Transferring,), rooms=(0,))
        stage1 = _Stage([later], prev_stage=stage0)
        self.assertEqual(stage1.vote(), {})
        later.disagg_kv_sender.poll.return_value = KVPoll.Failed
        self.assertEqual(stage1.vote(), {R0: True})

    def test_unlisted_rid_is_left_in_flight(self):
        stage = _Stage([_req()])
        self.assertEqual(
            stage.conclude(local_poll=KVPoll.Success, rids_to_check={}), []
        )
        stage.request_retirer.release.assert_not_called()

    def test_parked_request_keeps_the_bootstrap_failure_path(self):
        stage = _Stage([_req(pending_bootstrap=True)])
        stage.conclude(local_poll=KVPoll.Bootstrapping, rids_to_check={R0: True})
        stage.handle_bootstrap_failure.assert_called_once()

    def test_parked_request_concluded_as_transferred_is_rejected(self):
        stage = _Stage([_req(pending_bootstrap=True)])
        with self.assertRaisesRegex(RuntimeError, "Unexpected poll state"):
            stage.conclude(local_poll=KVPoll.WaitingForInput, rids_to_check={R0: False})


class TestPPConsensusFailureHoldsUndrainedPages(CustomTestCase):
    """A failure consensus aborts this stage's still-running sender. A backend whose
    aborted transfer may still read the pages must keep them until it drains, on
    every stage alike, and free them once; other backends free them at once."""

    def _conclude_failed(self, sender):
        req = _req(sender=sender)
        stage = _Stage([req], retirer=_retirer())
        done = stage.conclude(local_poll=KVPoll.Transferring, rids_to_check={R0: True})
        self.assertEqual(done, [req])
        sender.abort.assert_called_once()
        # The client still gets the failure now, whenever the pages go.
        self.assertIsInstance(req.finished_reason, FINISH_ABORT)
        stage.output_streamer.stream_output.assert_called_once()
        self.assertEqual(stage.output_streamer.stream_output.call_args.args[0], [req])
        return stage, req

    def test_drain_gated_sender_keeps_pages_until_every_stage_drained(self):
        sender = _drain_gated_sender()
        with patch.object(request_retirer, "release_kv_cache") as free:
            stage, req = self._conclude_failed(sender)
            free.assert_not_called()
            sender.failure_exception.assert_not_called()
            self.assertEqual(stage._deferred_chunked_sender_aborts, [req])

            # Votes on the transfer cast before it concluded may still arrive.
            stage.conclude(local_poll=KVPoll.Failed, rids_to_check={R0: True})
            free.assert_not_called()

            self.assertEqual(stage.vote(), {})
            stage.conclude(local_poll=KVPoll.Failed, rids_to_check=stage.vote())
            free.assert_not_called()

            sender.drained.return_value = True
            consensus = stage.vote()
            self.assertEqual(consensus, {pp_drain_vote_key(req): True})
            stage.conclude(local_poll=KVPoll.Failed, rids_to_check=consensus)
            free.assert_called_once_with(
                req, stage.request_retirer.tree_cache, checkpoint=False
            )
            sender.clear.assert_called_once_with()
            self.assertEqual(stage._deferred_chunked_sender_aborts, [])

            stage.conclude(local_poll=KVPoll.Failed, rids_to_check=consensus)
            free.assert_called_once()

    @parameterized.expand([("success", KVPoll.Success), ("failed", KVPoll.Failed)])
    def test_stages_whose_sender_concluded_hold_the_pages_too(self, name, local_poll):
        """Every stage frees its pages in the same iteration, or their free pages
        and so their next batches differ: a stage whose own sender already
        concluded holds the pages like the stage that is still transferring."""
        req = _req(sender=_drain_gated_sender())
        stage = _Stage([req], retirer=_retirer())
        with patch.object(request_retirer, "release_kv_cache") as free:
            stage.conclude(local_poll=local_poll, rids_to_check={R0: True})
        free.assert_not_called()
        req.disagg_kv_sender.abort.assert_not_called()
        self.assertEqual(stage._deferred_chunked_sender_aborts, [req])

    def test_stages_free_only_once_every_stage_drained(self):
        """Stage 0's sender already concluded and drained; stage 1's is still
        read. The combined vote frees nothing until both have drained."""
        reqs = [_req(sender=_drain_gated_sender(drained=True)), _req()]
        reqs[1].disagg_kv_sender = _drain_gated_sender()
        stage0 = _Stage([reqs[0]], retirer=_retirer(), num_stages=2)
        stage1 = _Stage([reqs[1]], retirer=_retirer(), prev_stage=stage0)
        with patch.object(request_retirer, "release_kv_cache") as free:
            stage0.conclude(local_poll=KVPoll.Failed, rids_to_check={R0: True})
            stage1.conclude(local_poll=KVPoll.Transferring, rids_to_check={R0: True})
            # Stage 1 has not voted yet.
            self.assertEqual(stage0.vote(), {})

            consensus = stage1.vote()
            self.assertEqual(consensus, {})
            for stage in (stage0, stage1):
                stage.conclude(local_poll=KVPoll.Failed, rids_to_check=consensus)
            free.assert_not_called()

            reqs[1].disagg_kv_sender.drained.return_value = True
            consensus = stage1.vote()
            self.assertEqual(consensus, {pp_drain_vote_key(reqs[0]): True})
            # The drain votes under its own key, apart from the transfer's.
            self.assertEqual(stage0.store_key(reqs[0], "drained"), "drained|r0|0|1")
            for stage in (stage0, stage1):
                stage.release(local_poll=KVPoll.Failed, consensus=consensus)
                self.assertEqual(stage._pp_vote_keys, {})
            self.assertEqual([c.args[0] for c in free.call_args_list], reqs)
            self.assertEqual(stage0.maps, [{}, {}])

    def test_retry_reusing_the_rid_neither_frees_nor_waits_on_the_held_abort(self):
        """A client may retry a failed rid once its abort is delivered, while the
        failed transfer's pages are still held. The retry's own poll concludes the
        retry, and frees nothing of the held transfer's."""
        held = _req(room=0, sender=_drain_gated_sender())
        retry_sender = Mock()
        retry_sender.poll.return_value = KVPoll.Success
        retry = _req(room=1, sender=retry_sender)
        stage = _Stage([held], retirer=_retirer())
        with patch.object(request_retirer, "release_kv_cache") as free:
            stage.conclude(local_poll=KVPoll.Transferring, rids_to_check={R0: True})
            move([retry], stage.disagg_prefill_transfer_queue)

            consensus = stage.vote()
            self.assertEqual(consensus, {pp_transfer_vote_key(retry): False})
            self.assertEqual(
                stage.conclude(local_poll=KVPoll.Success, rids_to_check=consensus),
                [retry],
            )
            free.assert_called_once_with(
                retry, stage.request_retirer.tree_cache, checkpoint=True
            )
            self.assertEqual(stage._deferred_chunked_sender_aborts, [held])

    def test_held_aborts_sharing_a_rid_are_freed_by_their_own_drain(self):
        """A retry that reuses the rid can fail and be held too; each held
        transfer is freed only by its own sender's drain."""
        reqs = [_req(room=room, sender=_drain_gated_sender()) for room in (0, 1)]
        stage = _Stage([reqs[0]], retirer=_retirer())
        with patch.object(request_retirer, "release_kv_cache") as free:
            stage.conclude(local_poll=KVPoll.Transferring, rids_to_check={R0: True})
            move([reqs[1]], stage.disagg_prefill_transfer_queue)
            stage.conclude(
                local_poll=KVPoll.Transferring,
                rids_to_check={pp_transfer_vote_key(reqs[1]): True},
            )

            reqs[1].disagg_kv_sender.drained.return_value = True
            stage.conclude(local_poll=KVPoll.Failed, rids_to_check=stage.vote())
            free.assert_called_once_with(
                reqs[1], stage.request_retirer.tree_cache, checkpoint=False
            )
            self.assertEqual(stage._deferred_chunked_sender_aborts, [reqs[0]])

    def _conclude_failure(self, sender, local_poll):
        """Conclude a failure consensus; return the request and its failure logs."""
        req = _req(sender=sender)
        stage = _Stage([req], retirer=_retirer())
        with (
            patch.object(request_retirer, "release_kv_cache"),
            self.assertLogs(prefill_module.logger, level=logging.DEBUG) as logs,
        ):
            stage.conclude(local_poll=local_poll, rids_to_check={R0: True})
        failures = [r for r in logs.records if "transfer failed" in r.getMessage()]
        abort_info = req.time_stats.trace_ctx.abort.call_args.kwargs["abort_info"]
        self.assertEqual(abort_info["reason"], req.finished_reason.message)
        return req, failures

    @parameterized.expand([("recorded", "decode went away"), ("unknown", None)])
    def test_held_failure_reports_the_backend_reason(self, name, reason):
        """The hold must not clear the sender, but the client, the trace and the
        log still get the backend's failure reason when this stage's transfer
        failed; a backend that records none still reports the failure."""
        sender = _drain_gated_sender(reason=reason)
        req, failures = self._conclude_failure(sender, KVPoll.Failed)
        sender.clear.assert_not_called()
        sender.failure_exception.assert_not_called()
        message = req.finished_reason.message
        self.assertIn("Prefill transfer failed", message)
        if reason is None:
            self.assertNotIn("with exception", message)
        else:
            self.assertIn(reason, message)
        self.assertEqual([r.levelno for r in failures], [logging.WARNING])

    @parameterized.expand(
        [
            ("held_transferring", True, KVPoll.Transferring),
            ("held_success", True, KVPoll.Success),
            ("plain_transferring", False, KVPoll.Transferring),
            ("plain_success", False, KVPoll.Success),
        ]
    )
    def test_failure_from_another_stage_is_not_blamed_on_this_stage(
        self, name, held, local_poll
    ):
        """A healthy stage's sender records at most the abort that follows another
        stage's failure; reporting that as the cause, at warning on every such
        stage, would misattribute it. Cleanup still runs as for any failure."""
        if held:
            sender = _drain_gated_sender(reason="Aborted by AbortReq.")
        else:
            sender = _plain_sender()
        req, failures = self._conclude_failure(sender, local_poll)
        message = req.finished_reason.message
        self.assertIn("Failed on another pipeline stage", message)
        self.assertNotIn("AbortReq", message)
        self.assertEqual([r.levelno for r in failures], [logging.DEBUG])
        if held:
            sender.clear.assert_not_called()
            sender.peek_failure_exception.assert_not_called()
        else:
            sender.failure_exception.assert_called_once_with()

    def test_sender_without_drain_gate_frees_pages_at_once(self):
        sender = Mock()
        sender.failure_exception.side_effect = RuntimeError("peer went away")
        with patch.object(request_retirer, "release_kv_cache") as free:
            stage, req = self._conclude_failed(sender)
            free.assert_called_once_with(
                req, stage.request_retirer.tree_cache, checkpoint=False
            )
        sender.failure_exception.assert_called_once()
        self.assertEqual(stage._deferred_chunked_sender_aborts, [])


class TestPPTransferredConsensusLogging(CustomTestCase):
    def test_late_non_success_poll_warns_once_without_the_rid(self):
        """Every stage of every such request hits this; one warning, per-rid debug."""
        stage = _Stage([_req("rid-a"), _req("rid-b")])
        # warning_once remembers messages for the process; start from none.
        logging.Logger.warning_once.cache_clear()
        with self.assertLogs(prefill_module.logger, level=logging.DEBUG) as logs:
            stage.conclude(
                local_poll=KVPoll.Transferring,
                rids_to_check={("rid-a", 0): False, ("rid-b", 0): False},
            )
        warnings = [
            r.getMessage() for r in logs.records if r.levelno >= logging.WARNING
        ]
        debugs = [r.getMessage() for r in logs.records if r.levelno == logging.DEBUG]
        self.assertEqual(len(warnings), 1)
        self.assertFalse(any("rid-" in message for message in warnings))
        self.assertTrue(any("rid-a" in message for message in debugs))
        self.assertTrue(any("rid-b" in message for message in debugs))


if __name__ == "__main__":
    unittest.main()
