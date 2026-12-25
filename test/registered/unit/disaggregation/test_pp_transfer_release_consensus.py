"""PP prefill: every stage releases a consensus-concluded transfer the same way."""

import logging
import unittest
from types import SimpleNamespace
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


class _Stage(SchedulerDisaggregationPrefillMixin):
    """One PP stage with only what the transfer-queue conclusion touches."""

    _defer_aborted_page_release = Scheduler._defer_aborted_page_release
    _release_consensus_sender_aborts = Scheduler._release_consensus_sender_aborts
    _pp_pd_get_prefill_transferred_ids = (
        SchedulerPPMixin._pp_pd_get_prefill_transferred_ids
    )

    def __init__(self, reqs, *, retirer=None, prev_stage=None):
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        move(reqs, self.disagg_prefill_transfer_queue)
        self._deferred_chunked_sender_aborts = []
        self.pp_group = SimpleNamespace(is_first_rank=prev_stage is None)
        self._pp_recv_pyobj_from_prev_stage = lambda: prev_stage.vote()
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
        with (
            patch.object(
                prefill_module,
                "poll_and_all_reduce_attn_cp_tp_group",
                return_value=[local_poll] * len(self.disagg_prefill_transfer_queue),
            ),
            patch.object(prefill_module, "maybe_release_metadata_buffer"),
            get_parallel().override(tp_rank=0, pp_rank=1, pp_size=2),
        ):
            return self.process_disagg_prefill_transfer_queue(rids_to_check)

    def vote(self):
        """This stage's release-consensus votes: its senders' polls through the
        drain gate of a single-rank attention group."""

        def poll(pollers, *groups):
            polls = [poller.poll() for poller in pollers]
            return disagg_utils._gate_group_failure_on_drain(polls, pollers, [])

        with patch.object(
            scheduler_pp_mixin, "poll_and_all_reduce_attn_cp_tp_group", side_effect=poll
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
    def test_transfers_sharing_a_vote_key_vote_once_all_concluded(
        self, name, polls, expected
    ):
        """Queued transfers sharing a rid and a bootstrap room are concluded by one
        vote: none while either is in flight, failed if either failed, in either
        queue order."""
        self.assertEqual(_Stage(_polled_reqs(polls, rooms=(0, 0))).vote(), expected)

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
        """The PP loop votes, then processes batch results, which can queue a retry
        reusing the rid and start its send, then applies the consensus. The
        consensus on the earlier transfer leaves the running retry alone."""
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
        stage0 = _Stage([reqs[0]], retirer=_retirer())
        stage1 = _Stage([reqs[1]], retirer=_retirer(), prev_stage=stage0)
        with patch.object(request_retirer, "release_kv_cache") as free:
            stage0.conclude(local_poll=KVPoll.Failed, rids_to_check={R0: True})
            stage1.conclude(local_poll=KVPoll.Transferring, rids_to_check={R0: True})
            self.assertEqual(stage0.vote(), {pp_drain_vote_key(reqs[0]): True})

            consensus = stage1.vote()
            self.assertEqual(consensus, {})
            for stage in (stage0, stage1):
                stage.conclude(local_poll=KVPoll.Failed, rids_to_check=consensus)
            free.assert_not_called()

            reqs[1].disagg_kv_sender.drained.return_value = True
            consensus = stage1.vote()
            for stage in (stage0, stage1):
                stage.conclude(local_poll=KVPoll.Failed, rids_to_check=consensus)
            self.assertEqual([c.args[0] for c in free.call_args_list], reqs)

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
