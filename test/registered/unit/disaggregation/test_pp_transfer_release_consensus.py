"""PP prefill: every stage releases a consensus-concluded transfer the same way."""

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation import prefill as prefill_module
from sglang.srt.disaggregation import utils as disagg_utils
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import pp_drain_vote_key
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
    get_rids = SchedulerPPMixin.get_rids

    def __init__(self, reqs, *, retirer=None):
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        move(reqs, self.disagg_prefill_transfer_queue)
        self._deferred_chunked_sender_aborts = []
        self.pp_group = SimpleNamespace(is_first_rank=True)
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


def _req(rid="r0", *, pending_bootstrap=False, sender=None):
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
        bootstrap_room=0,
        bootstrap_host=FAKE_BOOTSTRAP_HOST,
        kv=SimpleNamespace(holds_kv=True, holds_mamba=False, retraction_backup=None),
        cache_request_handle=None,
        session=None,
        get_mm_token_counts=Mock(),
        release_mm_inputs_on_abort=Mock(),
    )
    req.finish_outside_step = lambda reason: setattr(req, "finished_reason", reason)
    return req


def _drain_gated_sender():
    """An aborted sender whose pages a remote read still uses until drained()."""
    sender = Mock()
    sender.group_failure_requires_drain = True
    sender.poll.return_value = KVPoll.Failed
    sender.drained.return_value = False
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
        stages[0].conclude(local_poll=KVPoll.Success, rids_to_check={"r0": False})
        done = stages[1].conclude(local_poll=KVPoll.Failed, rids_to_check={"r0": False})

        self.assertEqual(len(done), 1)
        self.assertEqual(_release_checkpoints(stages[0]), [True])
        self.assertEqual(_release_checkpoints(stages[1]), [True])

    def test_transient_poll_after_success_consensus_still_releases(self):
        stage = _Stage([_req()])
        done = stage.conclude(
            local_poll=KVPoll.Transferring, rids_to_check={"r0": False}
        )
        self.assertEqual(len(done), 1)
        self.assertEqual(_release_checkpoints(stage), [True])

    def test_failure_consensus_aborts_an_unfinished_local_sender(self):
        stage = _Stage([_req()])
        done = stage.conclude(
            local_poll=KVPoll.Transferring, rids_to_check={"r0": True}
        )
        self.assertEqual(len(done), 1)
        sender = stage.disagg_prefill_transfer_queue[0].disagg_kv_sender
        sender.abort.assert_called_once()
        self.assertEqual(_release_checkpoints(stage), [False])

    def test_failure_consensus_overrides_a_local_success(self):
        stage = _Stage([_req()])
        stage.conclude(local_poll=KVPoll.Success, rids_to_check={"r0": True})
        stage.disagg_prefill_transfer_queue[
            0
        ].disagg_kv_sender.abort.assert_not_called()
        self.assertEqual(_release_checkpoints(stage), [False])

    def test_unlisted_rid_is_left_in_flight(self):
        stage = _Stage([_req()])
        self.assertEqual(
            stage.conclude(local_poll=KVPoll.Success, rids_to_check={}), []
        )
        stage.request_retirer.release.assert_not_called()

    def test_parked_request_keeps_the_bootstrap_failure_path(self):
        stage = _Stage([_req(pending_bootstrap=True)])
        stage.conclude(local_poll=KVPoll.Bootstrapping, rids_to_check={"r0": True})
        stage.handle_bootstrap_failure.assert_called_once()

    def test_parked_request_concluded_as_transferred_is_rejected(self):
        stage = _Stage([_req(pending_bootstrap=True)])
        with self.assertRaisesRegex(RuntimeError, "Unexpected poll state"):
            stage.conclude(
                local_poll=KVPoll.WaitingForInput, rids_to_check={"r0": False}
            )


class TestPPConsensusFailureHoldsUndrainedPages(CustomTestCase):
    """A failure consensus aborts this stage's still-running sender. A backend whose
    aborted transfer may still read the pages must keep them until it drains, on
    every stage alike, and free them once; other backends free them at once."""

    def _conclude_failed(self, sender):
        req = _req(sender=sender)
        stage = _Stage([req], retirer=_retirer())
        done = stage.conclude(
            local_poll=KVPoll.Transferring, rids_to_check={"r0": True}
        )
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
            stage.conclude(local_poll=KVPoll.Failed, rids_to_check={"r0": True})
            free.assert_not_called()

            self.assertEqual(stage.vote(), {})
            stage.conclude(local_poll=KVPoll.Failed, rids_to_check=stage.vote())
            free.assert_not_called()

            sender.drained.return_value = True
            consensus = stage.vote()
            self.assertEqual(consensus, {pp_drain_vote_key("r0"): True})
            stage.conclude(local_poll=KVPoll.Failed, rids_to_check=consensus)
            free.assert_called_once_with(
                req, stage.request_retirer.tree_cache, checkpoint=False
            )
            sender.clear.assert_called_once_with()
            self.assertEqual(stage._deferred_chunked_sender_aborts, [])

            stage.conclude(local_poll=KVPoll.Failed, rids_to_check=consensus)
            free.assert_called_once()

    def test_stages_whose_sender_concluded_hold_the_pages_too(self):
        """Every stage frees its pages in the same iteration, or their free pages
        and so their next batches differ: a stage whose own sender already
        concluded holds the pages like the stage that is still transferring."""
        for local_poll in (KVPoll.Success, KVPoll.Failed):
            with self.subTest(local_poll=local_poll):
                req = _req(sender=_drain_gated_sender())
                stage = _Stage([req], retirer=_retirer())
                with patch.object(request_retirer, "release_kv_cache") as free:
                    stage.conclude(local_poll=local_poll, rids_to_check={"r0": True})
                free.assert_not_called()
                req.disagg_kv_sender.abort.assert_not_called()
                self.assertEqual(stage._deferred_chunked_sender_aborts, [req])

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
        with self.assertLogs(prefill_module.logger, level=logging.DEBUG) as logs:
            stage.conclude(
                local_poll=KVPoll.Transferring,
                rids_to_check={"rid-a": False, "rid-b": False},
            )
        warnings = [
            r.getMessage() for r in logs.records if r.levelno >= logging.WARNING
        ]
        debugs = [r.getMessage() for r in logs.records if r.levelno == logging.DEBUG]
        self.assertLessEqual(len(warnings), 1)
        self.assertFalse(any("rid-" in message for message in warnings))
        self.assertTrue(any("rid-a" in message for message in debugs))
        self.assertTrue(any("rid-b" in message for message in debugs))


if __name__ == "__main__":
    unittest.main()
