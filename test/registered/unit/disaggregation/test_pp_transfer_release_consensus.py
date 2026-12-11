"""PP prefill: every stage releases a consensus-concluded transfer the same way."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation import prefill as prefill_module
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Stage(SchedulerDisaggregationPrefillMixin):
    """One PP stage with only what the transfer-queue conclusion touches."""

    def __init__(self, reqs):
        self.disagg_prefill_transfer_queue = list(reqs)
        self.attn_cp_cpu_group = None
        self.attn_tp_cpu_group = None
        self.request_retirer = Mock()
        self.output_streamer = Mock()
        self.metrics_reporter = SimpleNamespace(enable_metrics=False)
        self.metrics_collector = Mock()
        self.req_to_metadata_buffer_idx_allocator = Mock()
        self.batch_result_processor = Mock()
        self._release_consensus_sender_aborts = Mock()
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
            get_parallel().override(tp_rank=0, pp_rank=1),
        ):
            return self.process_disagg_prefill_transfer_queue(rids_to_check)


def _req(rid="r0", *, pending_bootstrap=False):
    sender = Mock()
    sender.failure_exception.side_effect = RuntimeError("peer went away")
    sender.get_transfer_metric.return_value = None
    return SimpleNamespace(
        rid=rid,
        pending_bootstrap=pending_bootstrap,
        disagg_kv_sender=sender,
        finished_reason=None,
        return_routed_experts=False,
        return_logprob=False,
        finish_outside_step=Mock(),
        time_stats=Mock(),
        bootstrap_room=0,
        bootstrap_host=FAKE_BOOTSTRAP_HOST,
    )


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


if __name__ == "__main__":
    unittest.main()
