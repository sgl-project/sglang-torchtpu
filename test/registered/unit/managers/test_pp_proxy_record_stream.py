"""A stage records its received PP proxy tensors on the forward stream only when
the forward runs on a stream of its own (``use_overlap_streams``). A single-queue
backend forwards on the stream that received them and may not implement
``record_stream`` at all (torch_tpu has no ``aten::record_stream``)."""

import unittest
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _record_stream_unsupported(tensor, stream):
    raise RuntimeError(
        "operator 'aten::record_stream' is not implemented for this device"
    )


class TestPPProxyRecordStream(CustomTestCase):
    def _stage(self, use_overlap_streams):
        stage = SchedulerPPMixin()
        stage.use_overlap_streams = use_overlap_streams
        stage.forward_stream = object()
        stage.forward_stream_ctx = nullcontext()
        stage._pp_wait_forward_dependencies = mock.Mock()
        stage.device_module = SimpleNamespace(Event=mock.Mock)
        stage.pp_group = SimpleNamespace(is_last_rank=False, is_first_rank=False)
        stage.run_batch = mock.Mock(
            return_value=SimpleNamespace(
                can_run_cuda_graph=False,
                spec_verify_out_cache_loc=None,
                fpm_timing=None,
                routed_experts_output=None,
                forward_launch=None,
                unified_forward_done=None,
            )
        )
        return stage

    def _launch(self, stage, received):
        batch = SimpleNamespace(reqs=[], spec_algorithm=SpeculativeAlgorithm.NONE)
        with (
            mock.patch("sglang.srt.managers.scheduler_pp_mixin.set_time_batch"),
            mock.patch.object(torch.accelerator, "current_stream", mock.Mock()),
        ):
            stage._pp_launch_batch(0, batch, received, [None], deque())
        stage.run_batch.assert_called_once()

    def _received(self):
        # A received hidden state off the host (meta: not CPU, no storage) and
        # a host tensor, which is never recorded.
        return PPProxyTensors(
            {
                "hidden_states": torch.empty(4, 8, device="meta"),
                "positions": torch.zeros(4, dtype=torch.int64),
            }
        )

    def test_single_queue_backend_does_not_record_stream(self):
        stage = self._stage(use_overlap_streams=False)
        with mock.patch.object(
            torch.Tensor, "record_stream", _record_stream_unsupported
        ):
            self._launch(stage, self._received())

    def test_multi_stream_backend_records_device_tensors_on_forward_stream(self):
        stage = self._stage(use_overlap_streams=True)
        received = self._received()
        recorded = []
        with mock.patch.object(
            torch.Tensor,
            "record_stream",
            lambda tensor, stream: recorded.append((tensor, stream)),
        ):
            self._launch(stage, received)
        self.assertEqual(len(recorded), 1)
        self.assertIs(recorded[0][0], received.tensors["hidden_states"])
        self.assertIs(recorded[0][1], stage.forward_stream)
        stage._pp_wait_forward_dependencies.assert_called_once()


if __name__ == "__main__":
    unittest.main()
