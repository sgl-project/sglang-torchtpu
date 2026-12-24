"""The PP prefill row trace logs each consensus release once per pipeline."""

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import patches
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _released_req(rid: str, aborted: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        rid=rid,
        finished_reason=FINISH_ABORT("aborted") if aborted else None,
        time_stats=SimpleNamespace(
            forward_entry_time=1.0,
            prefill_transfer_queue_entry_time=1.5,
            completion_time=2.25,
        ),
    )


class TestPPPrefillRowTrace(CustomTestCase):
    def _traced(self, *, enabled: bool = True) -> Mock:
        """Install the patch over a fake original; return that original."""
        original = Mock()
        # The patch binds get_parallel when installed.
        self._parallel = SimpleNamespace(attn_tp_rank=0, attn_cp_rank=0)
        get_parallel = patch(
            "sglang.srt.runtime_context.get_parallel",
            side_effect=lambda: self._parallel,
        )
        get_parallel.start()
        self.addCleanup(get_parallel.stop)
        for target, attr, value in (
            (patches, "_pp_prefill_row_trace_patched", False),
            (
                SchedulerDisaggregationPrefillMixin,
                "process_disagg_prefill_transfer_queue",
                original,
            ),
        ):
            patcher = patch.object(target, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        with tpu_envs.SGLANG_TPU_PP_PREFILL_ROW_TRACE.override(enabled):
            patches._patch_pp_prefill_row_trace()
        return original

    def _process(self, *, first_rank=True, tp_rank=0, cp_rank=0, rids_to_check):
        released = [_released_req("a"), _released_req("b", aborted=True)]
        self._original.return_value = released
        scheduler = SimpleNamespace(pp_group=SimpleNamespace(is_first_rank=first_rank))
        self._parallel = SimpleNamespace(attn_tp_rank=tp_rank, attn_cp_rank=cp_rank)
        process = (
            SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue
        )
        self.assertIs(process(scheduler, rids_to_check), released)
        self._original.assert_called_once_with(scheduler, rids_to_check)
        self._original.reset_mock()

    def setUp(self):
        super().setUp()
        self._original = self._traced()

    def test_logs_each_release_on_the_first_stage_attention_rank_0(self):
        with self.assertLogs(patches.logger, level=logging.INFO) as logs:
            self._process(rids_to_check={("a", 0): False})
        messages = [r.getMessage() for r in logs.records]
        self.assertEqual(len(messages), 2)
        self.assertIn("rid=a ok", messages[0])
        self.assertIn("launch->result 500.0 ms", messages[0])
        self.assertIn("result->release 750.0 ms", messages[0])
        self.assertIn("hold 1250.0 ms", messages[0])
        self.assertIn("rid=b aborted", messages[1])

    def test_silent_off_rank_0_on_later_stages_and_without_a_consensus(self):
        for kwargs in (
            dict(tp_rank=1, rids_to_check={}),
            dict(cp_rank=1, rids_to_check={}),
            dict(first_rank=False, rids_to_check={}),
            dict(rids_to_check=None),
        ):
            with (
                self.subTest(**kwargs),
                self.assertNoLogs(patches.logger, level=logging.INFO),
            ):
                self._process(**kwargs)


class TestPPPrefillRowTraceGate(CustomTestCase):
    def test_disabled_trace_leaves_the_method_alone(self):
        original = Mock()
        with (
            patch.object(patches, "_pp_prefill_row_trace_patched", False),
            patch.object(
                SchedulerDisaggregationPrefillMixin,
                "process_disagg_prefill_transfer_queue",
                original,
            ),
            tpu_envs.SGLANG_TPU_PP_PREFILL_ROW_TRACE.override(False),
        ):
            patches._patch_pp_prefill_row_trace()
            self.assertIs(
                SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue,
                original,
            )

    def test_trace_is_on_by_default(self):
        self.assertTrue(tpu_envs.SGLANG_TPU_PP_PREFILL_ROW_TRACE.default)


if __name__ == "__main__":
    unittest.main()
