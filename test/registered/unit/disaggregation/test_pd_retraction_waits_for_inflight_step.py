"""A P/D decode retraction that copies a recurrent state to the host waits until no
step of the batch is in flight.

A decode step updates a request's recurrent state in place. Under the overlap
scheduler the next pass retracts while the last step still runs, so a state copy
holds that step's input token while the KV copy stops before it, and the resumed
request decodes the token again. The scheduler skips the pass instead; the loop
processes the in-flight result and the next pass retracts.

A state pool that cannot copy its slots to the host (TPU recurrent state in
speculative checkpoint windows) has the prefill recompute a retracted request
instead, so nothing waits and nothing is copied.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.mem_cache.common import (  # noqa: E402
    backup_kv_cache,
    retraction_needs_rebootstrap,
    retraction_waits_for_inflight_step,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _allocator(*, state=True, copies_slots_to_host=True):
    return SimpleNamespace(
        state=(
            SimpleNamespace(
                backs_up_state=True, copies_slots_to_host=copies_slots_to_host
            )
            if state
            else None
        ),
        state_slots=SimpleNamespace(available_size=lambda: 0) if state else None,
        get_kvcache=lambda: SimpleNamespace(device=torch.device("cpu")),
    )


def _req(inflight_steps):
    return SimpleNamespace(inflight_steps=inflight_steps, offload_kv_cache=Mock())


class _Batch:
    """A decode batch under memory pressure."""

    def __init__(self, reqs):
        self.reqs = reqs
        self.batch_is_full = True
        self.retract_decode = Mock(return_value=([], 0.5, []))
        self.prepare_for_decode = Mock()

    def batch_size(self):
        return len(self.reqs)

    def is_empty(self):
        return not self.reqs

    def filter_batch(self, reqs_to_exclude=()):
        self.reqs = [r for r in self.reqs if r not in reqs_to_exclude]

    def check_decode_mem(self, selected_indices=None):
        return False


class TestRetractionWaitsForInflightStep(CustomTestCase):
    def test_waits_while_a_state_copy_would_hold_an_inflight_token(self):
        self.assertTrue(
            retraction_waits_for_inflight_step(
                [_req(1), _req(1)], _allocator(), "cpu_tensor"
            )
        )

    def test_retracts_at_once_when_the_copy_matches_the_kv(self):
        cases = {
            "no step in flight": ([_req(0), _req(0)], _allocator(), "cpu_tensor"),
            "one request is never retracted": ([_req(1)], _allocator(), "cpu_tensor"),
            "no recurrent state": (
                [_req(1), _req(1)],
                _allocator(state=False),
                "cpu_tensor",
            ),
            "no backup": ([_req(1), _req(1)], _allocator(), "none"),
        }
        for name, args in cases.items():
            with self.subTest(name):
                self.assertFalse(retraction_waits_for_inflight_step(*args))

    def test_backup_refuses_a_state_copy_under_an_inflight_step(self):
        busy, idle = _req(1), _req(0)
        backups = [
            backup_kv_cache(req, None, None, _allocator(), "cpu_tensor")
            for req in (busy, idle)
        ]
        self.assertEqual(backups, [False, True])
        busy.offload_kv_cache.assert_not_called()
        idle.offload_kv_cache.assert_called_once()

    def test_backup_declines_a_cache_its_pools_cannot_copy(self):
        """A pool raising NotImplementedError (a TPU DCP split-MLA pool) has the
        request aborted, not the scheduler."""
        req = _req(0)
        req.rid = "r"
        req.offload_kv_cache.side_effect = NotImplementedError("DCP stripes")
        with self.assertLogs("sglang.srt.mem_cache.common", "WARNING"):
            self.assertFalse(
                backup_kv_cache(req, None, None, _allocator(), "cpu_tensor")
            )


class TestRetractionRecomputesUncopyableState(CustomTestCase):
    def setUp(self):
        self.allocator = _allocator(copies_slots_to_host=False)

    def test_prefill_recomputes_the_request(self):
        self.assertTrue(retraction_needs_rebootstrap(self.allocator))
        self.assertFalse(retraction_needs_rebootstrap(_allocator()))
        req = _req(1)
        req.resumable_by_rebootstrap = True
        self.assertTrue(backup_kv_cache(req, None, None, self.allocator, "cpu_tensor"))
        req.offload_kv_cache.assert_not_called()

    def test_retraction_waits_for_no_copy(self):
        reqs = [_req(1), _req(1)]
        self.assertFalse(
            retraction_waits_for_inflight_step(reqs, self.allocator, "cpu_tensor")
        )

    def test_request_the_prefill_cannot_recompute_is_aborted(self):
        req = _req(0)
        req.resumable_by_rebootstrap = False
        self.assertFalse(backup_kv_cache(req, None, None, self.allocator, "cpu_tensor"))
        req.offload_kv_cache.assert_not_called()


class TestDecodeSkipsTheRetractingPass(CustomTestCase):
    def setUp(self):
        enter_scope(
            self,
            published_topology(
                disaggregation_mode="decode",
                disaggregation_decode_retraction_backup="cpu_tensor",
            ),
        )

    def _scheduler(self):
        s = Scheduler.__new__(Scheduler)
        s.scheduler_stage_metrics = None
        s.disaggregation_mode = DisaggregationMode.DECODE
        s.enable_skip_finishing_decode = False
        s.uocr_runtime = None
        s.forward_ct = 1
        s.decode_offload_manager = None
        s.tree_cache = SimpleNamespace(token_to_kv_pool_allocator=_allocator())
        s.token_to_kv_pool_allocator = SimpleNamespace(available_size=lambda: 0)
        s.new_token_ratio_tracker = SimpleNamespace(current=0.5)
        s.metrics_reporter = MagicMock()
        s.request_retirer = Mock()
        s.retraction_draft_kv_pools = ()
        s._add_request_to_queue = Mock()
        return s

    def test_skips_the_step_while_a_step_is_in_flight(self):
        batch = _Batch([_req(1), _req(1)])
        self.assertIsNone(self._scheduler().update_running_batch(batch))
        batch.retract_decode.assert_not_called()
        batch.prepare_for_decode.assert_not_called()
        self.assertFalse(batch.batch_is_full)

    def test_retracts_once_the_result_is_processed(self):
        batch = _Batch([_req(0), _req(0)])
        self.assertIs(self._scheduler().update_running_batch(batch), batch)
        batch.retract_decode.assert_called_once()
        batch.prepare_for_decode.assert_called_once()

    def test_skipped_pass_keeps_the_requests_running(self):
        s = self._scheduler()
        s.get_new_prebuilt_batch = Mock(return_value=None)
        s.waiting_queue = []
        s.update_running_batch = Mock(return_value=None)
        s.dp_attn_adapter = Mock()
        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = lambda b: b
        batch = _Batch([_req(1), _req(1)])
        plan = s.get_next_disagg_decode_batch_to_run(batch)
        self.assertIsNone(plan.batch_to_run)
        self.assertIs(plan.running_batch, batch)
        self.assertEqual(len(batch.reqs), 2)


if __name__ == "__main__":
    unittest.main()
