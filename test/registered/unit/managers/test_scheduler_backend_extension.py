# SPDX-License-Identifier: Apache-2.0
"""In-tree defaults of the scheduler extension a platform may replace."""

import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.backend_extension import (
    SchedulerExtension,
)
from sglang.srt.platforms.interface import SRTPlatform

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSchedulerExtensionDefaults(CustomTestCase):
    def test_platforms_default_to_the_in_tree_extension(self):
        self.assertIs(
            SRTPlatform.get_scheduler_extension_cls(object()), SchedulerExtension
        )

    def test_each_scheduler_gets_its_own_platform_extension(self):
        class _Extension(SchedulerExtension):
            pass

        platform = Mock(**{"get_scheduler_extension_cls.return_value": _Extension})
        with patch("sglang.srt.managers.scheduler.current_platform", platform):
            first = Scheduler.__new__(Scheduler)
            second = Scheduler.__new__(Scheduler)
            first.init_scheduler_extension()
            second.init_scheduler_extension()
        self.assertIs(type(first.scheduler_extension), _Extension)
        self.assertIsNot(first.scheduler_extension, second.scheduler_extension)

    def test_relay_and_kv_defaults_keep_the_scheduler_behavior(self):
        ext = SchedulerExtension()
        algorithm = Mock()
        self.assertIs(
            ext.create_future_map(algorithm, "cpu", "pool", extra=1),
            algorithm.create_future_map.return_value,
        )
        algorithm.create_future_map.assert_called_once_with("cpu", "pool", extra=1)

        # The scheduler keeps its own copy-stream readback.
        result = Mock()
        self.assertFalse(
            ext.copy_result_to_cpu(
                result, return_logprob=True, return_hidden_states=False
            )
        )
        result.copy_to_cpu.assert_not_called()

        fence_inputs = dict(
            forward_may_outlive_scheduling=True,
            disaggregation_mode="decode",
            enable_hierarchical_cache=True,
        )
        self.assertIsNone(ext.init_result_copier(enable_overlap=True, **fence_inputs))
        self.assertIsNone(
            ext.create_kv_free_fence(
                allocator=None,
                device_module=None,
                spec_algorithm=None,
                tree_cache=None,
                **fence_inputs,
            )
        )

    def test_admission_and_pipeline_defaults_keep_the_scheduler_behavior(self):
        ext = SchedulerExtension()
        self.assertIsInstance(ext.graph_warmup_context(), nullcontext)
        self.assertEqual(
            ext.prefill_adder_options(
                PrefillAdder,
                waiting_queue=[],
                chunked_req=None,
                mbs=(),
                last_mbs=(),
                tree_cache=None,
            ),
            (PrefillAdder, {}),
        )
        self.assertIsNone(
            ext.hicache_load_page_ids(
                disaggregation_mode="prefill",
                load_indices=[Mock()],
                allocator=Mock(page_size=1),
            )
        )
        senders = [Mock(**{"drained.return_value": d}) for d in (True, False)]
        self.assertEqual(ext.group_drained(senders, (None,)), [True, False])
        for sender in senders:
            sender.poll.assert_not_called()
        # Lazy: the scheduler releases a drained sender before polling the next.
        drained = ext.poll_drained(senders, (None,))
        self.assertTrue(next(drained))
        senders[0].poll.assert_called_once_with()
        senders[1].poll.assert_not_called()
        self.assertEqual(list(drained), [False])
        senders[1].poll.assert_called_once_with()
        self.assertIsNone(
            ext.create_pipeline_transport(
                model_runner=None,
                pp_group=None,
                stage_group=None,
                world_group=None,
                depth=1,
            )
        )

    def test_early_send_defaults_record_stream_event_only_under_overlap(self):
        ext = SchedulerExtension()
        self.assertIsNone(ext.update_early_send_inflight_writes(Mock(), None))
        self.assertIsNone(ext.update_early_send_inflight_writes(Mock(), Mock()))

        recorded = []

        class _Event:
            def record(self, stream):
                recorded.append(stream)

        stream = object()
        device_module = Mock(Event=Mock(side_effect=_Event))

        # Overlap off: no stream event recorded, cached_end unchanged.
        sender_no_overlap = Mock(_early_send_wait_event=None)
        req_no_overlap = Mock(disagg_kv_sender=sender_no_overlap)
        sched_no_overlap = Mock(
            enable_overlap=False,
            device_module=device_module,
            forward_stream=stream,
        )
        self.assertEqual(
            ext.prepare_cached_prefix_early_send(sched_no_overlap, req_no_overlap, 32),
            32,
        )
        self.assertIsNone(sender_no_overlap._early_send_wait_event)
        self.assertEqual(recorded, [])

        # Overlap on: records forward_stream event on sender, cached_end unchanged.
        sender_overlap = Mock(_early_send_wait_event=None)
        req_overlap = Mock(disagg_kv_sender=sender_overlap)
        sched_overlap = Mock(
            enable_overlap=True,
            device_module=device_module,
            forward_stream=stream,
        )
        self.assertEqual(
            ext.prepare_cached_prefix_early_send(
                sched_overlap, req_overlap, 64, hicache_load_page_ids=Mock()
            ),
            64,
        )
        self.assertIsInstance(sender_overlap._early_send_wait_event, _Event)
        self.assertEqual(recorded, [stream])


if __name__ == "__main__":
    unittest.main()
