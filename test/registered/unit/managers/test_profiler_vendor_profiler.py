"""SchedulerProfilerManager runs a platform's vendor profiler from
SRTPlatform.get_vendor_profiler in place of torch.profiler."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components import profiler_manager as profiler_module
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.platforms.interface import SRTPlatform
from sglang.test.test_utils import CustomTestCase


class _RecordingProfiler:
    replaces_torch_profiler = True

    def __init__(self, calls):
        self.calls = calls

    def start(self):
        self.calls.append("start")

    def stop(self, *, export):
        self.calls.append(("stop", export))


class _VendorPlatform(SRTPlatform):
    """A platform with its own profiler for the "TPU" activity."""

    def __init__(self):
        self.calls = []

    def get_vendor_profiler(self, activity, context):
        self.calls.append(("build", activity, context))
        return _RecordingProfiler(self.calls)

    def synchronize(self):
        self.calls.append("synchronize")


class TestVendorProfilerSeam(CustomTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output_dir = Path(tmp.name)
        self.cpu_group = object()
        parallel = types.SimpleNamespace(
            tp_rank=3, num_dp_ranks=2, dp_rank=1, pp_size=1, moe_ep_size=1
        )
        device = types.SimpleNamespace(gpu_id=3, base_gpu_id=0)
        for target in (
            envs.SGLANG_PROFILE_V2.override(False),
            patch.object(
                profiler_module,
                "get_dp_tp_group",
                return_value=types.SimpleNamespace(cpu_group=self.cpu_group),
            ),
            patch.object(profiler_module, "get_parallel", return_value=parallel),
            patch.object(profiler_module, "get_device", return_value=device),
        ):
            target.__enter__()
            self.addCleanup(target.__exit__, None, None, None)

    def _manager(self, platform, activities):
        patcher = patch.object(profiler_module, "current_platform", platform)
        patcher.start()
        self.addCleanup(patcher.stop)
        manager = profiler_module.SchedulerProfilerManager(get_forward_ct=lambda: 0)
        result = manager._init_profile(
            output_dir=str(self.output_dir),
            start_step=None,
            num_steps=None,
            activities=activities,
            with_stack=None,
            record_shapes=None,
            profile_by_stage=False,
            profile_id="pid",
        )
        self.assertTrue(result.success)
        return manager

    def test_device_activity_runs_the_vendor_profiler_for_one_rank(self):
        platform = _VendorPlatform()
        manager = self._manager(platform, ["CPU", "TPU"])

        self.assertTrue(manager._start_profile().success)
        self.assertTrue(manager._stop_profile().success)

        (build, *lifecycle) = platform.calls
        self.assertEqual(lifecycle, ["start", ("stop", True)])
        self.assertEqual(build[1], "TPU")
        context = build[2]
        self.assertEqual(
            context.output_dir, str(self.output_dir / "profile-pid-TP-3-DP-1")
        )
        self.assertIs(context.cpu_group, self.cpu_group)
        self.assertEqual(context.tp_rank, 3)
        self.assertFalse(context.first_rank_in_node)
        self.assertEqual(context.activities, ("CPU", "TPU"))
        self.assertIsNone(manager.vendor_profiler)
        self.assertFalse(manager.profile_in_progress)

    def test_staged_capture_gets_its_own_directory_and_drains_first(self):
        platform = _VendorPlatform()
        manager = self._manager(platform, ["TPU"])

        manager._start_profile(stage=ForwardMode.DECODE)
        manager._stop_profile(stage=ForwardMode.DECODE)

        (build, *lifecycle) = platform.calls
        self.assertEqual(
            build[2].output_dir, str(self.output_dir / "profile-pid-DECODE-TP-3-DP-1")
        )
        self.assertEqual(lifecycle, ["start", "synchronize", ("stop", True)])

    def test_platform_without_a_vendor_profiler_records_nothing(self):
        manager = self._manager(SRTPlatform(), ["TPU"])

        self.assertTrue(manager._start_profile().success)
        self.assertIsNone(manager.vendor_profiler)
        self.assertTrue(manager.profile_in_progress)
        self.assertTrue(manager._stop_profile().success)


if __name__ == "__main__":
    unittest.main()
