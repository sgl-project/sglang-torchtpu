"""SchedulerProfilerManager resolves vendor profilers through
SRTPlatform.get_vendor_profiler and respects replaces_torch_profiler."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components import profiler_manager as profiler_module
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.platforms.interface import SRTPlatform
from sglang.test.test_utils import CustomTestCase


class _RecordingProfiler:
    def __init__(self, calls, *, replaces_torch_profiler=True, start_error=None):
        self.calls = calls
        self.replaces_torch_profiler = replaces_torch_profiler
        self._start_error = start_error

    def start(self):
        self.calls.append("start")
        if self._start_error is not None:
            raise self._start_error

    def stop(self, *, export):
        self.calls.append(("stop", export))


class _VendorPlatform(SRTPlatform):
    """A platform providing a vendor profiler for one configured activity."""

    def __init__(
        self,
        activity="TPU",
        *,
        replaces_torch_profiler=True,
        start_error=None,
    ):
        self.calls = []
        self._activity = activity
        self._replaces_torch_profiler = replaces_torch_profiler
        self._start_error = start_error

    def get_vendor_profiler(self, activity, context):
        if activity != self._activity:
            return None
        self.calls.append(("build", activity, context))
        return _RecordingProfiler(
            self.calls,
            replaces_torch_profiler=self._replaces_torch_profiler,
            start_error=self._start_error,
        )

    def synchronize(self):
        self.calls.append("synchronize")


class TestVendorProfilerSeam(CustomTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output_dir = Path(tmp.name)
        self.cpu_group = object()
        self.parallel = types.SimpleNamespace(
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
            patch.object(
                profiler_module, "get_parallel", side_effect=lambda: self.parallel
            ),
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

    def test_replacing_vendor_activity_runs_in_place_of_torch_profiler(self):
        platform = _VendorPlatform("TPU", replaces_torch_profiler=True)
        manager = self._manager(platform, ["CPU", "TPU"])

        with patch("torch.profiler.profile") as torch_profile:
            self.assertTrue(manager._start_profile().success)
            self.assertTrue(manager._stop_profile().success)

        torch_profile.assert_not_called()
        (build, *lifecycle) = platform.calls
        self.assertEqual(lifecycle, ["start", ("stop", True)])
        self.assertEqual(build[1], "TPU")
        context = build[2]
        self.assertEqual(context.output_dir, str(self.output_dir))
        self.assertEqual(context.capture_stem, "profile-pid-TP-3-DP-1")
        self.assertIs(context.cpu_group, self.cpu_group)
        self.assertEqual(context.tp_rank, 3)
        self.assertFalse(context.first_rank_in_node)
        self.assertEqual(context.activities, ("CPU", "TPU"))
        self.assertEqual(manager.vendor_profilers, [])
        self.assertFalse(manager.profile_in_progress)

    def test_non_replacing_vendor_collector_runs_alongside_torch_cpu(self):
        platform = _VendorPlatform("CUSTOM_VENDOR", replaces_torch_profiler=False)
        manager = self._manager(platform, ["CPU", "CUSTOM_VENDOR"])
        fake_torch_prof = MagicMock()

        with (
            patch(
                "torch.profiler.profile", return_value=fake_torch_prof
            ) as torch_profile,
            patch("torch.distributed.barrier") as barrier,
        ):
            self.assertTrue(manager._start_profile().success)
            self.assertIs(manager.torch_profiler, fake_torch_prof)
            self.assertEqual(len(manager.vendor_profilers), 1)
            self.assertTrue(manager._stop_profile().success)

        torch_profile.assert_called_once()
        fake_torch_prof.start.assert_called_once_with()
        fake_torch_prof.stop.assert_called_once_with()
        fake_torch_prof.export_chrome_trace.assert_called_once()
        barrier.assert_called_once_with(self.cpu_group)
        (build, *lifecycle) = platform.calls
        self.assertEqual(build[1], "CUSTOM_VENDOR")
        self.assertEqual(lifecycle, ["start", ("stop", True)])
        self.assertEqual(manager.vendor_profilers, [])
        self.assertIsNone(manager.torch_profiler)

    def test_torch_start_failure_rolls_back_non_replacing_vendor_collector(self):
        platform = _VendorPlatform("CUSTOM_VENDOR", replaces_torch_profiler=False)
        manager = self._manager(platform, ["CPU", "CUSTOM_VENDOR"])
        fake_torch_prof = MagicMock()
        fake_torch_prof.start.side_effect = RuntimeError("kineto boom")

        with patch("torch.profiler.profile", return_value=fake_torch_prof):
            result = manager._start_profile()

        self.assertFalse(result.success)
        self.assertIn("kineto boom", result.message)
        (build, *lifecycle) = platform.calls
        self.assertEqual(build[1], "CUSTOM_VENDOR")
        self.assertEqual(lifecycle, ["start", ("stop", False)])
        self.assertEqual(manager.vendor_profilers, [])
        self.assertIsNone(manager.torch_profiler)
        self.assertFalse(manager.profile_in_progress)

    def test_distinct_capture_stems_for_two_ranks_and_both_stages(self):
        platform = _VendorPlatform("TPU", replaces_torch_profiler=True)
        stems = []
        for rank in (0, 1):
            self.parallel = types.SimpleNamespace(
                tp_rank=rank, num_dp_ranks=1, dp_rank=0, pp_size=1, moe_ep_size=1
            )
            manager = self._manager(platform, ["TPU"])
            for stage in (ForwardMode.EXTEND, ForwardMode.DECODE):
                manager._start_profile(stage=stage)
                manager._stop_profile(stage=stage)
                builds = [
                    c
                    for c in platform.calls
                    if isinstance(c, tuple) and c[0] == "build"
                ]
                stems.append(builds[-1][2].capture_stem)

        self.assertEqual(len(set(stems)), 4)
        self.assertEqual(
            stems,
            [
                "profile-pid-EXTEND-TP-0",
                "profile-pid-DECODE-TP-0",
                "profile-pid-EXTEND-TP-1",
                "profile-pid-DECODE-TP-1",
            ],
        )

    def test_staged_capture_gets_its_own_stem_and_drains_first(self):
        platform = _VendorPlatform("TPU")
        manager = self._manager(platform, ["TPU"])

        manager._start_profile(stage=ForwardMode.DECODE)
        manager._stop_profile(stage=ForwardMode.DECODE)

        (build, *lifecycle) = platform.calls
        self.assertEqual(build[2].output_dir, str(self.output_dir))
        self.assertEqual(build[2].capture_stem, "profile-pid-DECODE-TP-3-DP-1")
        self.assertEqual(lifecycle, ["start", "synchronize", ("stop", True)])

    def test_failed_vendor_start_leaves_no_stale_profiler_for_next_cpu_capture(self):
        platform = _VendorPlatform(
            "TPU", start_error=ValueError("output_dir cannot contain ','")
        )
        manager = self._manager(platform, ["CPU", "TPU"])

        with self.assertRaisesRegex(ValueError, "cannot contain"):
            manager._start_profile()

        self.assertEqual(manager.vendor_profilers, [])
        self.assertFalse(manager.profile_in_progress)

        # Follow up with a CPU-only capture on the same manager.
        init_res = manager._init_profile(
            output_dir=str(self.output_dir),
            start_step=None,
            num_steps=None,
            activities=["CPU"],
            with_stack=None,
            record_shapes=None,
            profile_by_stage=False,
            profile_id="pid-cpu",
        )
        self.assertTrue(init_res.success)
        fake_torch_prof = MagicMock()
        with (
            patch("torch.profiler.profile", return_value=fake_torch_prof),
            patch("torch.distributed.barrier"),
        ):
            self.assertTrue(manager._start_profile().success)
            self.assertTrue(manager._stop_profile().success)

        fake_torch_prof.start.assert_called_once_with()
        fake_torch_prof.stop.assert_called_once_with()
        self.assertEqual(manager.vendor_profilers, [])

    def test_platform_without_a_vendor_profiler_records_nothing(self):
        manager = self._manager(SRTPlatform(), ["TPU"])

        self.assertTrue(manager._start_profile().success)
        self.assertEqual(manager.vendor_profilers, [])
        self.assertFalse(manager.profile_in_progress)


if __name__ == "__main__":
    unittest.main()
