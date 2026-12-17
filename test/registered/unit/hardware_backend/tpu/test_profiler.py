"""Unit tests for the TPU torch.profiler wiring."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components import (
    profiler_manager as scheduler_profiler,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope
from sglang_tpu import profiler as tpu_profiler
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.profiler import start_tpu_profile, stop_tpu_profile

# Pure-logic tests. torch_tpu is faked via sys.modules and ProfilerActivity.TPU
# is aliased to PrivateUse1 the way torch_tpu does it, so this runs on the CPU
# CI runner (no TPU required).
register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_ProfilerActivity = torch.profiler.ProfilerActivity


def _fake_torch_tpu(calls, *, config_cls=None):
    """Fake torch_tpu's profiler modules, recording legacy _impl calls."""
    impl = types.ModuleType("torch_tpu._internal.profiler._impl")
    impl.start_trace = lambda *args, **kwargs: calls.append("start_trace")
    impl.stop_trace = lambda *args, **kwargs: calls.append("stop_trace")
    profiler = types.ModuleType("torch_tpu._internal.profiler")
    profiler._impl = impl
    if config_cls is not None:
        profiler.TpuProfilerConfig = config_cls
    internal = types.ModuleType("torch_tpu._internal")
    internal.profiler = profiler
    torch_tpu = types.ModuleType("torch_tpu")
    torch_tpu._internal = internal
    return {
        "torch_tpu": torch_tpu,
        "torch_tpu._internal": internal,
        "torch_tpu._internal.profiler": profiler,
        "torch_tpu._internal.profiler._impl": impl,
    }


class TestStartUsesNativeTorchProfiler(CustomTestCase):
    """start_tpu_profile builds one torch.profiler with TpuProfilerConfig."""

    def _start(
        self,
        *,
        with_cpu,
        python_tracer=False,
        num_chips=1,
        num_sparse_cores=1,
    ):
        calls = []
        config_cls = MagicMock(name="TpuProfilerConfig")
        output_dir = Path(enter_scope(self, tempfile.TemporaryDirectory())) / "r"
        with (
            tpu_envs.SGLANG_TPU_PROFILE_PYTHON_TRACER.override(python_tracer),
            tpu_envs.SGLANG_TPU_PROFILE_NUM_CHIPS.override(num_chips),
            tpu_envs.SGLANG_TPU_PROFILE_NUM_SPARSE_CORES.override(num_sparse_cores),
            patch.object(torch, "tpu", None, create=True),
            patch.dict(sys.modules, _fake_torch_tpu(calls, config_cls=config_cls)),
            patch.object(
                _ProfilerActivity, "TPU", _ProfilerActivity.PrivateUse1, create=True
            ),
            patch("torch.profiler.profile") as profile,
            patch("torch.profiler.tensorboard_trace_handler") as handler,
        ):
            trace = start_tpu_profile(output_dir=output_dir, with_cpu=with_cpu)
        return trace, profile, handler, config_cls, calls, output_dir

    def test_cpu_and_tpu(self):
        trace, profile, handler, config_cls, calls, output_dir = self._start(
            with_cpu=True
        )

        profile.assert_called_once()
        kwargs = profile.call_args.kwargs
        self.assertEqual(
            kwargs["activities"],
            [_ProfilerActivity.CPU, _ProfilerActivity.PrivateUse1],
        )
        self.assertFalse(kwargs["with_stack"])
        handler.assert_called_once_with(str(output_dir), use_gzip=True)
        self.assertIs(kwargs["on_trace_ready"], handler.return_value)
        config_cls.assert_called_once_with(
            host_tracer_level=2,
            device_tracer_level=1,
            python_tracer_level=0,
            run_dir=output_dir,
            experimental_options={
                "tpu_num_chips_to_profile_per_task": 1,
                "tpu_num_sparse_cores_to_trace": 1,
                "tpu_num_sparse_core_tiles_to_trace": 1,
            },
        )
        self.assertIs(kwargs["experimental_config"], config_cls.return_value)
        profile.return_value.start.assert_called_once_with()
        self.assertIs(trace.profiler, profile.return_value)
        self.assertEqual(trace.output_dir, output_dir)
        self.assertTrue(output_dir.is_dir())
        self.assertEqual(calls, [])  # the legacy _impl.start_trace is not used

    def test_tpu_only(self):
        _, profile, handler, config_cls, calls, output_dir = self._start(with_cpu=False)

        kwargs = profile.call_args.kwargs
        self.assertEqual(kwargs["activities"], [_ProfilerActivity.PrivateUse1])
        self.assertFalse(kwargs["with_stack"])
        handler.assert_called_once_with(str(output_dir), use_gzip=True)
        self.assertEqual(config_cls.call_args.kwargs["host_tracer_level"], 0)
        self.assertEqual(config_cls.call_args.kwargs["run_dir"], output_dir)
        self.assertEqual(calls, [])

    def test_python_tracer_on(self):
        _, profile, _, config_cls, calls, _ = self._start(
            with_cpu=True, python_tracer=True
        )

        # Both with_stack and TpuProfilerConfig.python_tracer_level must be set
        # (TpuProfilerConfig's default 0 would otherwise override with_stack).
        self.assertTrue(profile.call_args.kwargs["with_stack"])
        self.assertEqual(config_cls.call_args.kwargs["python_tracer_level"], 1)
        self.assertEqual(calls, [])

    def test_multi_chip_and_sparse_core_narrowing(self):
        _, _, _, config_cls, _, _ = self._start(
            with_cpu=True, num_chips=2, num_sparse_cores=2
        )

        # Tile narrowing applies only when tracing a single SparseCore.
        self.assertEqual(
            config_cls.call_args.kwargs["experimental_options"],
            {
                "tpu_num_chips_to_profile_per_task": 2,
                "tpu_num_sparse_cores_to_trace": 2,
            },
        )

    def test_non_positive_narrowing_traces_all(self):
        _, _, _, config_cls, _, _ = self._start(
            with_cpu=True, num_chips=0, num_sparse_cores=0
        )

        self.assertIsNone(config_cls.call_args.kwargs["experimental_options"])

    def test_comma_in_output_dir_raises(self):
        with (
            patch("torch.profiler.profile") as profile,
            self.assertRaisesRegex(ValueError, "cannot contain ','"),
        ):
            start_tpu_profile(output_dir=Path("/tmp/bad,dir"))
        profile.assert_not_called()

    def test_missing_tpu_activity_raises(self):
        activities = types.SimpleNamespace(CPU=_ProfilerActivity.CPU)
        with (
            patch("torch.profiler.ProfilerActivity", activities),
            patch("torch.profiler.profile") as profile,
            self.assertRaisesRegex(RuntimeError, "ProfilerActivity.TPU"),
        ):
            start_tpu_profile(output_dir=Path("/nonexistent/unused"))
        profile.assert_not_called()

    def test_prefers_public_torch_tpu_profiler_config(self):
        calls = []
        public_cls = MagicMock(name="PublicTpuProfilerConfig")
        fallback_cls = MagicMock(name="FallbackTpuProfilerConfig")
        fake_tpu = types.SimpleNamespace(
            profiler=types.SimpleNamespace(TpuProfilerConfig=public_cls)
        )
        output_dir = Path(enter_scope(self, tempfile.TemporaryDirectory())) / "r"
        with (
            patch.object(torch, "tpu", fake_tpu, create=True),
            patch.dict(sys.modules, _fake_torch_tpu(calls, config_cls=fallback_cls)),
            patch.object(
                _ProfilerActivity, "TPU", _ProfilerActivity.PrivateUse1, create=True
            ),
            patch("torch.profiler.profile") as profile,
            patch("torch.profiler.tensorboard_trace_handler"),
        ):
            start_tpu_profile(output_dir=output_dir, with_cpu=True)

        public_cls.assert_called_once()
        fallback_cls.assert_not_called()
        self.assertIs(
            profile.call_args.kwargs["experimental_config"], public_cls.return_value
        )

    def test_missing_tpu_profiler_config_raises(self):
        calls = []
        with (
            patch.object(torch, "tpu", None, create=True),
            patch.dict(sys.modules, _fake_torch_tpu(calls, config_cls=None)),
            patch.object(
                _ProfilerActivity, "TPU", _ProfilerActivity.PrivateUse1, create=True
            ),
            patch("torch.profiler.profile") as profile,
            self.assertRaisesRegex(RuntimeError, "TpuProfilerConfig"),
        ):
            start_tpu_profile(output_dir=Path("/nonexistent/unused"))
        profile.assert_not_called()


class TestStop(CustomTestCase):
    def test_stop_stops_the_profiler_not_stop_trace(self):
        calls = []
        profiler = MagicMock()
        trace = tpu_profiler._TpuTrace(output_dir=Path("/unused"), profiler=profiler)
        with patch.dict(sys.modules, _fake_torch_tpu(calls)):
            stop_tpu_profile(trace)

        profiler.stop.assert_called_once_with()
        self.assertEqual(calls, [])  # the legacy _impl.stop_trace is not used


class TestRealTorchProfilerOnCpu(CustomTestCase):
    """End to end through the real torch.profiler on a CPU-only torch.

    Without torch_tpu, PrivateUse1 is dropped, so this checks the API wiring and
    the Kineto trace location, not TPU events.
    """

    def test_cpu_trace_lands_in_output_dir(self):
        tmpdir = Path(enter_scope(self, tempfile.TemporaryDirectory()))
        output_dir = tmpdir / "profile-id-TP-0"
        calls = []
        fake_config_cls = lambda **kwargs: torch.profiler._ExperimentalConfig()
        with (
            patch.object(torch, "tpu", None, create=True),
            patch.dict(sys.modules, _fake_torch_tpu(calls, config_cls=fake_config_cls)),
            patch.object(
                _ProfilerActivity, "TPU", _ProfilerActivity.PrivateUse1, create=True
            ),
        ):
            trace = start_tpu_profile(output_dir=output_dir, with_cpu=True)
            torch.randn(8, 8) @ torch.randn(8, 8)
            stop_tpu_profile(trace)

        self.assertEqual(len(list(output_dir.glob("*.pt.trace.json.gz"))), 1)


class TestStopProfileSynchronization(CustomTestCase):
    """A staged TPU stop must drain the device before xprof stops.

    Without the synchronize, the trace ends while the profiled step is still
    queued on the device, so the staged capture misses it.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _stopping_manager(self, trace):
        with (
            envs.SGLANG_PROFILE_V2.override(False),
            patch.object(
                scheduler_profiler,
                "get_dp_tp_group",
                return_value=types.SimpleNamespace(cpu_group=None),
            ),
        ):
            manager = scheduler_profiler.SchedulerProfilerManager(
                get_forward_ct=lambda: 0
            )
        manager.profile_in_progress = True
        manager.tpu_profiler = trace
        manager.torch_profiler_output_dir = Path(self._tmp.name)
        manager.profiler_activities = ["TPU"]
        manager.profile_prefix = ""
        return manager

    def _stop_and_record(self, manager, **stop_kwargs):
        calls = []
        with (
            envs.SGLANG_PROFILE_V2.override(False),
            patch.object(
                scheduler_profiler.current_platform,
                "synchronize",
                side_effect=lambda: calls.append("synchronize"),
            ),
            patch(
                "sglang_tpu.profiler.stop_tpu_profile",
                side_effect=lambda actual: calls.append(("stop", actual)),
            ),
        ):
            manager._stop_profile(**stop_kwargs)
        return calls

    def test_stage_tpu_profile_synchronizes_before_stopping(self):
        trace = object()
        manager = self._stopping_manager(trace)

        calls = self._stop_and_record(manager, stage=ForwardMode.EXTEND)

        self.assertEqual(calls, ["synchronize", ("stop", trace)])

    def test_non_stage_tpu_profile_stops_without_synchronizing(self):
        trace = object()
        manager = self._stopping_manager(trace)

        calls = self._stop_and_record(manager)

        self.assertEqual(calls, [("stop", trace)])

    def test_stage_profile_without_tpu_trace_does_not_synchronize(self):
        manager = self._stopping_manager(None)
        manager.profiler_activities = ["CPU"]

        calls = self._stop_and_record(manager, stage=ForwardMode.EXTEND)

        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
