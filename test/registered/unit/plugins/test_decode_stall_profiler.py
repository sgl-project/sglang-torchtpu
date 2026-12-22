# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the opt-in TPU disaggregated Decode stall profiler hook."""

from __future__ import annotations

import ast
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from sglang.srt.plugins.hook_registry import HookType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from sglang_tpu.hooks.decode_stall_profiler import (  # noqa: E402
    STALL_TARGETS,
    hook_specs,
    make_copy_done_stall_timer,
    make_stall_timer,
)


def _module_source_path(module_path: str) -> Path:
    parts = module_path.split(".")
    if parts[0] == "sglang":
        base = _REPO_ROOT / "python" / Path(*parts)
    else:
        base = _REPO_ROOT / Path(*parts)
    py_file = base.with_suffix(".py")
    if py_file.is_file():
        return py_file
    init_file = base / "__init__.py"
    if init_file.is_file():
        return init_file
    raise FileNotFoundError(f"Cannot locate module {module_path!r} under {_REPO_ROOT}")


class TestDecodeStallProfiler(CustomTestCase):
    def test_disabled_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_TPU_DECODE_STALL_LOG_MS", None)
            self.assertEqual(hook_specs(), [])
        self.assertEqual(hook_specs(0), [])
        self.assertEqual(hook_specs(-5), [])

    def test_enabled_returns_around_specs_for_all_targets(self):
        with mock.patch.dict(
            os.environ, {"SGLANG_TPU_DECODE_STALL_LOG_MS": "200"}, clear=False
        ):
            specs = hook_specs()
        self.assertEqual(len(specs), len(STALL_TARGETS))
        for (phase, expected_target), (target, fn, hook_type) in zip(
            STALL_TARGETS, specs
        ):
            self.assertEqual(target, expected_target)
            self.assertEqual(hook_type, HookType.AROUND)
            self.assertEqual(fn.__name__, f"stall_timer_{phase}")

    def test_logs_only_above_threshold_and_preserves_result_and_errors(self):
        times = iter([1.000, 1.050, 2.000, 2.350, 3.000, 3.500])
        timer = make_stall_timer("victim_admit", 200, clock=lambda: next(times))

        with self.assertNoLogs(
            "sglang_tpu.hooks.decode_stall_profiler", level="WARNING"
        ):
            self.assertEqual(timer(lambda x: x + 1, 41), 42)

        with self.assertLogs(
            "sglang_tpu.hooks.decode_stall_profiler", level="WARNING"
        ) as cm:
            self.assertEqual(timer(lambda a, b=0: a + b, 10, b=5), 15)
        self.assertEqual(len(cm.output), 1)
        self.assertIn(
            "[decode-stall] phase=victim_admit elapsed_ms=350.0", cm.output[0]
        )

        def _boom():
            raise RuntimeError("boom")

        with self.assertLogs(
            "sglang_tpu.hooks.decode_stall_profiler", level="WARNING"
        ) as cm:
            with self.assertRaisesRegex(RuntimeError, "boom"):
                timer(_boom)
        self.assertIn("elapsed_ms=500.0", cm.output[0])

    def test_copy_done_stall_timer_splits_submitted_and_event_waits(self):
        class _FakeFuture:
            def __init__(self, fail: bool = False):
                self.fail = fail
                self.calls = 0

            def result(self):
                self.calls += 1
                if self.fail:
                    raise RuntimeError("copy-worker failed")

        class _FakeEvent:
            def __init__(self):
                self.calls = 0

            def synchronize(self):
                self.calls += 1

        class _FakeCopyEvent:
            def __init__(self, fail: bool = False):
                self.submitted = _FakeFuture(fail=fail)
                self.event = _FakeEvent()

        times = iter([10.000, 10.120, 10.400, 20.000, 20.250])
        timer = make_copy_done_stall_timer(200, clock=lambda: next(times))

        ev = _FakeCopyEvent()
        with self.assertLogs(
            "sglang_tpu.hooks.decode_stall_profiler", level="WARNING"
        ) as cm:
            timer(lambda _self: None, ev)
        self.assertEqual(ev.submitted.calls, 1)
        self.assertEqual(ev.event.calls, 1)
        self.assertIn(
            "[decode-stall] phase=copy_done_sync elapsed_ms=400.0 "
            "sub_ms=120.0 ev_ms=280.0",
            cm.output[0],
        )

        bad_ev = _FakeCopyEvent(fail=True)
        with self.assertLogs(
            "sglang_tpu.hooks.decode_stall_profiler", level="WARNING"
        ) as cm:
            with self.assertRaisesRegex(RuntimeError, "copy-worker failed"):
                timer(lambda _self: None, bad_ev)
        self.assertEqual(bad_ev.event.calls, 0)
        self.assertIn(
            "elapsed_ms=250.0 sub_ms=250.0 ev_ms=0.0",
            cm.output[0],
        )

    def test_all_targets_exist_in_source_ast(self):
        """Verify every configured hook target names an actual class and method."""
        for phase, target in STALL_TARGETS:
            with self.subTest(phase=phase, target=target):
                module_path, cls_name, method_name = target.rsplit(".", 2)
                src = _module_source_path(module_path)
                tree = ast.parse(src.read_text(encoding="utf-8"), filename=str(src))
                cls_node = next(
                    (
                        node
                        for node in tree.body
                        if isinstance(node, ast.ClassDef) and node.name == cls_name
                    ),
                    None,
                )
                self.assertIsNotNone(cls_node, f"Missing class {cls_name} in {src}")
                method_names = {
                    node.name
                    for node in cls_node.body
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
                self.assertIn(
                    method_name,
                    method_names,
                    f"Missing method {cls_name}.{method_name} in {src}",
                )


if __name__ == "__main__":
    unittest.main()
