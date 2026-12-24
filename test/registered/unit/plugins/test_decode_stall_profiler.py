# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the opt-in TPU disaggregated Decode stall profiler hook."""

from __future__ import annotations

import ast
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import pytest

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


@pytest.mark.parametrize(
    ("parent_phase", "children", "threshold_ms", "expected_breakdown"),
    [
        # Multiple sub-threshold children summing past 50ms parent threshold
        # (eliminates NO_CHILD_STALL blind spots).
        (
            "process_decode_queue",
            [
                ("move_preallocated", 0.035),
                ("publish_pending_metadata", 0.015),
                ("resolve_deferred_releases", 0.008),
                ("settle_offers", 0.00004),  # < 0.1ms omitted
            ],
            50.0,
            "breakdown=move_preallocated:35.0,publish_pending_metadata:15.0,resolve_deferred_releases:8.0",
        ),
        # Repeated child calls inside move_preallocated accumulate cleanly.
        (
            "move_preallocated",
            [
                ("pre_alloc", 0.022),
                ("publish_destination", 0.012),
                ("pre_alloc", 0.021),
            ],
            50.0,
            "breakdown=pre_alloc:43.0,publish_destination:12.0",
        ),
    ],
)
def test_parent_stall_logs_sub_threshold_child_breakdown(
    caplog,
    parent_phase: str,
    children: list[tuple[str, float]],
    threshold_ms: float,
    expected_breakdown: str,
) -> None:
    now = [100.0]

    def _clock() -> float:
        return now[0]

    parent_timer = make_stall_timer(parent_phase, threshold_ms, clock=_clock)
    child_timers = {
        name: make_stall_timer(name, threshold_ms, clock=_clock) for name, _ in children
    }

    def _run_parent():
        for name, dur in children:
            child_timers[name](lambda d=dur: now.__setitem__(0, now[0] + d))

    with caplog.at_level("WARNING", logger="sglang_tpu.hooks.decode_stall_profiler"):
        parent_timer(_run_parent)

    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert f"phase={parent_phase}" in msg
    assert expected_breakdown in msg


def test_nested_breakdown_parents_do_not_double_count_grandchildren_and_survive_errors(
    caplog,
) -> None:
    from sglang_tpu.hooks import decode_stall_profiler as mod

    now = [10.0]
    clock = lambda: now[0]  # noqa: E731

    t_pdq = make_stall_timer("process_decode_queue", 50.0, clock=clock)
    t_move = make_stall_timer("move_preallocated", 50.0, clock=clock)
    t_pre = make_stall_timer("pre_alloc", 50.0, clock=clock)
    t_pub = make_stall_timer("publish_destination", 50.0, clock=clock)
    t_meta = make_stall_timer("publish_pending_metadata", 50.0, clock=clock)

    def _advance(sec: float) -> None:
        now[0] += sec

    def _pdq():
        def _move():
            t_pre(_advance, 0.038)
            t_pub(_advance, 0.016)
            _advance(0.001)

        t_move(_move)
        t_meta(_advance, 0.010)

    with caplog.at_level("WARNING", logger="sglang_tpu.hooks.decode_stall_profiler"):
        t_pdq(_pdq)

    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 2
    assert "phase=move_preallocated" in msgs[0]
    assert "breakdown=pre_alloc:38.0,publish_destination:16.0" in msgs[0]
    assert "phase=process_decode_queue" in msgs[1]
    assert "breakdown=move_preallocated:55.0,publish_pending_metadata:10.0" in msgs[1]
    assert "pre_alloc" not in msgs[1]

    # Exception inside nested child still unwinds stack cleanly.
    def _failing_pdq():
        def _boom():
            _advance(0.060)
            raise RuntimeError("boom")

        t_pre(_boom)

    with pytest.raises(RuntimeError, match="boom"):
        t_pdq(_failing_pdq)
    assert getattr(mod._TLS, "stack", []) == []


@pytest.mark.parametrize(
    "inner_short_circuits, expected_order, expected_result",
    [
        (
            False,
            ["outer_enter", "inner_enter", "orig", "inner_exit", "outer_exit"],
            "orig_val",
        ),
        (
            True,
            ["outer_enter", "inner_enter", "inner_short", "outer_exit"],
            "short_val",
        ),
    ],
    ids=["delegates_inner_to_orig", "outer_still_runs_when_inner_short_circuits"],
)
def test_compose_around_hooks_preserves_order_and_never_bypasses_outer(
    inner_short_circuits: bool,
    expected_order: list[str],
    expected_result: str,
) -> None:
    from sglang_tpu.hooks import _compose_around_hooks

    events: list[str] = []

    def _inner(orig, *args, **kwargs):
        events.append("inner_enter")
        if inner_short_circuits:
            events.append("inner_short")
            return "short_val"
        res = orig(*args, **kwargs)
        events.append("inner_exit")
        return res

    def _outer(orig, *args, **kwargs):
        events.append("outer_enter")
        try:
            return orig(*args, **kwargs)
        finally:
            events.append("outer_exit")

    composed = _compose_around_hooks(
        [
            ("pkg.Mod.fn", _inner, HookType.AROUND),
            ("pkg.Mod.fn", _outer, HookType.AROUND),
        ]
    )
    assert len(composed) == 1
    target, merged, hook_type = composed[0]
    assert target == "pkg.Mod.fn"
    assert hook_type == HookType.AROUND

    def _orig():
        events.append("orig")
        return "orig_val"

    assert merged(_orig) == expected_result
    assert events == expected_order


def test_collect_runtime_hooks_has_no_duplicate_around_targets_and_profiles_outermost(
    caplog,
) -> None:
    """When decode_stall_profiler and decode_admission_pacing are both enabled,
    every target receives at most one AROUND hook (zero 'Multiple AROUND hooks'
    warnings), and the stall timer wraps OUTSIDE admission pacing."""
    from collections import Counter

    from sglang.srt.plugins.hook_registry import HookRegistry
    from sglang_tpu.hooks import _collect_runtime_hooks

    env_overrides = {
        "SGLANG_TPU_DECODE_STALL_LOG_MS": "20",
        "SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC": "16",
        "SGLANG_TPU_DECODE_MAX_ADMIT_PER_STEP": "2",
        "SGLANG_TPU_DECODE_PREALLOC_WARM_FIRST": "1",
    }
    with mock.patch.dict(os.environ, env_overrides, clear=False):
        specs = _collect_runtime_hooks()

    around_counts = Counter(target for target, _, ht in specs if ht == HookType.AROUND)
    duplicates = {t: c for t, c in around_counts.items() if c > 1}
    assert duplicates == {}, f"Unexpected duplicate AROUND targets: {duplicates}"

    by_target = {target: fn for target, fn, ht in specs if ht == HookType.AROUND}
    move_target = (
        "sglang.srt.disaggregation.decode.DecodePreallocQueue.move_preallocated"
    )
    prebuilt_target = (
        "sglang.srt.disaggregation.decode."
        "SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch"
    )
    # Composed name encodes outer_around_inner: stall_timer wraps pacing.
    assert by_target[move_target].__name__.startswith(
        "stall_timer_move_preallocated_around_"
    )
    assert by_target[prebuilt_target].__name__.startswith(
        "stall_timer_get_new_prebuilt_batch_around_"
    )

    # Registering a composed pair through HookRegistry emits no warning.
    dummy_mod = sys.modules[__name__]
    dummy_mod._dummy_target_fn = lambda x: x + 1
    orig_hooks = dict(HookRegistry._hooks)
    orig_patched = set(HookRegistry._patched)
    orig_sub = set(HookRegistry._substituted)
    try:
        HookRegistry.reset()
        with caplog.at_level("WARNING", logger="sglang.srt.plugins.hook_registry"):
            HookRegistry.register(
                f"{__name__}._dummy_target_fn",
                by_target[move_target],
                HookType.AROUND,
            )
            HookRegistry.apply_hooks()
        assert not any(
            "Multiple AROUND hooks" in r.getMessage() for r in caplog.records
        )
    finally:
        HookRegistry._hooks.clear()
        HookRegistry._hooks.update(orig_hooks)
        HookRegistry._patched.clear()
        HookRegistry._patched.update(orig_patched)
        HookRegistry._substituted.clear()
        HookRegistry._substituted.update(orig_sub)
        delattr(dummy_mod, "_dummy_target_fn")


if __name__ == "__main__":
    unittest.main()
