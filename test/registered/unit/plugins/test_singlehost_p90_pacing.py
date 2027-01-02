# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the single-host TPU7x P90-P50 Band-Pass pacing hooks."""

from __future__ import annotations

import ast
import logging
import sys
import time
from array import array
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sglang.srt.plugins.hook_registry import HookType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs
from sglang_tpu.hooks import singlehost_p90_pacing as p90_mod
from sglang_tpu.hooks.singlehost_p90_pacing import (
    SingleHostP90Config,
    hook_specs,
    make_hicache_events_h2d_gate,
    make_iso_prefill_pacer,
    make_lookahead_load_back_gate,
    make_stratz_arm_hook,
    make_stratz_defer_hook,
    parse_linear_decode_coeffs,
    predict_decode_step_ms,
    predict_prefill_batch_ms,
    predict_prefill_step_ms,
    score_iso_candidate,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeWaitingQueue(list):
    """Minimal WaitingQueue test double exposing ``.reorder(...)``."""

    def reorder(self, items: list[Any]) -> None:
        self[:] = list(items)


def _make_req(
    rid: str,
    prompt_len: int,
    output_len: int = 0,
    *,
    prefix_len: int = 0,
    extend_len: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=[0] * prompt_len,
        output_ids=[0] * output_len,
        prefix_len=prefix_len,
        extend_len=extend_len,
        extend_input_len=extend_len,
        extra_key=None,
        cache_salt=None,
    )


def _make_batch(
    reqs: list[Any],
    *,
    is_extend: bool = False,
    is_prefill_only: bool = False,
    batch_is_full: bool = False,
    extend_num_tokens: int | None = None,
    prefix_lens: list[int] | None = None,
    extend_lens: list[int] | None = None,
) -> SimpleNamespace:
    fm = SimpleNamespace(
        is_extend=lambda: is_extend,
        is_decode=lambda: not is_extend,
    )
    batch = SimpleNamespace(
        reqs=list(reqs),
        forward_mode=fm,
        is_extend_in_batch=is_extend,
        is_prefill_only=is_prefill_only,
        batch_is_full=batch_is_full,
        extend_num_tokens=extend_num_tokens,
        prefix_lens=prefix_lens,
        extend_lens=extend_lens,
    )
    batch.batch_size = lambda: len(batch.reqs)
    batch.is_empty = lambda: len(batch.reqs) == 0
    return batch


def _make_scheduler(
    *,
    max_running_requests: int = 20,
    waiting: list[Any] | None = None,
    running_batch: Any = None,
    chunked_req: Any = None,
    pdi: int = 64,
    pdi_rem: int = 0,
    tp_rank: int = 0,
    pp_rank: int = 0,
    policy: Any = None,
    scheduler_extension: Any = None,
    tree_cache: Any = None,
    kv_free_fence: Any = None,
    require_mlp_sync: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        max_running_requests=max_running_requests,
        waiting_queue=_FakeWaitingQueue(waiting or []),
        running_batch=running_batch,
        chunked_req=chunked_req,
        prefill_decode_interval=pdi,
        _prefill_decode_interval_remaining=pdi_rem,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        policy=policy,
        scheduler_extension=scheduler_extension,
        tree_cache=tree_cache,
        kv_free_fence=kv_free_fence,
        require_mlp_sync=require_mlp_sync,
        enable_priority_preemption=False,
        is_hybrid_swa=True,
    )


# ---------------------------------------------------------------------------
# 1. Default-off, hook registration, composition, and zero wall-clock checks
# ---------------------------------------------------------------------------


def test_default_off_registers_zero_hooks():
    assert SingleHostP90Config.from_envs().is_active() is False
    assert hook_specs() == []

    from sglang_tpu.hooks import _collect_runtime_hooks

    runtime_hooks = _collect_runtime_hooks()
    p90_names = {
        getattr(fn, "__name__", "")
        for _, fn, _ in runtime_hooks
        if "singlehost_p90" in getattr(fn, "__name__", "")
    }
    assert p90_names == set()


@pytest.mark.parametrize(
    ("env_overrides", "expected_suffixes"),
    [
        (
            {"SGLANG_TPU_SINGLEHOST_P90_SHADOW": True},
            {"_arm_prefill_decode_interval", "_get_new_batch_prefill_raw"},
        ),
        (
            {"SGLANG_TPU_SINGLEHOST_ISO_T_HI_MS": 15.0},
            {"_arm_prefill_decode_interval", "_get_new_batch_prefill_raw"},
        ),
        (
            {"SGLANG_TPU_SINGLEHOST_STRATZ_DUTY_U": 0.20},
            {"_arm_prefill_decode_interval", "_should_defer_prefill"},
        ),
        (
            {
                "SGLANG_TPU_SINGLEHOST_ISO_T_HI_MS": 14.5,
                "SGLANG_TPU_SINGLEHOST_STRATZ_DUTY_U": 0.20,
                "SGLANG_TPU_SINGLEHOST_DEFER_H2D_DURING_DECODE": True,
            },
            {
                "_arm_prefill_decode_interval",
                "_get_new_batch_prefill_raw",
                "_should_defer_prefill",
                "_process_hicache_events",
                "load_back",
            },
        ),
        (
            {
                "SGLANG_TPU_SINGLEHOST_ISO_T_HI_MS": 14.5,
                "SGLANG_TPU_SINGLEHOST_STRATZ_DUTY_U": 0.20,
                "SGLANG_TPU_SINGLEHOST_DEFER_H2D_DURING_DECODE": True,
                "SGLANG_TPU_SINGLEHOST_KILL_SWITCH": True,
            },
            set(),
        ),
    ],
)
def test_hook_specs_registers_expected_targets(
    env_overrides: dict[str, Any], expected_suffixes: set[str]
):
    with ExitStack() as stack:
        for name, val in env_overrides.items():
            stack.enter_context(getattr(envs, name).override(val))
        specs = hook_specs()
        assert all(ht is HookType.AROUND for _, _, ht in specs)
        suffixes = {target.rsplit(".", 1)[-1] for target, _, _ in specs}
        assert suffixes == expected_suffixes


def test_collect_runtime_hooks_composes_cleanly_with_other_hooks():
    from sglang_tpu.hooks import _collect_runtime_hooks

    with ExitStack() as stack:
        stack.enter_context(envs.SGLANG_TPU_SINGLEHOST_P90_SHADOW.override(True))
        stack.enter_context(envs.SGLANG_TPU_SINGLEHOST_ISO_T_HI_MS.override(14.5))
        stack.enter_context(envs.SGLANG_TPU_SINGLEHOST_STRATZ_DUTY_U.override(0.20))
        stack.enter_context(
            envs.SGLANG_TPU_SINGLEHOST_DEFER_H2D_DURING_DECODE.override(True)
        )
        stack.enter_context(envs.SGLANG_TPU_DECODE_MAX_ADMIT_PER_STEP.override(1))
        stack.enter_context(envs.SGLANG_TPU_DECODE_STALL_LOG_MS.override(250))
        specs = _collect_runtime_hooks()

    around_targets = [t for t, _, ht in specs if ht is HookType.AROUND]
    assert len(around_targets) == len(set(around_targets))
    assert (
        "sglang.srt.managers.scheduler.Scheduler._get_new_batch_prefill_raw"
        in around_targets
    )
    assert (
        "sglang.srt.managers.scheduler.Scheduler._should_defer_prefill"
        in around_targets
    )


def test_module_has_zero_wall_clock_imports_or_calls():
    src = Path(p90_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "time", (
                    "Wall-clock `time` import forbidden in TP8 hook"
                )
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "time", (
                "Wall-clock `time` import forbidden in TP8 hook"
            )
        elif isinstance(node, ast.Attribute):
            assert node.attr not in {
                "monotonic",
                "monotonic_ns",
                "perf_counter",
                "perf_counter_ns",
            }, f"Forbidden wall-clock attribute {node.attr!r} in TP8 hook"


# ---------------------------------------------------------------------------
# 2. Analytical T_hat_dec and T_hat_pre step-time models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bs", "sigma_ctx", "expected_ms"),
    [
        (0, 500_000, 0.0),
        (1, 0, 4.95),
        (6, 0, 10.40),
        (8, 680_000, 10.23 + 1.25 + 7 * 0.03 + 1.65 * 0.68),
        (10, 1_000_000, 11.36 + 1.25 + 9 * 0.03 + 1.65 * 1.0),
        (23, 0, (15.90 + 16.48) / 2.0 + 1.25 + 22 * 0.03),
        (40, 1_000_000, (10.38 + 0.255 * 40) + 1.25 + 39 * 0.03 + 1.65),
    ],
)
def test_predict_decode_step_ms_v12_14_calibration(
    bs: int, sigma_ctx: int, expected_ms: float
):
    assert predict_decode_step_ms(bs, sigma_ctx) == pytest.approx(expected_ms, rel=1e-6)


def test_predict_decode_step_ms_linear_override_and_validation():
    cfg = SingleHostP90Config(
        dec_linear_coeffs=parse_linear_decode_coeffs("5.0, 0.75, 2.0"),
        dec_scale=1.1,
    )
    assert predict_decode_step_ms(8, 1_500_000, cfg=cfg) == pytest.approx(
        (5.0 + 0.75 * 8 + 2.0 * 1.5) * 1.1
    )
    assert parse_linear_decode_coeffs("") is None
    with pytest.raises(ValueError):
        parse_linear_decode_coeffs("5.0,0.75")
    with pytest.raises(ValueError):
        parse_linear_decode_coeffs("5.0,nan,2.0")


@pytest.mark.parametrize(
    ("extend_tokens", "prefix_len", "expected_lin"),
    [
        (512, 64_000, 35.1),
        (4096, 124_000, 98.9),
        (8192, 120_000, 171.8),
        (12288, 100_000, 171.8 + 4096 * ((171.8 - 98.9) / 4096.0)),
    ],
)
def test_predict_prefill_step_ms_wave1c_buckets(
    extend_tokens: int, prefix_len: int, expected_lin: float
):
    expected_attn = 0.85e-7 * (prefix_len * extend_tokens + 0.5 * extend_tokens**2)
    expected = expected_lin + expected_attn + 4.0
    assert predict_prefill_step_ms(
        extend_tokens,
        prefix_lens=[prefix_len],
        extend_lens=[extend_tokens],
    ) == pytest.approx(expected, rel=1e-6)

    batch = _make_batch(
        [_make_req("p0", prefix_len + extend_tokens)],
        is_extend=True,
        extend_num_tokens=extend_tokens,
        prefix_lens=[prefix_len],
        extend_lens=[extend_tokens],
    )
    assert predict_prefill_batch_ms(batch) == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# 3. Safety invariants: chunked_req, empty running_batch, health checks
# ---------------------------------------------------------------------------


def test_chunked_req_never_deferred_or_clamped():
    cfg = SingleHostP90Config(iso_t_hi_ms=14.0, iso_t_hard_ms=15.0)
    pacer = make_iso_prefill_pacer(cfg)

    # Running batch already far above T_hard (12 reqs * 200k = 2.4M -> ~17.8 ms).
    running = _make_batch([_make_req(f"r{i}", 200_000) for i in range(12)])
    chunked = _make_req("chunk_in_flight", 150_000)
    w0 = _make_req("w0", 120_000)
    w1 = _make_req("w1", 20_000)
    sched = _make_scheduler(
        max_running_requests=20,
        waiting=[w0, w1],
        running_batch=running,
        chunked_req=chunked,
    )

    observed = {}

    def orig(s, prefill_delayer_single_pass=None, running_batch=None):
        observed["max_running"] = s.max_running_requests
        observed["waiting_rids"] = [r.rid for r in s.waiting_queue]
        return _make_batch([chunked], is_extend=True), running_batch

    ret, out_running = pacer(orig, sched, None, running)
    assert ret is not None and ret.reqs == [chunked]
    assert out_running is running
    assert observed["max_running"] == 20
    assert observed["waiting_rids"] == ["w0", "w1"]


def test_empty_running_batch_passes_through_for_oversize_prompt():
    cfg = SingleHostP90Config(iso_t_hi_ms=14.0, iso_t_hard_ms=15.0)
    pacer = make_iso_prefill_pacer(cfg)

    running = _make_batch([])
    giant = _make_req("giant", 8_000_000)  # T_hat(1, 8M) = 18.15 ms > T_hard
    sched = _make_scheduler(
        max_running_requests=20,
        waiting=[giant],
        running_batch=running,
    )
    called = []

    def orig(s, prefill_delayer_single_pass=None, running_batch=None):
        called.append(s.max_running_requests)
        return _make_batch([giant], is_extend=True), running_batch

    ret, _ = pacer(orig, sched, None, running)
    assert called == [20]
    assert ret is not None and ret.reqs == [giant]


def test_health_check_probe_not_blocked_when_users_deferred():
    cfg = SingleHostP90Config(iso_t_hi_ms=14.0, iso_t_hard_ms=15.0)
    pacer = make_iso_prefill_pacer(cfg)

    running = _make_batch([_make_req(f"r{i}", 200_000) for i in range(12)])
    user_req = _make_req("u0", 200_000)
    probe = _make_req("HEALTH_CHECK_REQUEST_0", 8)
    sched = _make_scheduler(
        max_running_requests=20,
        waiting=[user_req, probe],
        running_batch=running,
    )

    observed = {}

    def orig(s, prefill_delayer_single_pass=None, running_batch=None):
        observed["max_running"] = s.max_running_requests
        observed["head_rid"] = s.waiting_queue[0].rid
        return _make_batch([s.waiting_queue.pop(0)], is_extend=True), running_batch

    ret, _ = pacer(orig, sched, None, running)
    assert observed["head_rid"] == "HEALTH_CHECK_REQUEST_0"
    assert observed["max_running"] == 13  # 12 running + 1 probe, user blocked
    assert ret is not None and [r.rid for r in ret.reqs] == ["HEALTH_CHECK_REQUEST_0"]
    assert sched.max_running_requests == 20


# ---------------------------------------------------------------------------
# 4. Kill-switch immediate bypass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("via_env", [False, True])
def test_kill_switch_bypasses_all_hooks(via_env: bool):
    cfg = SingleHostP90Config(
        iso_t_hi_ms=14.0,
        stratz_duty_u=0.20,
        defer_h2d_during_decode=True,
        kill_switch=not via_env,
    )
    pacer = make_iso_prefill_pacer(cfg)
    arm_hook = make_stratz_arm_hook(cfg)
    defer_hook = make_stratz_defer_hook(cfg)
    events_gate = make_hicache_events_h2d_gate(cfg)
    load_gate = make_lookahead_load_back_gate(cfg)

    running = _make_batch([_make_req(f"r{i}", 200_000) for i in range(12)])
    cache = SimpleNamespace(_tpu_singlehost_defer_speculative_h2d=True)
    sched = _make_scheduler(
        max_running_requests=20,
        waiting=[_make_req("u0", 200_000)],
        running_batch=running,
        tree_cache=cache,
        pdi_rem=3,
    )

    with ExitStack() as stack:
        if via_env:
            stack.enter_context(envs.SGLANG_TPU_SINGLEHOST_KILL_SWITCH.override(True))

        # Prefill raw passes straight through even though running >> T_hard.
        prefill_called = []

        def orig_prefill(s, prefill_delayer_single_pass=None, running_batch=None):
            prefill_called.append(s.max_running_requests)
            return "prefill_batch", running_batch

        assert pacer(orig_prefill, sched, None, running) == ("prefill_batch", running)
        assert prefill_called == [20]
        assert cache._tpu_singlehost_defer_speculative_h2d is False

        # Arm hook passes through without arming Strategy Z debt.
        ext = _make_batch(
            [_make_req("e0", 128_000)],
            is_extend=True,
            prefix_lens=[124_000],
            extend_lens=[4096],
        )
        arm_called = []
        arm_hook(lambda s, b: arm_called.append(b), sched, ext)
        assert arm_called == [ext]
        assert getattr(sched, "_tpu_stratz_debt_ms", 0.0) == 0.0

        # Defer hook passes straight through to native original_fn.
        assert defer_hook(lambda s, rb: True, sched, running) is True
        assert defer_hook(lambda s, rb: False, sched, running) is False

        # H2D gates pass straight through untouched.
        retry_seen = []
        events_gate(
            lambda s, should_retry_storage_prefetch=True: retry_seen.append(
                should_retry_storage_prefetch
            ),
            sched,
            True,
        )
        assert retry_seen == [True]

        cache._tpu_singlehost_defer_speculative_h2d = True
        assert (
            load_gate(
                lambda c, nid, mem_quota=None, req=None: True,
                cache,
                42,
                mem_quota=1024,
                req=None,
            )
            is True
        )


# ---------------------------------------------------------------------------
# 5. Stage 1 Iso-Step-Time Band-Pass ceiling, context complementarity & restore
# ---------------------------------------------------------------------------


def test_iso_bandpass_picks_short_complement_under_high_ctx_and_pins_policy():
    cfg = SingleHostP90Config(
        iso_t_hi_ms=15.0,
        iso_t_mid_ms=14.2,
        iso_t_hard_ms=16.5,
        iso_queue_slope_ms=0.0,
        iso_slack_alpha=0.15,
    )
    pacer = make_iso_prefill_pacer(cfg)

    # bs=8, sigma_ctx=1.2M -> T_curr = 10.23 + 1.46 + 1.98 = 13.67 ms.
    # Next step bs=9 base+draft = 10.97 + 1.49 = 12.46 ms.
    # - huge (600k): 12.46 + 1.65*1.80 = 15.43 ms > 15.0 (rejected)
    # - med  (300k): 12.46 + 1.65*1.50 = 14.935 ms (fits, > T_mid)
    # - short( 40k): 12.46 + 1.65*1.24 = 14.506 ms (fits, closest to T_mid -> WINS!)
    running = _make_batch([_make_req(f"r{i}", 150_000) for i in range(8)])
    huge = _make_req("huge", 600_000)
    med = _make_req("med", 300_000)
    short = _make_req("short", 40_000)

    # Policy that intentionally puts `huge` first (e.g. LPM) to verify pinning.
    policy_calls = []
    policy = SimpleNamespace(
        _bounded_active=False,
        calc_priority=lambda w, *a, **kw: (
            policy_calls.append(len(list(w))),
            sorted(list(w), key=lambda r: -len(r.origin_input_ids)),
        )[1],
    )

    # Verify PrefillAdder prefill_max_requests cap via scheduler_extension.
    captured_adder_cap = []

    class _DummyAdder:
        def __init__(self, *, prefill_max_requests=None):
            captured_adder_cap.append(prefill_max_requests)
            self.prefill_max_requests = prefill_max_requests

    sched_ext = SimpleNamespace(
        prefill_adder_options=lambda base_cls, **kw: (base_cls, {})
    )
    sched = _make_scheduler(
        max_running_requests=20,
        waiting=[huge, med, short],
        running_batch=running,
        policy=policy,
        scheduler_extension=sched_ext,
    )

    observed = {}

    def orig(s, prefill_delayer_single_pass=None, running_batch=None):
        s.waiting_queue.reorder(s.policy.calc_priority(s.waiting_queue, running_batch))
        adder_cls, _ = s.scheduler_extension.prefill_adder_options(_DummyAdder)
        adder = adder_cls(prefill_max_requests=None)
        observed["max_running"] = s.max_running_requests
        observed["ordered_rids"] = [r.rid for r in s.waiting_queue]
        admitted = [s.waiting_queue.pop(0) for _ in range(adder.prefill_max_requests)]
        return _make_batch(admitted, is_extend=True), running_batch

    ret, _ = pacer(orig, sched, None, running)
    assert policy_calls == [3]  # orig calc_priority still ran!
    assert captured_adder_cap == [1]  # only 1 request fits <= T_eff!
    assert observed["max_running"] == 9  # 8 running + 1 chosen
    assert observed["ordered_rids"][0] == "short"
    assert ret is not None and [r.rid for r in ret.reqs] == ["short"]
    # Clean restoration after call.
    assert sched.max_running_requests == 20
    assert sched.policy.calc_priority is policy.calc_priority


def test_iso_bandpass_picks_longer_complement_under_light_batch():
    cfg = SingleHostP90Config(
        iso_t_hi_ms=15.0,
        iso_t_mid_ms=14.2,
        iso_t_hard_ms=16.5,
        iso_queue_slope_ms=0.0,
        iso_slack_alpha=0.15,
    )
    pacer = make_iso_prefill_pacer(cfg)

    # Light batch: bs=4, sigma_ctx=120k -> T_curr = 8.44 ms << T_mid=14.2 ms.
    # For bs=5 (base+draft = 9.37 ms):
    # - short (20k) -> 9.60 ms (dist to 14.2 = 4.60 ms)
    # - long (400k) -> 10.23 ms (dist to 14.2 = 3.97 ms -> WINS as complement!)
    running = _make_batch([_make_req(f"r{i}", 30_000) for i in range(4)])
    short = _make_req("short", 20_000)
    long_req = _make_req("long", 400_000)
    sched = _make_scheduler(
        max_running_requests=5,  # 1 free slot
        waiting=[short, long_req],
        running_batch=running,
    )

    def orig(s, prefill_delayer_single_pass=None, running_batch=None):
        return _make_batch([s.waiting_queue.pop(0)], is_extend=True), running_batch

    ret, _ = pacer(orig, sched, None, running)
    assert ret is not None and [r.rid for r in ret.reqs] == ["long"]


def test_iso_bandpass_defers_when_t_hat_ge_t_eff_and_restores_on_exception():
    cfg = SingleHostP90Config(
        iso_t_hi_ms=14.5,
        iso_t_mid_ms=13.8,
        iso_t_hard_ms=16.0,
        iso_queue_slope_ms=0.0,
    )
    pacer = make_iso_prefill_pacer(cfg)

    # bs=11, sigma_ctx=1.1M -> T_curr = 11.89 + 1.55 + 1.815 = 15.255 ms >= 14.5
    heavy_running = _make_batch([_make_req(f"r{i}", 100_000) for i in range(11)])
    sched = _make_scheduler(
        max_running_requests=20,
        waiting=[_make_req("w0", 20_000)],
        running_batch=heavy_running,
    )
    orig_called = False

    def should_not_run(*a, **kw):
        nonlocal orig_called
        orig_called = True
        return None, heavy_running

    ret, out_rb = pacer(should_not_run, sched, None, heavy_running)
    assert ret is None and out_rb is heavy_running
    assert orig_called is False

    # Exception restoration test on an admitting call.
    light_running = _make_batch([_make_req(f"r{i}", 50_000) for i in range(6)])
    orig_calc = lambda w, *a, **kw: list(w)
    policy = SimpleNamespace(_bounded_active=False, calc_priority=orig_calc)
    orig_opts = lambda cls, **kw: (cls, {})
    sched_ext = SimpleNamespace(prefill_adder_options=orig_opts)
    sched2 = _make_scheduler(
        max_running_requests=20,
        waiting=[_make_req("w0", 50_000)],
        running_batch=light_running,
        policy=policy,
        scheduler_extension=sched_ext,
    )

    def failing(s, prefill_delayer_single_pass=None, running_batch=None):
        assert s.max_running_requests == 7
        raise RuntimeError("injected prefill error")

    with pytest.raises(RuntimeError, match="injected prefill error"):
        pacer(failing, sched2, None, light_running)

    assert sched2.max_running_requests == 20
    assert sched2.policy.calc_priority is orig_calc
    assert sched2.scheduler_extension.prefill_adder_options is orig_opts


@pytest.mark.parametrize(
    ("extra_queued", "expect_admit"),
    [
        (0, False),  # q_len=1 -> T_eff = 14.525 < 14.94 -> defer
        (
            20,
            True,
        ),  # q_len=21 -> T_eff = min(15.5, 14.5 + 0.525) = 15.025 >= 14.94 -> admit
    ],
)
def test_iso_queue_adaptive_t_eff(extra_queued: int, expect_admit: bool):
    cfg = SingleHostP90Config(
        iso_t_hi_ms=14.5,
        iso_t_mid_ms=13.8,
        iso_t_hard_ms=15.5,
        iso_queue_slope_ms=0.025,
    )
    pacer = make_iso_prefill_pacer(cfg)

    # bs=8, sigma=1.2M -> T_curr=13.67 ms; adding 300k gives bs=9, 1.5M -> T_after=14.935 ms.
    running = _make_batch([_make_req(f"r{i}", 150_000) for i in range(8)])
    waiting = [_make_req(f"w{i}", 300_000) for i in range(1 + extra_queued)]
    sched = _make_scheduler(
        max_running_requests=20, waiting=waiting, running_batch=running
    )

    def orig(s, prefill_delayer_single_pass=None, running_batch=None):
        return _make_batch([s.waiting_queue.pop(0)], is_extend=True), running_batch

    ret, _ = pacer(orig, sched, None, running)
    assert (ret is not None) is expect_admit


def test_score_iso_candidate_continuous_aging_and_complementarity():
    # Continuous at T_mid=14.2: zero jump across the boundary.
    left = score_iso_candidate(
        age_steps=0, max_wait_steps=2800, t_after_ms=14.1999, t_mid_ms=14.2, alpha=0.15
    )
    mid = score_iso_candidate(
        age_steps=0, max_wait_steps=2800, t_after_ms=14.2, t_mid_ms=14.2, alpha=0.15
    )
    right = score_iso_candidate(
        age_steps=0, max_wait_steps=2800, t_after_ms=14.2001, t_mid_ms=14.2, alpha=0.15
    )
    assert abs(left - mid) < 1e-4
    assert abs(right - mid) < 1e-4

    # Overshooting T_mid by +0.4 ms is penalized 2x harder than undershooting by -0.4 ms.
    below = score_iso_candidate(
        age_steps=0, max_wait_steps=2800, t_after_ms=13.8, t_mid_ms=14.2, alpha=0.15
    )
    above = score_iso_candidate(
        age_steps=0, max_wait_steps=2800, t_after_ms=14.6, t_mid_ms=14.2, alpha=0.15
    )
    assert below > above

    # Smooth aging: an older candidate (age=600) with slightly higher T_after (14.8)
    # smoothly overtakes a brand-new ideal-fit candidate (age=0, T_after=14.2) well
    # before the 2800-step max_wait horizon.
    aged_med = score_iso_candidate(
        age_steps=600, max_wait_steps=2800, t_after_ms=14.8, t_mid_ms=14.2, alpha=0.15
    )
    fresh_ideal = score_iso_candidate(
        age_steps=0, max_wait_steps=2800, t_after_ms=14.2, t_mid_ms=14.2, alpha=0.15
    )
    assert aged_med > fresh_ideal


# ---------------------------------------------------------------------------
# 6. Anti-cliff aging guard (max_wait_steps, aged_cadence_steps, T_hard)
# ---------------------------------------------------------------------------


def test_aging_cliff_guard_cadence_and_t_hard_bound():
    cfg = SingleHostP90Config(
        iso_t_hi_ms=14.5,
        iso_t_mid_ms=13.8,
        iso_t_hard_ms=15.5,
        iso_max_wait_steps=50,
        iso_aged_cadence_steps=10,
        iso_queue_slope_ms=0.0,
    )
    pacer = make_iso_prefill_pacer(cfg)
    arm_hook = make_stratz_arm_hook(cfg)

    # Running batch: bs=8, sigma=1.2M (T_curr=13.67 ms).
    # Candidate a0/a1/a2: 300k each -> bs=9, 1.5M -> T_after=14.935 ms (in (T_eff=14.5, T_hard=15.5]).
    # Candidate too_big: 900k -> bs=9, 2.1M -> T_after=15.925 ms (> T_hard=15.5!).
    running = _make_batch([_make_req(f"r{i}", 150_000) for i in range(8)])
    a0 = _make_req("a0", 300_000)
    a1 = _make_req("a1", 300_000)
    a2 = _make_req("a2", 300_000)
    sched = _make_scheduler(
        max_running_requests=20,
        waiting=[a0, a1, a2],
        running_batch=running,
    )

    def orig_admit(s, prefill_delayer_single_pass=None, running_batch=None):
        admitted = [s.waiting_queue.pop(0)]
        return _make_batch(admitted, is_extend=True), running_batch

    # Advance 49 decode steps: none aged yet -> all deferred (14.935 > 14.5).
    for _ in range(49):
        arm_hook(lambda s, b: None, sched, running)
    ret, _ = pacer(orig_admit, sched, None, running)
    assert ret is None

    # Step 50: all 3 reach age == 50 >= max_wait_steps, but strictly ONE admits!
    arm_hook(lambda s, b: None, sched, running)

    # First verify a failed admission (NO_TOKEN -> returns None) does NOT burn cadence!
    ret_fail, _ = pacer(lambda s, **kw: (None, running), sched, None, running)
    assert ret_fail is None
    assert sched._tpu_singlehost_p90_state.last_aged_admit_step is None

    # Now real admission succeeds for strictly 1 aged request (a0).
    ret1, _ = pacer(orig_admit, sched, None, running)
    assert ret1 is not None and [r.rid for r in ret1.reqs] == ["a0"]
    assert len(sched.waiting_queue) == 2

    # Next 9 decode steps: cadence cooldown blocks a1/a2 (zero burst!).
    for _ in range(9):
        arm_hook(lambda s, b: None, sched, running)
        ret_cool, _ = pacer(orig_admit, sched, None, running)
        assert ret_cool is None

    # 10th decode step since a0: cadence allows strictly 1 more aged request (a1).
    arm_hook(lambda s, b: None, sched, running)
    ret2, _ = pacer(orig_admit, sched, None, running)
    assert ret2 is not None and [r.rid for r in ret2.reqs] == ["a1"]

    # Now test T_hard ceiling: an aged request exceeding T_hard is NEVER admitted
    # while running_bs > 0, and holds fresh newcomers until running_batch drains.
    too_big = _make_req("too_big", 900_000)
    sched_hard = _make_scheduler(
        max_running_requests=20,
        waiting=[too_big],
        running_batch=running,
    )
    for _ in range(55):
        arm_hook(lambda s, b: None, sched_hard, running)
    # Append a fresh newcomer (age == 0) that would fit <= T_eff on its own.
    sched_hard.waiting_queue.append(_make_req("short_new", 20_000))
    ret_block, _ = pacer(orig_admit, sched_hard, None, running)
    assert ret_block is None  # T_after(too_big)=15.925 > T_hard=15.5 -> held!

    # Drain running_batch to bs=6, sigma=900k -> T_after(7, 1.8M) = 14.15 <= T_hard.
    drained = _make_batch(running.reqs[:6])
    ret_admit, _ = pacer(orig_admit, sched_hard, None, drained)
    assert ret_admit is not None and [r.rid for r in ret_admit.reqs] == ["too_big"]


def test_oldest_aged_long_request_not_starved_by_smaller_aged_requests():
    """Mixed aged sizes must check the oldest aged request first so smaller
    aged requests fitting T_eff or T_hard cannot indefinitely starve an older
    long-context request whose T_after exceeds T_hard."""
    cfg = SingleHostP90Config(
        iso_t_hi_ms=14.5,
        iso_t_mid_ms=13.8,
        iso_t_hard_ms=15.5,
        iso_max_wait_steps=50,
        iso_aged_cadence_steps=10,
        iso_queue_slope_ms=0.0,
    )
    pacer = make_iso_prefill_pacer(cfg)
    arm_hook = make_stratz_arm_hook(cfg)

    running = _make_batch([_make_req(f"r{i}", 150_000) for i in range(8)])
    oldest_big = _make_req("oldest_big", 900_000)
    sched = _make_scheduler(
        max_running_requests=20,
        waiting=[oldest_big],
        running_batch=running,
    )

    def orig_admit(s, prefill_delayer_single_pass=None, running_batch=None):
        admitted = [s.waiting_queue.pop(0)]
        return _make_batch(admitted, is_extend=True), running_batch

    for _ in range(20):
        arm_hook(lambda s, b: None, sched, running)

    younger_med = _make_req("younger_med", 300_000)
    younger_small = _make_req("younger_small", 20_000)
    sched.waiting_queue.extend([younger_med, younger_small])

    for _ in range(55):
        arm_hook(lambda s, b: None, sched, running)

    ret_hold, _ = pacer(orig_admit, sched, None, running)
    assert ret_hold is None
    assert [r.rid for r in sched.waiting_queue] == [
        "oldest_big",
        "younger_med",
        "younger_small",
    ]

    drained = _make_batch(running.reqs[:7])
    ret_admit, _ = pacer(orig_admit, sched, None, drained)
    assert ret_admit is not None and [r.rid for r in ret_admit.reqs] == ["oldest_big"]
    assert [r.rid for r in sched.waiting_queue] == ["younger_med", "younger_small"]


# ---------------------------------------------------------------------------
# 7. Stage 2 Strategy Z deterministic duty cycle + Band-Pass B_lo floor
# ---------------------------------------------------------------------------


def test_stratz_duty_arming_and_full_decode_accumulation():
    cfg = SingleHostP90Config(
        stratz_duty_u=0.20,
        stratz_min_bs=6,
        stratz_refill_min_ms=180.0,
    )
    arm_hook = make_stratz_arm_hook(cfg)
    defer_hook = make_stratz_defer_hook(cfg)

    # Extend chunk: 4096 tokens @ 124k prefix -> T_pre = 146.78 ms, u=0.20 -> debt = 4 * T_pre.
    ext = _make_batch(
        [_make_req("p0", 128_096)],
        is_extend=True,
        extend_num_tokens=4096,
        prefix_lens=[124_000],
        extend_lens=[4096],
    )
    expected_t_pre = predict_prefill_batch_ms(ext, cfg=cfg)
    expected_debt = expected_t_pre * (1.0 - 0.20) / 0.20

    running = _make_batch([_make_req(f"r{i}", 100_000) for i in range(8)])
    sched = _make_scheduler(running_batch=running, pdi=64, pdi_rem=64)

    arm_hook(lambda s, b: None, sched, ext)
    assert sched._tpu_stratz_debt_ms == pytest.approx(expected_debt, rel=1e-6)
    assert sched._tpu_stratz_accum_ms == 0.0

    step_ms = predict_decode_step_ms(8, 800_000, cfg=cfg)
    expected_steps = int(expected_debt // step_ms) + (
        1 if (expected_debt % step_ms) > 0 else 0
    )
    native_called = []

    deferred = 0
    while defer_hook(lambda s, rb: (native_called.append(1), True)[1], sched, running):
        deferred += 1
        assert deferred <= expected_steps + 2

    assert deferred == expected_steps
    assert native_called == []  # Strategy Z replaced native PDI cleanly
    assert sched._tpu_stratz_debt_ms == 0.0
    assert sched._prefill_decode_interval_remaining == 0


def test_stratz_bandpass_min_bs_refill_floor_respects_refill_min_ms():
    cfg = SingleHostP90Config(
        stratz_duty_u=0.20,
        stratz_min_bs=6,
        stratz_refill_min_ms=180.0,
    )
    arm_hook = make_stratz_arm_hook(cfg)
    defer_hook = make_stratz_defer_hook(cfg)

    ext = _make_batch(
        [_make_req("p0", 128_096)],
        is_extend=True,
        extend_num_tokens=4096,
        prefix_lens=[124_000],
        extend_lens=[4096],
    )
    # bs=4 < B_lo=6, sigma=400k -> T_dec(4, 400k) = 6.90 + 1.34 + 0.66 = 8.90 ms.
    # Full debt is ~587 ms (~66 steps), but early B_lo refill fires right after
    # accum_ms >= 180.0 ms (21 steps = 186.9 ms), and NEVER at step 0 (no pdi=0 burst!).
    small_running = _make_batch([_make_req(f"r{i}", 100_000) for i in range(4)])
    sched = _make_scheduler(running_batch=small_running)

    arm_hook(lambda s, b: None, sched, ext)
    full_debt = sched._tpu_stratz_debt_ms
    step_ms = predict_decode_step_ms(4, 400_000, cfg=cfg)
    assert full_debt > 400.0

    # Must NOT refill before refill_min_ms.
    steps = 0
    while defer_hook(lambda s, rb: True, sched, small_running):
        steps += 1
        if steps < 20:
            assert sched._tpu_stratz_accum_ms < 180.0

    assert steps == int(180.0 // step_ms) + 1  # 21 steps -> 186.9 ms >= 180.0 ms
    assert steps * step_ms >= 180.0
    assert (steps - 1) * step_ms < 180.0
    assert sched._tpu_singlehost_p90_state.stratz_refill_count == 1
    assert sched._tpu_stratz_debt_ms == 0.0


@pytest.mark.parametrize("is_prefill_only", [False, True])
def test_stratz_clears_debt_immediately_when_nothing_decodes(is_prefill_only: bool):
    cfg = SingleHostP90Config(stratz_duty_u=0.20, stratz_min_bs=6)
    arm_hook = make_stratz_arm_hook(cfg)
    defer_hook = make_stratz_defer_hook(cfg)

    ext = _make_batch(
        [_make_req("p0", 64_000)],
        is_extend=True,
        prefix_lens=[60_000],
        extend_lens=[4096],
    )
    batch = (
        _make_batch([_make_req("r0", 10_000)], is_prefill_only=True)
        if is_prefill_only
        else _make_batch([])
    )
    sched = _make_scheduler(running_batch=batch)
    arm_hook(lambda s, b: None, sched, ext)
    assert sched._tpu_stratz_debt_ms > 0.0
    assert defer_hook(lambda s, rb: True, sched, batch) is False
    assert sched._tpu_stratz_debt_ms == 0.0


def test_stratz_dp_sync_empty_local_batch_terminates_deterministically():
    cfg = SingleHostP90Config(stratz_duty_u=0.50, stratz_min_bs=0)
    arm_hook = make_stratz_arm_hook(cfg)
    defer_hook = make_stratz_defer_hook(cfg)

    ext = _make_batch(
        [_make_req("p0", 1024)],
        is_extend=True,
        prefix_lens=[0],
        extend_lens=[512],
    )
    empty = _make_batch([])
    sched = _make_scheduler(running_batch=empty, require_mlp_sync=True)
    arm_hook(lambda s, b: None, sched, ext)

    steps = 0
    while defer_hook(lambda s, rb: True, sched, empty):
        steps += 1
        assert steps < 100
    assert steps > 0
    assert sched._tpu_stratz_debt_ms == 0.0


# ---------------------------------------------------------------------------
# 8. H2D defer gating (storage retries, speculative lookahead, overlap fence)
# ---------------------------------------------------------------------------


def test_h2d_storage_prefetch_retry_gated_only_during_decode_window():
    cfg = SingleHostP90Config(
        stratz_duty_u=0.20,
        stratz_min_bs=6,
        stratz_refill_min_ms=180.0,
        defer_h2d_during_decode=True,
    )
    arm_hook = make_stratz_arm_hook(cfg)
    events_gate = make_hicache_events_h2d_gate(cfg)

    running = _make_batch([_make_req(f"r{i}", 50_000) for i in range(8)])
    sched = _make_scheduler(running_batch=running, pdi_rem=0)
    observed: list[bool] = []

    def orig_events(s, should_retry_storage_prefetch=True):
        observed.append(should_retry_storage_prefetch)

    # Prefill window (no debt, pdi_rem==0): retry allowed.
    events_gate(orig_events, sched, True)
    assert observed[-1] is True

    # Arm Strategy Z debt -> active decode window -> retry deferred, but
    # original_fn (containing check_hicache_events collectives!) STILL runs!
    ext = _make_batch(
        [_make_req("p0", 64_000)],
        is_extend=True,
        prefix_lens=[60_000],
        extend_lens=[4096],
    )
    arm_hook(lambda s, b: None, sched, ext)
    events_gate(orig_events, sched, True)
    assert observed[-1] is False
    assert sched._tpu_singlehost_p90_state.h2d_storage_retry_defer_count == 1

    # On the exact Strategy Z prefill-ready step (accum >= debt), retries must
    # unblock BEFORE _should_defer_prefill runs so L3 retries never starve when
    # extend immediately re-arms debt.
    sched._tpu_singlehost_p90_state.stratz_accum_ms = (
        sched._tpu_singlehost_p90_state.stratz_debt_ms
    )
    events_gate(orig_events, sched, True)
    assert observed[-1] is True

    # Also unblock on B_lo early-refill boundary (bs < 6 and accum >= 180 ms).
    sched._tpu_singlehost_p90_state.stratz_accum_ms = 180.0
    sched.running_batch = _make_batch([_make_req(f"s{i}", 50_000) for i in range(4)])
    events_gate(orig_events, sched, True)
    assert observed[-1] is True

    # Still deferred if bs < 6 but accum < 180 ms (refill_min_ms guard).
    sched._tpu_singlehost_p90_state.stratz_accum_ms = 100.0
    events_gate(orig_events, sched, True)
    assert observed[-1] is False

    # Empty running_batch -> never defers storage retries.
    sched.running_batch = _make_batch([])
    events_gate(orig_events, sched, True)
    assert observed[-1] is True


def test_h2d_lookahead_load_back_gated_while_admitted_loads_pass():
    cfg = SingleHostP90Config(defer_h2d_during_decode=True)
    arm_hook = make_stratz_arm_hook(cfg)
    load_gate = make_lookahead_load_back_gate(cfg)

    cache = SimpleNamespace()
    running = _make_batch([_make_req("r0", 50_000)])
    sched = _make_scheduler(running_batch=running, tree_cache=cache)

    calls: list[Any] = []

    def orig_load_back(c, node_id, mem_quota=None, req=None):
        calls.append((node_id, req))
        return True

    # Decode step stamps defer_speculative_h2d = True on tree_cache.
    arm_hook(lambda s, b: None, sched, running)
    assert getattr(cache, "_tpu_singlehost_defer_speculative_h2d") is True

    # Speculative lookahead (req=None) is suppressed.
    assert load_gate(orig_load_back, cache, 7, mem_quota=4096, req=None) is False
    assert calls == []
    assert sched._tpu_singlehost_p90_state.h2d_lookahead_defer_count == 1

    # Admitted batch load (req is not None) ALWAYS succeeds.
    req_obj = _make_req("admitted", 64_000)
    assert load_gate(orig_load_back, cache, 7, mem_quota=4096, req=req_obj) is True
    assert calls == [(7, req_obj)]

    # When running_batch is empty (pure prefill warmup), lookahead is allowed.
    sched.running_batch = _make_batch([])
    arm_hook(lambda s, b: None, sched, None)
    assert load_gate(orig_load_back, cache, 8, mem_quota=4096, req=None) is True
    assert calls[-1] == (8, None)


@pytest.mark.parametrize("has_host_load", [False, True])
def test_h2d_overlap_decode_fence_syncs_only_when_load_queue_nonempty(
    has_host_load: bool,
):
    cfg = SingleHostP90Config(defer_h2d_during_decode=True)
    arm_hook = make_stratz_arm_hook(cfg)
    pacer = make_iso_prefill_pacer(cfg)

    events: list[str] = []
    fence = SimpleNamespace(wait_for_in_flight=lambda: events.append("fence_wait"))
    controller = SimpleNamespace(load_queue=["pending_h2d"] if has_host_load else [])
    orig_ready = lambda: (events.append("start_loading"), 1)[1]
    cache = SimpleNamespace(
        cache_controller=controller,
        ready_to_load_host_cache=orig_ready,
    )
    running = _make_batch([_make_req("r0", 50_000)])
    sched = _make_scheduler(
        running_batch=running,
        waiting=[_make_req("w0", 40_000)],
        tree_cache=cache,
        kv_free_fence=fence,
    )

    # Prior step was decode -> last_step_was_decode == True.
    arm_hook(lambda s, b: None, sched, running)

    def orig_prefill(s, prefill_delayer_single_pass=None, running_batch=None):
        s.tree_cache.ready_to_load_host_cache()
        return _make_batch([s.waiting_queue.pop(0)], is_extend=True), running_batch

    pacer(orig_prefill, sched, None, running)
    if has_host_load:
        assert events == ["fence_wait", "start_loading"]
        assert sched._tpu_singlehost_p90_state.h2d_fence_sync_count == 1
    else:
        assert events == ["start_loading"]
        assert sched._tpu_singlehost_p90_state.h2d_fence_sync_count == 0
    # Wrapped method cleanly restored.
    assert cache.ready_to_load_host_cache is orig_ready


# ---------------------------------------------------------------------------
# 9. Stage 0 Shadow telemetry (TP0-only, zero scheduling mutation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_rank,expect_log", [(0, True), (3, False)])
def test_stage0_shadow_emits_tp0_telemetry_without_altering_scheduling(
    caplog: pytest.LogCaptureFixture, tp_rank: int, expect_log: bool
):
    cfg = SingleHostP90Config(shadow=True, shadow_log_every_steps=5)
    pacer = make_iso_prefill_pacer(cfg)
    arm_hook = make_stratz_arm_hook(cfg)

    # Even with very heavy batch, Stage 0 shadow NEVER defers or reorders.
    running = _make_batch([_make_req(f"r{i}", 250_000) for i in range(12)])
    w0 = _make_req("heavy_first", 500_000)
    w1 = _make_req("light_second", 10_000)
    sched = _make_scheduler(
        max_running_requests=20,
        waiting=[w0, w1],
        running_batch=running,
        tp_rank=tp_rank,
    )

    observed = {}

    def orig_prefill(s, prefill_delayer_single_pass=None, running_batch=None):
        observed["max_running"] = s.max_running_requests
        observed["order"] = [r.rid for r in s.waiting_queue]
        return None, running_batch

    pacer(orig_prefill, sched, None, running)
    assert observed["max_running"] == 20
    assert observed["order"] == ["heavy_first", "light_second"]

    with caplog.at_level(logging.INFO, logger=p90_mod.__name__):
        for _ in range(5):
            arm_hook(lambda s, b: None, sched, running)

    shadow_lines = [
        rec.getMessage()
        for rec in caplog.records
        if "singlehost_p90_pacing[shadow]" in rec.getMessage()
    ]
    assert bool(shadow_lines) is expect_log
    if expect_log:
        line = shadow_lines[0]
        assert "bs=12" in line
        assert "sigma_ctx=3000000" in line
        assert "q_len=2" in line
        assert "age_steps_max=5" in line
        assert "decision_hash=" in line


# ---------------------------------------------------------------------------
# 10. TP8 rank-determinism proof under skewed system clocks (240 steps)
# ---------------------------------------------------------------------------


def test_tp8_rank_determinism_under_skewed_clocks(monkeypatch: pytest.MonkeyPatch):
    """Two independent Scheduler instances running an identical 240-step mixed
    request stream under wildly skewed ``time.monotonic`` / ``time.time``
    clocks must produce 100% identical scheduling decisions at every step."""

    def _run_trace(rank: int, clock_offset: float, clock_rate: float) -> list[tuple]:
        cfg = SingleHostP90Config(
            shadow=True,
            shadow_log_every_steps=60,
            iso_t_hi_ms=14.5,
            iso_t_mid_ms=13.8,
            iso_t_hard_ms=16.0,
            iso_max_wait_steps=35,
            iso_aged_cadence_steps=8,
            iso_queue_slope_ms=0.025,
            iso_slack_alpha=0.15,
            stratz_duty_u=0.20,
            stratz_min_bs=6,
            stratz_refill_min_ms=150.0,
            defer_h2d_during_decode=True,
        )
        pacer = make_iso_prefill_pacer(cfg)
        arm_hook = make_stratz_arm_hook(cfg)
        defer_hook = make_stratz_defer_hook(cfg)
        events_gate = make_hicache_events_h2d_gate(cfg)

        tick = 0

        def _skewed_clock() -> float:
            nonlocal tick
            tick += 1
            return clock_offset + tick * clock_rate

        monkeypatch.setattr(time, "monotonic", _skewed_clock)
        monkeypatch.setattr(time, "time", _skewed_clock)

        running = _make_batch([])
        cache = SimpleNamespace()
        sched = _make_scheduler(
            max_running_requests=20,
            waiting=[],
            running_batch=running,
            tp_rank=rank,
            tree_cache=cache,
        )

        # Deterministic synthetic workload: varied prompt lengths & completions.
        prompt_lens = [32_000, 180_000, 64_000, 320_000, 16_000, 240_000, 96_000]
        next_rid = 0
        trace: list[tuple] = []

        def orig_prefill(s, prefill_delayer_single_pass=None, running_batch=None):
            cap = max(0, s.max_running_requests - running_batch.batch_size())
            admitted = []
            while cap > 0 and s.waiting_queue:
                admitted.append(s.waiting_queue.pop(0))
                cap -= 1
            if not admitted:
                return None, running_batch
            ext_lens = [min(4096, len(r.origin_input_ids)) for r in admitted]
            pre_lens = [
                max(0, len(r.origin_input_ids) - q) for r, q in zip(admitted, ext_lens)
            ]
            return (
                _make_batch(
                    admitted,
                    is_extend=True,
                    extend_num_tokens=sum(ext_lens),
                    prefix_lens=pre_lens,
                    extend_lens=ext_lens,
                ),
                running_batch,
            )

        for step in range(240):
            # Inject deterministic arrivals every 3 steps.
            if step % 3 == 0 and len(sched.waiting_queue) < 28:
                plen = prompt_lens[next_rid % len(prompt_lens)]
                sched.waiting_queue.append(_make_req(f"req_{next_rid}", plen))
                next_rid += 1
            if step % 17 == 0 and len(sched.waiting_queue) < 28:
                sched.waiting_queue.append(_make_req(f"req_{next_rid}", 420_000))
                next_rid += 1

            retry_flags: list[bool] = []
            events_gate(
                lambda s, should_retry_storage_prefetch=True: retry_flags.append(
                    should_retry_storage_prefetch
                ),
                sched,
                True,
            )

            deferred = defer_hook(lambda s, rb: False, sched, running)
            if deferred:
                new_batch = None
            else:
                new_batch, running = pacer(orig_prefill, sched, None, running)
                sched.running_batch = running

            if new_batch is not None:
                chosen_batch = new_batch
                admit_rids = tuple(r.rid for r in new_batch.reqs)
                running.reqs.extend(new_batch.reqs)
            elif not running.is_empty():
                chosen_batch = running
                admit_rids = ()
                for r in running.reqs:
                    r.output_ids.extend([0, 0, 0])
                # Finish oldest request deterministically once output reaches 75 tok.
                running.reqs = [r for r in running.reqs if len(r.output_ids) < 75]
            else:
                chosen_batch = None
                admit_rids = ()

            arm_hook(lambda s, b: None, sched, chosen_batch)

            st = sched._tpu_singlehost_p90_state
            ages = tuple((r.rid, st.req_age_steps(r)) for r in sched.waiting_queue)
            trace.append(
                (
                    step,
                    deferred,
                    admit_rids,
                    retry_flags[0],
                    round(st.stratz_debt_ms, 9),
                    round(st.stratz_accum_ms, 9),
                    st.decode_steps,
                    st.decision_hash,
                    ages,
                )
            )
        return trace

    trace_rank0 = _run_trace(rank=0, clock_offset=100.0, clock_rate=0.013)
    trace_rank7 = _run_trace(rank=7, clock_offset=987_654.321, clock_rate=17.89)

    assert len(trace_rank0) == 240
    assert trace_rank0 == trace_rank7
    # Sanity: ensure workload actually exercised admissions, deferrals, and Strategy Z.
    assert any(row[1] for row in trace_rank0)  # Strategy Z deferrals occurred
    assert any(len(row[2]) > 0 for row in trace_rank0)  # Admissions occurred
    assert trace_rank0[-1][7] != 0  # Rolling decision hash advanced


def test_stratz_around_precedes_lookahead_after_on_should_defer_prefill():
    from sglang.srt.plugins.hook_registry import _wrap_fn
    from sglang_tpu.hooks import _collect_runtime_hooks

    target = "sglang.srt.managers.scheduler.Scheduler._should_defer_prefill"
    with ExitStack() as stack:
        stack.enter_context(envs.SGLANG_TPU_SINGLEHOST_STRATZ_DUTY_U.override(0.16))
        specs = _collect_runtime_hooks()

    matching = [
        (idx, hook, ht) for idx, (t, hook, ht) in enumerate(specs) if t == target
    ]
    around_idx = [idx for idx, _, ht in matching if ht is HookType.AROUND]
    after_idx = [idx for idx, _, ht in matching if ht is HookType.AFTER]
    assert around_idx and after_idx
    # Strategy Z AROUND must register before lookahead AFTER so AFTER wraps
    # outside AROUND and runs ON_DEFER_TICK when Strategy Z returns True.
    assert max(around_idx) < min(after_idx)

    seen_after_results: list[bool] = []

    def _fake_after(result, scheduler, running_batch):
        seen_after_results.append(bool(result))
        return None

    cfg = SingleHostP90Config(stratz_duty_u=0.16, stratz_min_bs=6)
    arm_hook = make_stratz_arm_hook(cfg)
    defer_hook = make_stratz_defer_hook(cfg)
    wrapped = _wrap_fn(lambda s, rb: False, defer_hook, HookType.AROUND)
    wrapped = _wrap_fn(wrapped, _fake_after, HookType.AFTER)

    running = _make_batch([_make_req(f"r{i}", 100_000) for i in range(6)])
    ext = _make_batch(
        [_make_req("p0", 64_000)],
        is_extend=True,
        prefix_lens=[56_000],
        extend_lens=[8192],
    )
    sched = _make_scheduler(running_batch=running)
    arm_hook(lambda s, b: None, sched, ext)
    assert wrapped(sched, running) is True
    assert seen_after_results == [True]


@pytest.mark.parametrize(
    "running_count,running_seq_len,expect_cap,expect_reordered_first",
    [
        # Heavy batch: 10 reqs * 200k + chunked 150k -> well above T_hi=15.0,
        # so co-packing is capped to 1 (chunked_req only) and waiting_queue stays
        # untouched.
        (10, 200_000, 1, "w_long"),
        # Light batch: 3 reqs * 50k + chunked 50k -> well below T_mid=14.2, so
        # context-complementary Iso prefers w_long first to lift step time
        # toward the Band-Pass middle and caps co-packing to 1 + 2 = 3.
        (3, 50_000, 3, "w_long"),
        # Medium-high batch: 6 reqs * 200k + chunked 150k -> eff bs=7, 1.35M
        # (t_hat ~13.44 ms); w_short (20k -> 13.98 ms) fits under T_hi=15.0
        # while w_long (750k -> 15.19 ms) exceeds it (cap = 1 + 1 = 2, w_short first).
        (6, 200_000, 2, "w_short"),
    ],
)
def test_chunked_req_copacking_respects_iso_ceiling(
    running_count: int,
    running_seq_len: int,
    expect_cap: int,
    expect_reordered_first: str,
):
    cfg = SingleHostP90Config(iso_t_hi_ms=15.0, iso_t_mid_ms=14.2, iso_t_hard_ms=16.5)
    pacer = make_iso_prefill_pacer(cfg)

    running = _make_batch(
        [_make_req(f"r{i}", running_seq_len) for i in range(running_count)]
    )
    chunked = _make_req("chunk_in_flight", 150_000 if running_count >= 6 else 50_000)
    w_long = _make_req("w_long", 750_000 if running_count == 6 else 250_000)
    w_short = _make_req("w_short", 20_000)

    captured_cap: list[int | None] = []

    class _FakeAdder:
        def __init__(self, *, prefill_max_requests=None):
            captured_cap.append(prefill_max_requests)

    class _FakeSchedExt:
        def prefill_adder_options(self, *args, **kwargs):
            return _FakeAdder, {}

    sched = _make_scheduler(
        max_running_requests=22,
        waiting=[w_long, w_short],
        running_batch=running,
        chunked_req=chunked,
    )
    sched.scheduler_extension = _FakeSchedExt()

    observed = {}

    def orig(s, prefill_delayer_single_pass=None, running_batch=None):
        observed["max_running"] = s.max_running_requests
        observed["first_waiting"] = s.waiting_queue[0].rid
        adder_cls, adder_kwargs = s.scheduler_extension.prefill_adder_options()
        adder_cls(prefill_max_requests=None, **adder_kwargs)
        admitted = [chunked]
        if captured_cap[-1] and captured_cap[-1] > 1:
            admitted.append(s.waiting_queue[0])
        return _make_batch(admitted, is_extend=True), running_batch

    ret, _ = pacer(orig, sched, None, running)
    assert ret is not None and ret.reqs[0] is chunked
    # max_running_requests is never reduced below orig_max during chunked_req.
    assert observed["max_running"] == 22
    assert captured_cap == [expect_cap]
    assert observed["first_waiting"] == expect_reordered_first


@pytest.mark.parametrize(
    "dec_bs,sigma_ctx,expected_steps",
    [
        # 8192-tok extend at 120k prefix -> T_pre ~259.2 ms, T_ceil_eff = 15.5/0.83 = 18.67 ms.
        # bs=1 (t_hat ~5.15 ms): req ~98.7 ms -> 20 steps (vs ~68 steps at fixed 350 ms).
        (1, 100_000, 20),
        # bs=2 (t_hat ~6.19 ms): req ~128.6 ms -> 21 steps (vs ~57 steps at fixed 350 ms).
        (2, 200_000, 21),
        # Heavy bs=6 (sigma=2.4M, t_hat ~14.39 ms): waits much longer to protect p90.
        (6, 2_400_000, 61),
    ],
)
def test_stratz_physics_scaled_refill_floor_under_iso_bandpass(
    dec_bs: int,
    sigma_ctx: int,
    expected_steps: int,
):
    cfg = SingleHostP90Config(
        iso_t_hi_ms=15.5,
        stratz_duty_u=0.17,
        stratz_min_bs=7,
        stratz_refill_min_ms=40.0,
    )
    arm_hook = make_stratz_arm_hook(cfg)
    defer_hook = make_stratz_defer_hook(cfg)

    ext = _make_batch(
        [_make_req("p0", 128_000)],
        is_extend=True,
        extend_num_tokens=8192,
        prefix_lens=[119_808],
        extend_lens=[8192],
    )
    per_req = sigma_ctx // dec_bs
    running = _make_batch([_make_req(f"r{i}", per_req) for i in range(dec_bs)])
    sched = _make_scheduler(running_batch=running)
    arm_hook(lambda s, b: None, sched, ext)

    step_ms = predict_decode_step_ms(dec_bs, sigma_ctx, cfg=cfg)
    t_ceil_eff = cfg.iso_t_hi_ms / (1.0 - cfg.stratz_duty_u)
    t_pre_ms = sched._tpu_stratz_debt_ms * cfg.stratz_duty_u / (1.0 - cfg.stratz_duty_u)
    req_ms = min(
        sched._tpu_stratz_debt_ms,
        max(cfg.stratz_refill_min_ms, t_pre_ms * step_ms / (t_ceil_eff - step_ms)),
    )

    steps = 0
    while defer_hook(lambda s, rb: True, sched, running):
        steps += 1
        assert steps <= 200

    assert steps == int(req_ms // step_ms) + 1
    assert abs(steps - expected_steps) <= 1
    assert sched._tpu_singlehost_p90_state.stratz_refill_count == 1


def test_chunked_req_scopes_continuing_chunk_limit_and_splits_unready_l2(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = SingleHostP90Config(
        iso_t_hi_ms=15.0,
        iso_t_mid_ms=14.0,
        iso_t_hard_ms=17.0,
        iso_copack_filter=True,
    )
    pacer = make_iso_prefill_pacer(cfg)

    # Case 1: Iso rejects all waiting co-packers -> continuing_chunk_limit
    # must return None so chunked_req takes a full chunk instead of 1,024.
    running_heavy = _make_batch([_make_req(f"r{i}", 260_000) for i in range(6)])
    chunked = _make_req("chunk_cold", 150_000)
    w_big = _make_req("w_big", 750_000)

    seen_limit_queues: list[list[str]] = []

    class _FakePolicy:
        def continuing_chunk_limit(
            self, c_req, waiting_queue, budget, page_size, *, processed_tokens=0
        ):
            seen_limit_queues.append([r.rid for r in waiting_queue])
            return 1024

    sched_solo = _make_scheduler(
        max_running_requests=22,
        waiting=[w_big],
        running_batch=running_heavy,
        chunked_req=chunked,
        policy=_FakePolicy(),
    )

    solo_limit = {}

    def orig_solo(s, prefill_delayer_single_pass=None, running_batch=None):
        solo_limit["val"] = s.policy.continuing_chunk_limit(
            chunked, s.waiting_queue, 8192, 256, processed_tokens=0
        )
        return _make_batch([chunked], is_extend=True), running_batch

    pacer(orig_solo, sched_solo, None, running_heavy)
    assert solo_limit["val"] is None
    assert seen_limit_queues == []

    # Case 2: Iso picks [w_ready, w_l2] (skipping huge w_tail), filter splits
    # out w_l2 -> only w_ready is passed to continuing_chunk_limit and w_l2
    # goes to lookahead priority.
    running_light = _make_batch([_make_req(f"r{i}", 80_000) for i in range(4)])
    w_ready = _make_req("w_ready", 20_000)
    w_l2 = _make_req("w_l2", 30_000)
    w_tail = _make_req("w_tail", 4_000_000)

    monkeypatch.setattr(
        "sglang_tpu.hooks.hicache_lookahead_load_back.filter_ready_copack_candidates",
        lambda s, cands, running_bs: (
            [r for r in cands if r.rid != "w_l2"],
            [r for r in cands if r.rid == "w_l2"],
        ),
    )

    captured_cap: list[int | None] = []

    class _FakeAdder:
        def __init__(self, *, prefill_max_requests=None):
            captured_cap.append(prefill_max_requests)

    class _FakeSchedExt:
        def prefill_adder_options(self, *args, **kwargs):
            return _FakeAdder, {}

    sched_split = _make_scheduler(
        max_running_requests=22,
        waiting=[w_tail, w_ready, w_l2],
        running_batch=running_light,
        chunked_req=chunked,
        policy=_FakePolicy(),
        scheduler_extension=_FakeSchedExt(),
    )

    def orig_split(s, prefill_delayer_single_pass=None, running_batch=None):
        lim = s.policy.continuing_chunk_limit(
            chunked, s.waiting_queue, 8192, 256, processed_tokens=0
        )
        assert lim == 1024
        adder_cls, adder_kwargs = s.scheduler_extension.prefill_adder_options()
        adder_cls(prefill_max_requests=None, **adder_kwargs)
        return _make_batch([chunked, w_ready], is_extend=True), running_batch

    pacer(orig_split, sched_split, None, running_light)
    assert seen_limit_queues == [["w_ready"]]
    assert captured_cap == [2]
    assert [r.rid for r in sched_split._tpu_lookahead_priority_reqs] == ["w_l2"]
    assert [r.rid for r in sched_split.waiting_queue[:2]] == ["w_ready", "w_l2"]


def test_rank_lookahead_candidates_aligns_with_iso_and_is_tp_deterministic():
    cfg = SingleHostP90Config(iso_t_hi_ms=15.0, iso_t_mid_ms=14.0, iso_t_hard_ms=17.0)
    running = _make_batch([_make_req(f"r{i}", 220_000) for i in range(6)])
    w_huge = _make_req("w_huge", 2_000_000)
    w_fit = _make_req("w_fit", 40_000)
    w_mid = _make_req("w_mid", 250_000)

    sched_r0 = _make_scheduler(
        waiting=[w_huge, w_fit, w_mid], running_batch=running, tp_rank=0
    )
    sched_r7 = _make_scheduler(
        waiting=[w_huge, w_fit, w_mid], running_batch=running, tp_rank=7
    )

    ranked_r0 = p90_mod.rank_lookahead_candidates(sched_r0, running, config=cfg)
    ranked_r7 = p90_mod.rank_lookahead_candidates(sched_r7, running, config=cfg)
    assert ranked_r0 is not None and ranked_r7 is not None
    assert [r.rid for r in ranked_r0] == [r.rid for r in ranked_r7]
    # Iso selects the context-complementary winner (w_mid) first and pushes
    # the over-ceiling head request (w_huge) to the back.
    assert ranked_r0[0].rid == "w_mid"
    assert ranked_r0[-1].rid == "w_huge"
    assert set(r.rid for r in ranked_r0) == {"w_huge", "w_fit", "w_mid"}


def test_score_iso_candidate_srpt_hbm_and_cache_ratio_bonuses():
    base = p90_mod.score_iso_candidate(
        age_steps=50,
        max_wait_steps=1500,
        t_after_ms=16.0,
        t_mid_ms=15.5,
        alpha=0.15,
    )
    zero_bonus = p90_mod.score_iso_candidate(
        age_steps=50,
        max_wait_steps=1500,
        t_after_ms=16.0,
        t_mid_ms=15.5,
        alpha=0.15,
        uncached_tokens=1500,
        srpt_weight=0.0,
        is_hbm_ready=True,
        hbm_bonus=0.0,
        hit_ratio=0.99,
        cache_ratio_bonus=0.0,
    )
    assert base == pytest.approx(zero_bonus)

    # Warm deep HBM continuation (1.5k uncached, 99.5% hit) beats warm L2,
    # which beats shallow cold 0%-hit prompt (30k uncached), despite a slightly
    # larger step-time delta.
    s_hbm = p90_mod.score_iso_candidate(
        age_steps=40,
        max_wait_steps=1500,
        t_after_ms=16.3,
        t_mid_ms=15.5,
        alpha=0.15,
        uncached_tokens=1500,
        srpt_weight=1.2,
        srpt_ref_tokens=8192,
        is_hbm_ready=True,
        hbm_bonus=0.6,
        hit_ratio=0.995,
        cache_ratio_bonus=0.8,
    )
    s_l2 = p90_mod.score_iso_candidate(
        age_steps=40,
        max_wait_steps=1500,
        t_after_ms=16.3,
        t_mid_ms=15.5,
        alpha=0.15,
        uncached_tokens=1500,
        srpt_weight=1.2,
        srpt_ref_tokens=8192,
        is_hbm_ready=False,
        hbm_bonus=0.6,
        hit_ratio=0.995,
        cache_ratio_bonus=0.8,
    )
    s_cold = p90_mod.score_iso_candidate(
        age_steps=100,
        max_wait_steps=1500,
        t_after_ms=15.8,
        t_mid_ms=15.5,
        alpha=0.15,
        uncached_tokens=30_000,
        srpt_weight=1.2,
        srpt_ref_tokens=8192,
        is_hbm_ready=False,
        hbm_bonus=0.6,
        hit_ratio=0.0,
        cache_ratio_bonus=0.8,
    )
    assert s_hbm > s_l2 > s_cold

    # Once aged well past max_wait_steps, the cold prompt overtakes fresh warm HBM.
    s_cold_aged = p90_mod.score_iso_candidate(
        age_steps=4000,
        max_wait_steps=1500,
        t_after_ms=15.8,
        t_mid_ms=15.5,
        alpha=0.15,
        uncached_tokens=30_000,
        srpt_weight=1.2,
        srpt_ref_tokens=8192,
        is_hbm_ready=False,
        hbm_bonus=0.6,
        hit_ratio=0.0,
        cache_ratio_bonus=0.8,
    )
    assert s_cold_aged > s_hbm


def _make_fake_match_cache(hits_by_len: dict[int, tuple[int, int]]):
    """Fake tree_cache keyed by prompt length returning (device_hit, host_hit)."""

    class _FakeTreeCache:
        disable = False
        page_size = 256
        is_eagle = False

        def window_reprefill_tail_tokens(self, req):
            return 0

        def match_prefix(self, params):
            seq_len = len(params.key.token_ids)
            dev_hit, host_hit = hits_by_len.get(seq_len, (0, 0))
            return SimpleNamespace(
                device_prefix_len=dev_hit,
                host_hit_length=host_hit,
                window_host_hit_lengths={},
            )

    return _FakeTreeCache()


def test_cache_aware_iso_prefers_warm_hbm_over_cold_and_aligns_lookahead():
    cfg = SingleHostP90Config(
        iso_t_hi_ms=17.5,
        iso_t_mid_ms=15.5,
        iso_t_hard_ms=19.0,
        iso_max_wait_steps=1500,
        iso_srpt_weight=1.2,
        iso_srpt_ref_tokens=8192,
        iso_hbm_bonus=0.6,
        iso_cache_ratio_bonus=0.8,
    )
    running = _make_batch([_make_req(f"r{i}", 180_000) for i in range(6)])
    w_cold = _make_req("w_cold", 30_000)
    w_l2 = _make_req("w_l2", 200_000)
    w_hbm = _make_req("w_hbm", 201_000)

    cache = _make_fake_match_cache(
        {
            30_000: (0, 0),
            200_000: (0, 198_500),
            201_000: (199_500, 0),
        }
    )
    sched_r0 = _make_scheduler(
        max_running_requests=22,
        waiting=[w_cold, w_l2, w_hbm],
        running_batch=running,
        tree_cache=cache,
        tp_rank=0,
    )
    sched_r7 = _make_scheduler(
        max_running_requests=22,
        waiting=[w_cold, w_l2, w_hbm],
        running_batch=running,
        tree_cache=cache,
        tp_rank=7,
    )

    ranked_r0 = p90_mod.rank_lookahead_candidates(sched_r0, running, config=cfg)
    ranked_r7 = p90_mod.rank_lookahead_candidates(sched_r7, running, config=cfg)
    assert ranked_r0 is not None and ranked_r7 is not None
    assert [r.rid for r in ranked_r0] == [r.rid for r in ranked_r7]
    # Warm HBM first, warm L2 second (prefetched ahead of cold!), cold last.
    assert [r.rid for r in ranked_r0] == ["w_hbm", "w_l2", "w_cold"]

    pacer = make_iso_prefill_pacer(cfg)
    admitted_order: list[str] = []

    def orig_prefill(s, prefill_delayer_single_pass=None, running_batch=None):
        admitted_order.extend(r.rid for r in s.waiting_queue)
        first = s.waiting_queue.pop(0)
        return _make_batch([first], is_extend=True), running_batch

    pacer(orig_prefill, sched_r0, None, running)
    assert admitted_order[:2] == ["w_hbm", "w_l2"]


def test_chunked_req_filters_long_uncached_and_backfills_ready_after_l2_split(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = SingleHostP90Config(
        iso_t_hi_ms=17.5,
        iso_t_mid_ms=15.5,
        iso_t_hard_ms=19.0,
        iso_max_wait_steps=100,
        iso_srpt_weight=1.2,
        iso_srpt_ref_tokens=8192,
        iso_hbm_bonus=0.2,
        iso_cache_ratio_bonus=0.8,
        iso_copack_filter=True,
    )
    pacer = make_iso_prefill_pacer(cfg)
    running = _make_batch([_make_req(f"r{i}", 100_000) for i in range(4)])

    # chunked_req has 20,000 uncached tokens remaining.
    chunked = _make_req("chunk_cold", 100_000)
    chunked.prefix_len = 80_000
    chunked.full_untruncated_fill_ids = chunked.origin_input_ids

    # w_too_long (40k uncached >= 20k) cannot join PrefillChunkSharer even if aged;
    # w_l2_aged is aged in L2 (selected first, then split to lookahead priority);
    # w_hbm_ready is HBM-resident with 1.5k uncached and must backfill!
    w_too_long = _make_req("w_too_long", 40_000)
    w_l2_aged = _make_req("w_l2_aged", 150_000)
    w_hbm_ready = _make_req("w_hbm_ready", 151_000)

    cache = _make_fake_match_cache(
        {
            40_000: (0, 0),
            150_000: (0, 148_500),
            151_000: (149_500, 0),
        }
    )

    seen_limit_queues: list[list[str]] = []

    class _FakePolicy:
        def continuing_chunk_limit(
            self, c_req, waiting_queue, budget, page_size, *, processed_tokens=0
        ):
            seen_limit_queues.append([r.rid for r in waiting_queue])
            return 1024

    # Only 1 co-pack slot beyond running(4) + chunked(1) -> max_running=6.
    sched = _make_scheduler(
        max_running_requests=6,
        waiting=[w_too_long, w_l2_aged, w_hbm_ready],
        running_batch=running,
        chunked_req=chunked,
        tree_cache=cache,
        policy=_FakePolicy(),
    )
    # Age w_too_long and w_l2_aged so w_l2_aged wins the initial 1-slot pick
    # (while w_too_long is filtered out because uncached 40k >= chunked_rem 20k).
    state = p90_mod._get_state(sched)
    state.decode_steps = 80
    state.req_first_seen_step["w_too_long"] = 0
    state.req_first_seen_step["w_l2_aged"] = 0
    state.req_first_seen_step["w_hbm_ready"] = 80

    monkeypatch.setattr(
        "sglang_tpu.hooks.hicache_lookahead_load_back.filter_ready_copack_candidates",
        lambda s, cands, running_bs: (
            [r for r in cands if r.rid != "w_l2_aged"],
            [r for r in cands if r.rid == "w_l2_aged"],
        ),
    )

    def orig_prefill(s, prefill_delayer_single_pass=None, running_batch=None):
        lim = s.policy.continuing_chunk_limit(
            chunked, s.waiting_queue, 8192, 256, processed_tokens=0
        )
        assert lim == 1024
        return _make_batch([chunked, w_hbm_ready], is_extend=True), running_batch

    pacer(orig_prefill, sched, None, running)
    assert seen_limit_queues == [["w_hbm_ready"]]
    assert [r.rid for r in sched._tpu_lookahead_priority_reqs] == ["w_l2_aged"]


def test_compile_cache_ignores_srpt_hbm_cache_ratio_env_knobs():
    from sglang_tpu import compile_cache

    for name in (
        "SGLANG_TPU_SINGLEHOST_ISO_SRPT_WEIGHT",
        "SGLANG_TPU_SINGLEHOST_ISO_SRPT_REF_TOKENS",
        "SGLANG_TPU_SINGLEHOST_ISO_HBM_BONUS",
        "SGLANG_TPU_SINGLEHOST_ISO_CACHE_RATIO_BONUS",
        "SGLANG_TPU_SINGLEHOST_ISO_COPACK_FILTER",
    ):
        assert name in compile_cache._ENV_FIELDS_NOT_KEYED


def test_chunked_req_default_preserves_v4_unscoped_copack():
    # Default config keeps both iso_copack_filter and scope_chunk_sharer OFF
    # so v4 unscoped PrefillChunkSharer behavior is preserved unless opted in.
    cfg = SingleHostP90Config(iso_t_hi_ms=15.0, iso_t_mid_ms=14.0, iso_t_hard_ms=17.0)
    assert cfg.iso_copack_filter is False
    assert cfg.scope_chunk_sharer is False
    pacer = make_iso_prefill_pacer(cfg)
    running_heavy = _make_batch([_make_req(f"r{i}", 260_000) for i in range(6)])
    chunked = _make_req("chunk_cold", 150_000)
    w_big = _make_req("w_big", 750_000)
    seen: list[list[str]] = []

    class _FakePolicy:
        def continuing_chunk_limit(
            self, c_req, waiting_queue, budget, page_size, *, processed_tokens=0
        ):
            seen.append([r.rid for r in waiting_queue])
            return 1024

    sched = _make_scheduler(
        max_running_requests=22,
        waiting=[w_big],
        running_batch=running_heavy,
        chunked_req=chunked,
        policy=_FakePolicy(),
    )

    def orig_prefill_unscoped(s, prefill_delayer_single_pass=None, running_batch=None):
        lim = s.policy.continuing_chunk_limit(
            chunked, s.waiting_queue, 8192, 256, processed_tokens=0
        )
        assert lim == 1024
        return _make_batch([chunked], is_extend=True), running_batch

    pacer(orig_prefill_unscoped, sched, None, running_heavy)
    assert seen == [["w_big"]]
    assert sched._tpu_lookahead_priority_reqs == ()

    # Explicit scope_chunk_sharer=True scopes PrefillChunkSharer to Iso-approved
    # co-packers (returning None when chosen is empty so chunked_req keeps its
    # full chunk budget instead of walking unadmissible tail requests).
    seen.clear()
    cfg_scoped = SingleHostP90Config(
        iso_t_hi_ms=15.0,
        iso_t_mid_ms=14.0,
        iso_t_hard_ms=17.0,
        scope_chunk_sharer=True,
    )
    pacer_scoped = make_iso_prefill_pacer(cfg_scoped)
    sched_scoped = _make_scheduler(
        max_running_requests=22,
        waiting=[w_big],
        running_batch=running_heavy,
        chunked_req=chunked,
        policy=_FakePolicy(),
    )

    def orig_prefill_scoped(s, prefill_delayer_single_pass=None, running_batch=None):
        lim = s.policy.continuing_chunk_limit(
            chunked, s.waiting_queue, 8192, 256, processed_tokens=0
        )
        assert lim is None
        return _make_batch([chunked], is_extend=True), running_batch

    pacer_scoped(orig_prefill_scoped, sched_scoped, None, running_heavy)
    assert seen == []
    assert sched_scoped._tpu_lookahead_priority_reqs == ()


@pytest.mark.parametrize(
    (
        "allowed_hbm_present",
        "scan_limit",
        "already_matched",
        "expected_events",
        "expected_lim",
    ),
    [
        # Ready co-packer present: skipped deferred_l2 + tail get touched in
        # exact reverse queue order BEFORE orig_chunk_limit runs on allowed only.
        (
            True,
            None,
            False,
            [
                ("touch", "w_tail"),
                ("touch", "w_l2"),
                ("chunk_limit", ["w_hbm"]),
            ],
            1024,
        ),
        # No ready co-packer (empty allowed_copack): still preserves reverse-order
        # LRU touch on skipped waiting requests before returning None.
        (
            False,
            None,
            False,
            [
                ("touch", "w_tail"),
                ("touch", "w_l2"),
            ],
            None,
        ),
        # Respects policy._chunk_sharer._scan_limit so tail beyond scan_limit is skipped.
        (
            True,
            2,
            False,
            [
                ("touch", "w_l2"),
                ("chunk_limit", ["w_hbm"]),
            ],
            1024,
        ),
        # When waiting_queue_prefix_matched is already True, skips duplicate touches.
        (
            True,
            None,
            True,
            [
                ("chunk_limit", ["w_hbm"]),
            ],
            1024,
        ),
    ],
)
def test_iso_copack_filter_preserves_reverse_lru_for_skipped_waiting_reqs(
    monkeypatch: pytest.MonkeyPatch,
    allowed_hbm_present: bool,
    scan_limit: int | None,
    already_matched: bool,
    expected_events: list[tuple],
    expected_lim: int | None,
):
    cfg = SingleHostP90Config(
        iso_t_hi_ms=15.8,
        iso_t_mid_ms=15.3,
        iso_t_hard_ms=17.6,
        iso_copack_filter=True,
    )
    pacer = make_iso_prefill_pacer(cfg)
    running = _make_batch([_make_req(f"r{i}", 260_000) for i in range(6)])
    chunked = _make_req("chunk_cold", 60_000)
    chunked.prefix_len = 40_000
    chunked.extend_input_len = 20_000
    chunked.full_untruncated_fill_ids = chunked.origin_input_ids

    w_hbm = _make_req("w_hbm", 40_000)
    w_l2 = _make_req("w_l2", 45_000)
    # w_tail exceeds Iso decode ceiling so it remains in the waiting tail.
    w_tail = _make_req("w_tail", 2_500_000)
    waiting = [w_hbm, w_l2, w_tail] if allowed_hbm_present else [w_l2, w_tail]

    events: list[tuple] = []

    cache = _make_fake_match_cache(
        {
            40_000: (0, 0),
            150_000: (0, 148_500),
            151_000: (149_500, 0),
        }
    )
    cache.disable = False
    cache.touch_prefix = lambda *a, **kw: None

    monkeypatch.setattr(
        "sglang.srt.mem_cache.common.touch_waiting_prefix",
        lambda req, tc: events.append(("touch", req.rid)),
    )
    monkeypatch.setattr(
        "sglang_tpu.hooks.hicache_lookahead_load_back.filter_ready_copack_candidates",
        lambda s, cands, running_bs: (
            [r for r in cands if r.rid != "w_l2"],
            [r for r in cands if r.rid == "w_l2"],
        ),
    )

    class _FakePolicy:
        def __init__(self):
            self._chunk_sharer = SimpleNamespace(_scan_limit=scan_limit)

        def waiting_queue_prefix_matched(self, _waiting):
            return already_matched

        def continuing_chunk_limit(
            self, c_req, waiting_queue, budget, page_size, *, processed_tokens=0
        ):
            events.append(("chunk_limit", [r.rid for r in waiting_queue]))
            return 1024

    sched = _make_scheduler(
        max_running_requests=9,
        waiting=waiting,
        running_batch=running,
        chunked_req=chunked,
        tree_cache=cache,
        policy=_FakePolicy(),
    )

    def orig_prefill(s, prefill_delayer_single_pass=None, running_batch=None):
        lim = s.policy.continuing_chunk_limit(
            chunked, s.waiting_queue, 8192, 256, processed_tokens=0
        )
        assert lim == expected_lim
        return _make_batch([chunked], is_extend=True), running_batch

    pacer(orig_prefill, sched, None, running)
    assert events == expected_events


@pytest.mark.parametrize(
    ("output_ids", "expected_len"),
    [
        (None, 6),
        (array("q"), 6),
        (array("q", [99, 100]), 8),
    ],
)
def test_filter_ready_copack_candidates_handles_array_and_missing_output_ids(
    monkeypatch: pytest.MonkeyPatch,
    output_ids,
    expected_len: int,
):
    from sglang_tpu.hooks import hicache_lookahead_load_back as la_mod

    monkeypatch.setenv("SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK", "1")
    monkeypatch.setenv("SGLANG_TPU_HICACHE_DEFER_MAX_STEPS", "64")
    monkeypatch.setenv("SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS", "4")

    seen_keys: list[int] = []
    controller = object.__new__(la_mod.TpuDMAHybridCacheController)
    controller.ack_load_queue = []
    controller.layer_done_counter = object.__new__(la_mod.BatchGateCounter)

    class _FakeTree:
        def __init__(self):
            self.cache_controller = controller
            self._tpu_defer_step_epoch = 10

        def window_reprefill_tail_tokens(self, req):
            return 0

        def match_prefix(self, params):
            seen_keys.append(len(params.key.token_ids))
            return SimpleNamespace(
                device_prefix_len=4,
                host_hit_length=2,
                window_host_hit_lengths={},
                last_device_node=None,
                best_match_node=None,
            )

    req = SimpleNamespace(
        rid="w_arr",
        origin_input_ids=array("q", [1, 2, 3, 4, 5, 6]),
        output_ids=output_ids,
        extra_key=None,
        cache_salt=None,
        to_finish=None,
        positional_embed_overrides=None,
        session=None,
        _compute_max_prefix_len=None,
    )
    sched = SimpleNamespace(
        enable_hierarchical_cache=True,
        tree_cache=_FakeTree(),
    )
    ready, deferred = la_mod.filter_ready_copack_candidates(sched, [req], running_bs=8)
    assert ready == []
    assert deferred == [req]
    assert seen_keys == [expected_len]


def test_compile_cache_ignores_stratz_fast_duty_env_knobs():
    from sglang_tpu import compile_cache

    for name in (
        "SGLANG_TPU_SINGLEHOST_STRATZ_FAST_DUTY_U",
        "SGLANG_TPU_SINGLEHOST_STRATZ_FAST_CEIL_MS",
    ):
        assert name in compile_cache._ENV_FIELDS_NOT_KEYED


@pytest.mark.parametrize(
    ("raw_u", "raw_ceil", "expected_u", "expected_ceil"),
    [
        (0.0, 0.0, 0.0, 0.0),
        (0.20, 18.0, 0.20, 18.0),
        (-0.1, 18.0, 0.0, 18.0),
        (1.0, 18.0, 0.0, 18.0),
        (float("nan"), float("inf"), 0.0, 0.0),
        (0.20, -5.0, 0.20, 0.0),
    ],
)
def test_stratz_fast_duty_sanitizes_invalid_values(
    raw_u: float, raw_ceil: float, expected_u: float, expected_ceil: float
):
    assert p90_mod._sanitize_fast_duty_u(raw_u) == expected_u
    assert p90_mod._sanitize_positive_finite(raw_ceil) == expected_ceil


def test_stratz_fast_duty_smooth_ramp_and_no_latch_on_blocked_admit():
    # Baseline u=0.148, fast=(0.20, 18.0 ms), refill_min=350.0 ms.
    cfg = SingleHostP90Config(
        iso_t_hi_ms=15.8,
        iso_t_mid_ms=15.3,
        iso_t_hard_ms=17.6,
        iso_max_wait_steps=850,
        iso_queue_slope_ms=0.04,
        stratz_duty_u=0.148,
        stratz_min_bs=7,
        stratz_refill_min_ms=350.0,
        stratz_fast_duty_u=0.20,
        stratz_fast_ceil_ms=18.0,
    )
    defer_hook = make_stratz_defer_hook(cfg)
    # 7 short requests -> fast decode batch (~13.5-14.2 ms <= 14.4 ms -> saturated u_eff=0.20).
    fast_running = _make_batch([_make_req(f"f{i}", 20_000) for i in range(7)])
    # 7 heavy requests -> slow decode batch (>15.4 ms -> u_eff <= u=0.148 -> no early clear).
    heavy_running = _make_batch([_make_req(f"h{i}", 450_000) for i in range(7)])
    assert p90_mod.predict_decode_step_ms(7, 7 * 450_000, cfg=cfg) > 15.4
    w_small = _make_req("w_small", 10_000)

    sched = _make_scheduler(
        max_running_requests=22,
        waiting=[w_small],
        running_batch=fast_running,
    )
    state = p90_mod._get_state(sched)
    # Arm debt corresponding to t_pre=150 ms at u=0.148:
    # debt = 150 * 0.852 / 0.148 = 863.51 ms; fast_thr at u_eff=0.20 = 150 * 0.80 / 0.20 = 600.0 ms.
    t_pre_ms = 150.0
    debt_ms = t_pre_ms * (1.0 - 0.148) / 0.148
    state.stratz_debt_ms = debt_ms
    state.stratz_accum_ms = 590.0

    # Below fast_thr (590 < 600): still defers and credits step_ms.
    assert defer_hook(lambda *a, **k: False, sched, fast_running) is True
    assert state.stratz_fast_clear_count == 0
    assert state.stratz_accum_ms > 600.0

    # Now accum >= 600.0 ms on fast batch with admissible waiting req -> early clear!
    assert defer_hook(lambda *a, **k: False, sched, fast_running) is False
    assert state.stratz_fast_clear_count == 1
    # Crucial Claude Review #161 P0 invariant: debt MUST stay armed (no latching)
    # in case downstream KV/H2D blocks admission on this tick.
    assert state.stratz_debt_ms == pytest.approx(debt_ms)

    # Simulate blocked admission followed by a heavy decode step (>15.4 ms):
    # because debt stayed armed and heavy step has u_eff <= u, it MUST defer!
    assert defer_hook(lambda *a, **k: False, sched, heavy_running) is True
    assert state.stratz_fast_clear_count == 1


def test_stratz_fast_duty_guards_aged_override_slots_probes_and_chunked():
    cfg = SingleHostP90Config(
        iso_t_hi_ms=15.8,
        iso_t_mid_ms=15.3,
        iso_t_hard_ms=17.6,
        iso_max_wait_steps=50,
        iso_queue_slope_ms=0.0,
        stratz_duty_u=0.148,
        stratz_min_bs=7,
        stratz_refill_min_ms=350.0,
        stratz_fast_duty_u=0.20,
        stratz_fast_ceil_ms=18.0,
    )
    defer_hook = make_stratz_defer_hook(cfg)
    fast_running = _make_batch([_make_req(f"f{i}", 20_000) for i in range(7)])
    debt_ms = 150.0 * (1.0 - 0.148) / 0.148

    # 1. Health-check-only queue MUST NOT trigger early fast clear.
    probe = _make_req("HEALTH_CHECK_1", 10)
    probe.is_health_check = True
    sched_probe = _make_scheduler(
        max_running_requests=22, waiting=[probe], running_batch=fast_running
    )
    st_probe = p90_mod._get_state(sched_probe)
    st_probe.stratz_debt_ms = debt_ms
    st_probe.stratz_accum_ms = 650.0
    assert defer_hook(lambda *a, **k: False, sched_probe, fast_running) is True
    assert st_probe.stratz_fast_clear_count == 0

    # 2. Full slots (max_running_requests == running bs) MUST NOT trigger early clear.
    w_small = _make_req("w_small", 10_000)
    sched_full = _make_scheduler(
        max_running_requests=7, waiting=[w_small], running_batch=fast_running
    )
    st_full = p90_mod._get_state(sched_full)
    st_full.stratz_debt_ms = debt_ms
    st_full.stratz_accum_ms = 650.0
    assert defer_hook(lambda *a, **k: False, sched_full, fast_running) is True
    assert st_full.stratz_fast_clear_count == 0

    # 3. Aged-only override (exceeds T_eff=15.8, fits T_hard=17.6) MUST NOT trigger early clear.
    # Make a fast batch (~11.7 ms) + an aged giant request whose t_after is in (15.8, 17.6].
    w_aged_heavy = _make_req("w_aged_heavy", 2_800_000)
    sched_aged = _make_scheduler(
        max_running_requests=22, waiting=[w_aged_heavy], running_batch=fast_running
    )
    st_aged = p90_mod._get_state(sched_aged)
    st_aged.decode_steps = 100
    st_aged.req_first_seen_step["w_aged_heavy"] = 0
    t_after_check = p90_mod.predict_decode_step_ms(8, 7 * 20_000 + 2_800_000, cfg=cfg)
    assert 15.8 < t_after_check <= 17.6
    st_aged.stratz_debt_ms = debt_ms
    st_aged.stratz_accum_ms = 650.0
    assert defer_hook(lambda *a, **k: False, sched_aged, fast_running) is True
    assert st_aged.stratz_fast_clear_count == 0

    # 4. Active continuing chunked_req bypasses Iso -> immediately admissible!
    chunked = _make_req("chunk_active", 50_000)
    sched_chunk = _make_scheduler(
        max_running_requests=7,
        waiting=[],
        running_batch=fast_running,
        chunked_req=chunked,
    )
    st_chunk = p90_mod._get_state(sched_chunk)
    st_chunk.stratz_debt_ms = debt_ms
    st_chunk.stratz_accum_ms = 650.0
    assert defer_hook(lambda *a, **k: False, sched_chunk, fast_running) is False
    assert st_chunk.stratz_fast_clear_count == 1


def test_stratz_fast_duty_tp8_deterministic_and_default_off_byte_identical():
    cfg_on = SingleHostP90Config(
        iso_t_hi_ms=15.8,
        iso_t_mid_ms=15.3,
        iso_t_hard_ms=17.6,
        stratz_duty_u=0.148,
        stratz_min_bs=7,
        stratz_refill_min_ms=350.0,
        stratz_fast_duty_u=0.20,
        stratz_fast_ceil_ms=18.0,
    )
    cfg_off = SingleHostP90Config(
        iso_t_hi_ms=15.8,
        iso_t_mid_ms=15.3,
        iso_t_hard_ms=17.6,
        stratz_duty_u=0.148,
        stratz_min_bs=7,
        stratz_refill_min_ms=350.0,
    )
    assert cfg_off.stratz_fast_duty_u == 0.0
    assert cfg_off.stratz_fast_ceil_ms == 0.0

    # Two independent TP ranks must produce identical decision hashes.
    hashes = []
    for _rank in (0, 7):
        running = _make_batch([_make_req(f"r{i}", 20_000) for i in range(7)])
        sched = _make_scheduler(
            max_running_requests=22,
            waiting=[_make_req("w0", 15_000)],
            running_batch=running,
        )
        st = p90_mod._get_state(sched)
        st.stratz_debt_ms = 860.0
        st.stratz_accum_ms = 620.0
        assert (
            make_stratz_defer_hook(cfg_on)(lambda *a, **k: False, sched, running)
            is False
        )
        hashes.append(st.decision_hash)
    assert hashes[0] == hashes[1]

    # With default 0.0, identical state MUST continue deferring (byte-identical).
    running = _make_batch([_make_req(f"r{i}", 20_000) for i in range(7)])
    sched_off = _make_scheduler(
        max_running_requests=22,
        waiting=[_make_req("w0", 15_000)],
        running_batch=running,
    )
    st_off = p90_mod._get_state(sched_off)
    st_off.stratz_debt_ms = 860.0
    st_off.stratz_accum_ms = 620.0
    assert (
        make_stratz_defer_hook(cfg_off)(lambda *a, **k: False, sched_off, running)
        is True
    )
    assert st_off.stratz_fast_clear_count == 0


def test_compose_around_hooks_preserves_non_adjacent_order():
    from sglang_tpu.hooks import _compose_around_hooks

    def _inner(orig, x):
        return orig(x)

    def _outer(orig, x):
        return orig(x)

    def _after(ret, x):
        return ret

    non_adj = _compose_around_hooks(
        [
            ("pkg.fn", _inner, HookType.AROUND),
            ("pkg.fn", _after, HookType.AFTER),
            ("pkg.fn", _outer, HookType.AROUND),
        ]
    )
    assert [(t, ht) for t, _, ht in non_adj] == [
        ("pkg.fn", HookType.AROUND),
        ("pkg.fn", HookType.AFTER),
        ("pkg.fn", HookType.AROUND),
    ]

    cross_target = _compose_around_hooks(
        [
            ("pkg.fn", _inner, HookType.AROUND),
            ("other.fn", _after, HookType.AFTER),
            ("pkg.fn", _outer, HookType.AROUND),
        ]
    )
    assert [(t, ht) for t, _, ht in cross_target] == [
        ("pkg.fn", HookType.AROUND),
        ("other.fn", HookType.AFTER),
    ]


def test_compile_cache_ignores_bubble_removal_env_knobs():
    from sglang_tpu import compile_cache

    for name in (
        "SGLANG_TPU_HICACHE_LOOKAHEAD_ISO_EXACT",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_COPACK_FIRST",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_LATE_DEBT_MS",
        "SGLANG_TPU_HICACHE_DEFER_WHOLE_BATCH",
        "SGLANG_TPU_SINGLEHOST_SCOPE_CHUNK_SHARER",
        "SGLANG_TPU_SINGLEHOST_STRATZ_PARK_CREDIT_FRAC",
        "SGLANG_TPU_SINGLEHOST_PREFILL_TIMING_LOG",
    ):
        assert name in compile_cache._ENV_FIELDS_NOT_KEYED


def test_rank_lookahead_iso_exact_places_next_winners_before_aged_rest():
    cfg_exact = SingleHostP90Config(
        iso_t_hi_ms=15.0,
        iso_t_mid_ms=14.5,
        iso_t_hard_ms=16.5,
        iso_max_wait_steps=100,
        iso_queue_slope_ms=0.0,
        lookahead_iso_exact=True,
    )
    cfg_legacy = SingleHostP90Config(
        iso_t_hi_ms=15.0,
        iso_t_mid_ms=14.5,
        iso_t_hard_ms=16.5,
        iso_max_wait_steps=100,
        iso_queue_slope_ms=0.0,
        lookahead_iso_exact=False,
    )
    # 7 heavy requests so running step > T_eff (current_winners=[]), and
    # aged_huge exceeds T_hard at both eff_bs and proj_bs, while w_short wins
    # post-drain next_winners once running drains by 1.
    running = _make_batch([_make_req(f"r{i}", 350_000) for i in range(7)])
    assert p90_mod.predict_decode_step_ms(7, 7 * 350_000, cfg=cfg_exact) > 15.0
    assert p90_mod.predict_decode_step_ms(7, 6 * 350_000 + 10_000, cfg=cfg_exact) < 15.0
    w_aged_huge = _make_req("w_aged_huge", 3_500_000)
    w_short = _make_req("w_short", 10_000)
    w_med = _make_req("w_med", 120_000)

    for cfg, expected_first in ((cfg_exact, "w_short"), (cfg_legacy, "w_aged_huge")):
        sched = _make_scheduler(
            max_running_requests=22,
            waiting=[w_aged_huge, w_med, w_short],
            running_batch=running,
        )
        st = p90_mod._get_state(sched)
        st.decode_steps = 500
        # Only w_aged_huge is aged; last_aged_admit_step is recent so aged
        # cadence blocks aged override and normal post-drain scoring picks w_short.
        st.req_first_seen_step["w_aged_huge"] = 0
        st.req_first_seen_step["w_med"] = 490
        st.req_first_seen_step["w_short"] = 490
        st.last_aged_admit_step = 498
        ranked = p90_mod.rank_lookahead_candidates(sched, running, config=cfg)
        assert ranked is not None
        assert ranked[0].rid == expected_first


def test_stratz_late_debt_window_and_post_build_deferral():
    cfg = SingleHostP90Config(
        iso_t_hi_ms=15.8,
        iso_t_mid_ms=15.3,
        iso_t_hard_ms=17.6,
        stratz_duty_u=0.148,
        stratz_min_bs=7,
        stratz_refill_min_ms=350.0,
    )
    running_steady = _make_batch([_make_req(f"r{i}", 80_000) for i in range(8)])
    running_low = _make_batch([_make_req(f"r{i}", 20_000) for i in range(4)])
    sched = _make_scheduler(
        max_running_requests=22,
        waiting=[_make_req("w0", 16_000)],
        running_batch=running_steady,
    )
    st = p90_mod._get_state(sched)

    # Unarmed debt -> None (not gated).
    assert (
        p90_mod.is_stratz_in_late_debt_window(sched, running_steady, 300.0, config=cfg)
        is None
    )

    # Armed 900ms debt: accum=200 -> remaining=700 > 300 -> False; accum=650 -> remaining=250 <= 300 -> True.
    st.stratz_debt_ms = 900.0
    st.stratz_accum_ms = 200.0
    assert (
        p90_mod.is_stratz_in_late_debt_window(sched, running_steady, 300.0, config=cfg)
        is False
    )
    st.stratz_accum_ms = 650.0
    assert (
        p90_mod.is_stratz_in_late_debt_window(sched, running_steady, 300.0, config=cfg)
        is True
    )

    # Under B_lo (bs=4 < 7), early refill threshold is ~350ms: at accum=100,
    # remaining_refill = 250 <= 300 -> enters late-debt window early!
    st.stratz_accum_ms = 100.0
    assert (
        p90_mod.is_stratz_in_late_debt_window(sched, running_low, 300.0, config=cfg)
        is True
    )

    # Post-build deferral: 8192-token prefill arms ~989ms > 300ms -> True.
    big_prefill = _make_batch([_make_req("p_big", 8192)], is_extend=True)
    big_prefill.prefix_lens = [0]
    big_prefill.extend_lens = [8192]
    assert (
        p90_mod.should_defer_post_build_lookahead(
            sched, running_steady, big_prefill, 300.0, config=cfg
        )
        is True
    )
    # Tiny 512-token prefill arms ~225ms <= 300ms -> False (run post-build immediately).
    tiny_prefill = _make_batch([_make_req("p_tiny", 512)], is_extend=True)
    tiny_prefill.prefix_lens = [0]
    tiny_prefill.extend_lens = [512]
    assert (
        p90_mod.should_defer_post_build_lookahead(
            sched, running_steady, tiny_prefill, 300.0, config=cfg
        )
        is False
    )


def test_stratz_park_credit_frac_credits_parked_decode_capped_by_refill_min():
    cfg = SingleHostP90Config(
        iso_t_hi_ms=15.8,
        iso_t_mid_ms=15.3,
        iso_t_hard_ms=17.6,
        stratz_duty_u=0.148,
        stratz_min_bs=7,
        stratz_refill_min_ms=350.0,
        stratz_park_credit_frac=1.0,
        stratz_fast_duty_u=0.35,
        stratz_fast_ceil_ms=22.0,
    )
    arm_hook = p90_mod.make_stratz_arm_hook(cfg)
    defer_hook = p90_mod.make_stratz_defer_hook(cfg)
    dec_batch = _make_batch([_make_req(f"r{i}", 80_000) for i in range(8)])
    sched = _make_scheduler(
        max_running_requests=22,
        waiting=[_make_req("w0", 10_000)],
        running_batch=dec_batch,
    )
    st = p90_mod._get_state(sched)

    # Simulate 5 parked decode steps (~13ms each = ~65ms).
    for _ in range(5):
        st.parked_prefill_this_step = True
        arm_hook(lambda *a, **k: None, sched, dec_batch)
    assert st.stratz_parked_decode_ms > 50.0
    recorded_park_ms = st.stratz_parked_decode_ms

    # Next extend batch arms debt (~989ms) and stores park credit separately
    # from post-arm accum_ms so refill/fast floors stay protected.
    ext_batch = _make_batch([_make_req("p0", 8192)], is_extend=True)
    ext_batch.prefix_lens = [0]
    ext_batch.extend_lens = [8192]
    arm_hook(lambda *a, **k: None, sched, ext_batch)
    assert st.stratz_debt_ms > 900.0
    assert st.stratz_accum_ms == 0.0
    assert st.stratz_park_credit_ms == pytest.approx(recorded_park_ms)
    assert st.stratz_parked_decode_ms == 0.0
    assert st.stratz_park_credit_count == 1

    # Huge parked decode (2000ms) must STILL enforce >= stratz_refill_min_ms
    # (350ms) of actual post-arm decode across normal, B_lo, and fast-duty paths.
    for bs in (4, 6, 8):
        rb = _make_batch([_make_req(f"b{i}", 20_000) for i in range(bs)])
        sched_case = _make_scheduler(
            max_running_requests=22,
            waiting=[_make_req("w0", 10_000)],
            running_batch=rb,
        )
        st_case = p90_mod._get_state(sched_case)
        st_case.stratz_parked_decode_ms = 2000.0
        assert (
            p90_mod.should_defer_post_build_lookahead(
                sched_case, rb, ext_batch, 300.0, config=cfg
            )
            is True
        )
        arm_hook(lambda *a, **k: None, sched_case, ext_batch)
        assert st_case.stratz_accum_ms == 0.0
        assert st_case.stratz_debt_ms - st_case.stratz_park_credit_ms == pytest.approx(
            350.0
        )
        # First post-arm tick MUST defer (cannot fire immediate back-to-back prefill
        # under B_lo refill or fast-duty clear).
        assert defer_hook(lambda *a, **k: False, sched_case, rb) is True
        assert st_case.stratz_refill_count == 0
        assert st_case.stratz_fast_clear_count == 0


def test_singlehost_prefill_profiler_tp0_only_and_non_invasive():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.hooks import _collect_runtime_hooks
    from sglang_tpu.hooks import singlehost_prefill_profiler as prof

    specs = prof.hook_specs()
    assert len(specs) == 13
    # Must NEVER register AROUND hooks on _should_defer_prefill or
    # _process_hicache_events so existing AROUND/AFTER hook ordering is invariant.
    for target, _hook, ht in specs:
        if target in (
            p90_mod._TARGET_DEFER_PREFILL,
            p90_mod._TARGET_HICACHE_EVENTS,
        ):
            assert ht is not HookType.AROUND

    # Verify enabling PREFILL_TIMING_LOG=1 preserves Strategy-Z AROUND before
    # lookahead AFTER on _should_defer_prefill.
    with ExitStack() as stack:
        stack.enter_context(envs.SGLANG_TPU_SINGLEHOST_STRATZ_DUTY_U.override(0.148))
        stack.enter_context(
            envs.SGLANG_TPU_SINGLEHOST_PREFILL_TIMING_LOG.override(True)
        )
        all_specs = _collect_runtime_hooks()
    defer_specs = [
        (idx, ht)
        for idx, (t, _h, ht) in enumerate(all_specs)
        if t == p90_mod._TARGET_DEFER_PREFILL
    ]
    around_idx = [idx for idx, ht in defer_specs if ht is HookType.AROUND]
    after_idx = [idx for idx, ht in defer_specs if ht is HookType.AFTER]
    assert around_idx and after_idx and max(around_idx) < min(after_idx)

    # Real Scheduler objects store parallel ranks in RuntimeContext, not attrs.
    real_sched = object.__new__(Scheduler)
    with get_parallel().override(tp_rank=5, pp_rank=0):
        assert prof._is_tp0_scheduler(real_sched) is False
    with get_parallel().override(tp_rank=0, pp_rank=0):
        assert prof._is_tp0_scheduler(real_sched) is True

    sched_tp0 = _make_scheduler(max_running_requests=22, waiting=[_make_req("w0", 100)])
    sched_tp0.tp_rank = 0
    sched_tp0.pp_rank = 0
    sched_tp1 = _make_scheduler(max_running_requests=22, waiting=[_make_req("w0", 100)])
    sched_tp1.tp_rank = 1
    sched_tp1.pp_rank = 0

    ext_h0 = _make_batch([_make_req("p0", 100)], is_extend=True)
    ext_h0.hicache_consumer_index = -1
    ext_h0.prefill_stats = SimpleNamespace(log_host_hit_tokens=0)
    plan_h0 = SimpleNamespace(batch_to_run=ext_h0, running_batch=None)

    # consumer_index == 0 (falsy int) OR log_host_hit_tokens > 0 must classify as host_pos.
    ext_hpos = _make_batch([_make_req("p1", 100)], is_extend=True)
    ext_hpos.hicache_consumer_index = 0
    ext_hpos.prefill_stats = SimpleNamespace(log_host_hit_tokens=2048)
    plan_hpos = SimpleNamespace(batch_to_run=ext_hpos, running_batch=None)

    raw_wrap = prof._make_substage_wrapper("prefill_raw_ns")
    sharer_wrap = prof._make_substage_wrapper("chunk_sharer_ns")

    def fake_get_next(plan_obj):
        def _inner(s):
            raw_wrap(lambda: sharer_wrap(lambda: None))
            return plan_obj

        return _inner

    assert prof._wrap_get_next_batch(fake_get_next(plan_h0), sched_tp0) is plan_h0
    assert prof._wrap_get_next_batch(fake_get_next(plan_hpos), sched_tp0) is plan_hpos
    assert prof._wrap_get_next_batch(fake_get_next(plan_h0), sched_tp1) is plan_h0
    st0 = prof._get_prof_state(sched_tp0)
    assert st0.host0.count == 1
    assert st0.host_pos.count == 1
    assert getattr(sched_tp1, "_tpu_singlehost_prefill_prof_state", None) is None


def test_b_lo_refill_takes_precedence_over_whole_batch_park(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = SingleHostP90Config(
        iso_t_hi_ms=15.8,
        iso_t_mid_ms=15.3,
        iso_t_hard_ms=17.6,
        stratz_duty_u=0.148,
        stratz_min_bs=7,
    )
    pacer = make_iso_prefill_pacer(cfg)
    seen_min_bs_floors: list[int] = []

    def _capture_park(scheduler, chosen, **kwargs):
        seen_min_bs_floors.append(int(kwargs.get("min_bs_floor", 0)))
        return False

    monkeypatch.setattr(
        "sglang_tpu.hooks.hicache_lookahead_load_back.maybe_park_batch_for_host_load",
        _capture_park,
    )
    running = _make_batch([_make_req(f"r{i}", 50_000) for i in range(6)])
    sched = _make_scheduler(
        max_running_requests=22,
        waiting=[_make_req("w0", 20_000)],
        running_batch=running,
    )
    pacer(
        lambda s, prefill_delayer_single_pass=None, running_batch=None: (
            _make_batch([s.waiting_queue.pop(0)], is_extend=True),
            running_batch,
        ),
        sched,
        None,
        running,
    )
    assert seen_min_bs_floors == [7]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
