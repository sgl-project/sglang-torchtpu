"""SGLANG_TPU_DSV41_DRAFT_CONTEXT_PP_FAST on CPU, flag on vs off.

- The real TpuDraftWorker.draft_context (draft_pp_context, draft_tp_context and the
  MoE backend scopes) in test_dsv41_relay_pad_c4's TP8 world over _tp8_script
  (extend, merges, a retraction, re-admission, 90+ decode steps; 77 draft scopes
  in this stubbed world): every parallel
  name, the pp globals, the scoped overrides and the MoE flags are identical inside
  and after every draft scope; flag on runs the full topology check once.
- Anything that can change a non-pp check falls back to the full check: a config
  bag write (permanent or scoped), a stamp write, an outer non-pp override, an
  override of other or fewer names. Invalid pp values raise the same error.
- A CPU microbench of draft_context enter + exit (``-k microbench -s``).
"""

from __future__ import annotations

import contextlib
import statistics
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils._pytree import tree_flatten

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import test_dsv41_relay_pad_c4 as RP  # noqa: E402

from sglang.srt import runtime_context  # noqa: E402
from sglang.srt.distributed import parallel_state  # noqa: E402
from sglang.srt.runtime_context import (  # noqa: E402
    _ConfigBag,
    _parallel_config_leaves,
    _parallel_fields,
    get_flags,
    get_parallel,
    set_pp_override_fast_path,
)
from sglang.srt.speculative.spec_utils import draft_pp_context  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.experimental.speculative import draft_worker  # noqa: E402
from sglang_tpu.experimental.speculative.draft_worker import (  # noqa: E402
    TpuDraftWorker,
)

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

FLAG = "SGLANG_TPU_DSV41_DRAFT_CONTEXT_PP_FAST"

# Module-level so both arms see the same group objects.
_SELF_PP = SimpleNamespace(world_size=1, rank_in_group=0)
_TARGET_PP = SimpleNamespace(world_size=1, rank_in_group=0)
_FAKE_DRAFT = SimpleNamespace(
    parallel_layout=SimpleNamespace(tp_group=None, disable_cp=False)
)

# A consistent Layout-2 topology (TP8, attention DP 1, EP4 x MoE-TP 2), every name
# _validate_parallel reads, so the full check does its real work.
_TOPOLOGY = dict(
    tp_size=8,
    tp_rank=0,
    attn_tp_size=8,
    attn_tp_rank=0,
    attn_dp_size=1,
    attn_dp_rank=0,
    attn_cp_size=1,
    attn_cp_rank=0,
    moe_ep_size=4,
    moe_ep_rank=0,
    moe_dp_size=1,
    moe_tp_size=2,
    pp_size=1,
    pp_rank=0,
)
_GROUPS = dict(
    tp_group=SimpleNamespace(world_size=8),
    attn_tp_group=SimpleNamespace(world_size=8),
    attn_cp_group=SimpleNamespace(world_size=1),
    moe_ep_group=SimpleNamespace(world_size=4),
    pp_group=_TARGET_PP,
)


def _norm(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return (type(value).__name__, value)
    return ("obj", id(value))


def _parallel_snapshot() -> tuple:
    parallel = get_parallel()
    out = []
    for name in sorted(_parallel_fields()):
        try:
            out.append((name, _norm(getattr(parallel, name))))
        except Exception as e:  # unwritten names raise; the message must agree too
            out.append((name, ("raises", type(e).__name__, str(e))))
    moe = get_flags().moe
    out += [
        ("_PP", _norm(parallel_state._PP)),
        ("_PP_STATE_PATCHED", parallel_state._PP_STATE_PATCHED),
        ("_overrides", tuple((k, _norm(v)) for k, v in parallel._overrides.items())),
        ("moe.runner_backend", _norm(moe.runner_backend)),
        ("moe.a2a_backend", _norm(moe.a2a_backend)),
        ("moe.disable_fp4_allgather", _norm(moe.disable_fp4_allgather)),
        ("moe.speculative_context", _norm(moe.speculative_context)),
    ]
    return tuple(out)


class _ValidateCounter:
    def __init__(self):
        self.calls = 0
        self._real = runtime_context._validate_parallel

    def __call__(self, parallel, source):
        self.calls += 1
        return self._real(parallel, source)


@contextlib.contextmanager
def _arm(fast: bool):
    """The flag as TpuDraftWorker.__init__ applies it, the pp globals of a pp-off
    target, and a validation counter; restores the switch and the memo."""
    counter = _ValidateCounter()
    parallel = get_parallel()
    with contextlib.ExitStack() as stack:
        stack.enter_context(getattr(tpu_envs, FLAG).override(fast))
        stack.enter_context(patch.object(parallel_state, "_SELF_PP", _SELF_PP))
        stack.enter_context(patch.object(parallel_state, "_PP", _TARGET_PP))
        stack.enter_context(
            patch.object(runtime_context, "_validate_parallel", counter)
        )
        parallel._pp_memo = None
        assert draft_worker._engage_pp_override_fast_path() is fast
        try:
            yield counter
        finally:
            set_pp_override_fast_path(False)
            parallel._pp_memo = None


@contextlib.contextmanager
def _published_topology():
    """A parallel config bag plus stamped ranks and groups, as after publish and
    distributed init; restored afterwards."""
    parallel = get_parallel()
    leaves = _parallel_config_leaves()
    bag = _ConfigBag("parallel")
    stamp = {}
    for name, value in {**_TOPOLOGY, **_GROUPS}.items():
        if name in leaves:
            bag._set(name, value)
        else:
            stamp[name] = value
    saved = (parallel._config, dict(parallel._stamp), parallel._overrides)
    parallel._config = bag
    parallel._stamp = stamp
    parallel._stamp_version += 1
    parallel._overrides = {}
    try:
        yield bag
    finally:
        parallel._config, parallel._stamp, parallel._overrides = (
            saved[0],
            saved[1],
            saved[2],
        )
        parallel._stamp_version += 1


def _draft_scope():
    return TpuDraftWorker.draft_context(_FAKE_DRAFT)


def test_pp_terms_are_parallel_fields():
    assert runtime_context._PP_TERMS <= _parallel_fields()


# --- the decode run --------------------------------------------------------------


def _decode_run(fast: bool):
    log = []
    counter_box = {}

    @contextlib.contextmanager
    def recorded_draft_context():
        before = counter_box["c"].calls
        with _draft_scope():
            log.append(("in", counter_box["c"].calls - before, _parallel_snapshot()))
            yield
        log.append(("out", 0, _parallel_snapshot()))

    real_worker = RP._World._worker

    def worker(self):
        w = real_worker(self)
        w._block_draft_worker.draft_context = recorded_draft_context
        return w

    with _arm(fast) as counter, patch.object(RP._World, "_worker", worker):
        counter_box["c"] = counter
        _, _, outputs = RP._run(True, tp8=True)
    return log, outputs, counter


@pytest.fixture(scope="module")
def decode_runs():
    return _decode_run(False), _decode_run(True)


def test_decode_run_parallel_state_identical(decode_runs):
    (log_off, out_off, _), (log_on, out_on, _) = decode_runs
    script = [label for label, _ in RP._tp8_script()]
    assert {"extend_merge", "retract_filter_miss", "readmit_retracted"} <= set(script)
    assert len(log_off) == len(log_on) >= 2 * 70
    for index, ((side_off, _, snap_off), (side_on, _, snap_on)) in enumerate(
        zip(log_off, log_on)
    ):
        assert side_off == side_on, index
        assert snap_off == snap_on, (index, side_off)
    leaves_off, spec_off = tree_flatten(out_off)
    leaves_on, spec_on = tree_flatten(out_on)
    assert spec_off == spec_on
    for a, b in zip(leaves_off, leaves_on):
        if isinstance(a, torch.Tensor):
            assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
        else:
            assert a == b


def test_decode_run_inside_scope_is_the_draft_view(decode_runs):
    (log_off, _, _), _ = decode_runs
    for side, _, snap in log_off:
        state = dict(snap)
        if side == "in":
            assert state["pp_group"] == _norm(_SELF_PP)
            assert state["_PP"] == _norm(_SELF_PP)
            assert state["_PP_STATE_PATCHED"] is True
        else:
            assert state["_PP"] == _norm(_TARGET_PP)
            assert state["_PP_STATE_PATCHED"] is False


def test_decode_run_full_check_once_with_the_flag(decode_runs):
    (log_off, _, _), (log_on, _, _) = decode_runs
    checks_off = [n for side, n, _ in log_off if side == "in"]
    checks_on = [n for side, n, _ in log_on if side == "in"]
    assert set(checks_off) == {1}
    assert checks_on[0] == 1 and sum(checks_on) == 1


# --- fallbacks --------------------------------------------------------------------


def _enter(scope_factory) -> tuple:
    """Enter and leave a scope: the snapshots inside and after, or the error."""
    try:
        with scope_factory():
            inside = _parallel_snapshot()
    except Exception as e:
        return ("raises", type(e).__name__, str(e), _parallel_snapshot())
    return ("ok", inside, _parallel_snapshot())


def _both_arms(script):
    """Run ``script(enter)`` under both arms on a published topology; return each
    arm's outcomes and full checks per entry."""
    results = []
    for fast in (False, True):
        with _published_topology() as bag, _arm(fast) as counter:
            outcomes = []

            def enter(scope_factory=_draft_scope):
                before = counter.calls
                outcome = _enter(scope_factory)
                outcomes.append((outcome, counter.calls - before))
                return outcomes[-1]

            script(enter, bag)
        results.append(outcomes)
    off, on = results
    assert [o for o, _ in off] == [o for o, _ in on]
    return [n for _, n in off], [n for _, n in on], [o for o, _ in on]


def test_steady_state_skips_the_full_check():
    def script(enter, bag):
        for _ in range(5):
            enter()

    off, on, outcomes = _both_arms(script)
    assert off == [1] * 5 and on == [1, 0, 0, 0, 0]
    assert all(o[0] == "ok" for o in outcomes)


def test_bag_write_falls_back():
    def script(enter, bag):
        enter()
        enter()
        bag._set("tp_size", bag.tp_size)  # same value, still a write
        enter()
        enter()
        bag._set("attn_dp_size", 2)  # breaks tp == attn_tp * attn_dp * attn_cp
        enter()
        enter()
        bag._set("attn_dp_size", 1)
        enter()
        enter()

    off, on, outcomes = _both_arms(script)
    assert on == [1, 0, 1, 0, 1, 1, 1, 0]
    assert [o[0] for o in outcomes] == ["ok"] * 4 + ["raises"] * 2 + ["ok"] * 2
    assert "tp_size == attn_tp_size * attn_dp_size * attn_cp_size" in outcomes[4][2]


def test_scoped_bag_override_falls_back():
    def script(enter, bag):
        enter()
        with bag.override(attn_dp_size=2):  # breaks tp == attn_tp * attn_dp * attn_cp
            enter()
        enter()
        enter()

    off, on, outcomes = _both_arms(script)
    assert on == [1, 1, 1, 0]
    assert [o[0] for o in outcomes] == ["ok", "raises", "ok", "ok"]


def test_stamp_write_falls_back():
    def script(enter, bag):
        enter()
        get_parallel().override_permanently(moe_ep_rank=3)
        enter()
        enter()
        get_parallel().clear_stamp()
        enter()
        enter()

    off, on, outcomes = _both_arms(script)
    assert on == [1, 1, 0, 1, 0]
    assert all(o[0] == "ok" for o in outcomes)


def test_outer_non_pp_override_falls_back():
    def script(enter, bag):
        enter()
        with get_parallel().override(attn_dp_rank=0, moe_ep_rank=2):
            enter()
            enter()
        enter()
        with get_parallel().override(moe_ep_rank=9):  # never entered: out of range
            pass

    def guarded(enter, bag):
        try:
            script(enter, bag)
        except ValueError as e:
            enter(lambda: contextlib.nullcontext())
            assert "moe_ep_rank" in str(e)

    off, on, outcomes = _both_arms(guarded)
    # Inner pp scope: memo from outside does not match, so one full check, then
    # its own memo holds; back outside the memo no longer matches.
    assert on[:4] == [1, 1, 0, 1]


def test_other_or_fewer_names_take_the_full_path():
    def pp_two_terms():
        return get_parallel().override(pp_size=1, pp_rank=0)

    def pp_plus_one():
        return get_parallel().override(
            pp_size=1, pp_rank=0, pp_group=_SELF_PP, attn_dp_rank=0
        )

    def script(enter, bag):
        enter()
        for _ in range(3):
            enter(pp_two_terms)
            enter(pp_plus_one)

    off, on, _ = _both_arms(script)
    assert on == off == [1] + [1] * 6


@pytest.mark.parametrize(
    "group",
    [
        SimpleNamespace(world_size=1, rank_in_group=0),
        SimpleNamespace(world_size=2, rank_in_group=1),
        SimpleNamespace(world_size=2, rank_in_group=2),  # rank out of range
        SimpleNamespace(world_size=0, rank_in_group=0),  # no rank fits
        SimpleNamespace(world_size=1, rank_in_group=-1),
        SimpleNamespace(world_size=True, rank_in_group=0),  # bool: unreadable
        SimpleNamespace(world_size=1, rank_in_group=False),
        SimpleNamespace(world_size="1", rank_in_group=0),
        SimpleNamespace(world_size=1.0, rank_in_group=0),
    ],
)
def test_pp_values_match_the_full_check(group):
    """After the memo is primed, each pp value set (some invalid) gives what the
    full check gives; a mismatched group width is checked too."""
    mismatched = SimpleNamespace(world_size=3, rank_in_group=0)

    def with_group(g, size=None):
        return lambda: get_parallel().override(
            pp_size=g.world_size if size is None else size,
            pp_rank=g.rank_in_group,
            pp_group=g,
        )

    def script(enter, bag):
        enter()
        enter(with_group(group))
        enter(with_group(group))
        enter(with_group(mismatched, size=1))  # pp_group.world_size != pp_size
        enter()

    _both_arms(script)


class _RaisingWidth:
    rank_in_group = 0

    @property
    def world_size(self):
        raise RuntimeError("group torn down")


def test_raising_group_width_matches_the_full_check():
    g = _RaisingWidth()

    def script(enter, bag):
        enter()
        enter(
            lambda: get_parallel().override(pp_size=1, pp_rank=0, pp_group=g)
        )
        enter()

    off, on, outcomes = _both_arms(script)
    assert outcomes[1][0] == "raises" and "group torn down" in outcomes[1][2]


# --- microbench --------------------------------------------------------------------


def _time_per_call(scope_factory, n=20000, repeats=7) -> float:
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(n):
            with scope_factory():
                pass
        samples.append((time.perf_counter() - t0) / n * 1e6)
    return statistics.median(samples)


def test_microbench_draft_context():
    rows = {}
    for fast in (False, True):
        with _published_topology(), _arm(fast) as counter:
            with _draft_scope():
                pass  # prime
            before = counter.calls
            rows[fast] = (
                _time_per_call(_draft_scope),
                _time_per_call(draft_pp_context),
                counter.calls - before,
            )
    off, on = rows[False], rows[True]
    print(
        f"\n[microbench] draft_context us/call: off {off[0]:.2f} on {on[0]:.2f} "
        f"saved {off[0] - on[0]:.2f} | draft_pp_context: off {off[1]:.2f} "
        f"on {on[1]:.2f} saved {off[1] - on[1]:.2f} | full checks off "
        f"{off[2]} on {on[2]}"
    )
    assert on[2] == 0 and off[2] > 0
    assert on[0] < off[0]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
