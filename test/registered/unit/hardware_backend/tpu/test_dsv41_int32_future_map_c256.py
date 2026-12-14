"""SGLANG_TPU_DSV41_INT32_FUTURE_MAP at the DSV4.1 DP8 c256 set (relay pad off,
SGLANG_TPU_SPEC_FRESH_RELAY_ROWS, EAGER_INT32_INPUTS): an int32 spec FutureMap.

Through the c256 world of test_dsv41_relay_pad_c4 (the scheduler's prepare /
resolve / publish / stash with the map the real materialize_future_map hook
builds, TpuSpecWorker's forward_batch_generation, the worker's warmups, a
recording direct_compile), three arms over its FRESH_RELAY_ROWS script:

- off: EAGER_INT32_INPUTS off (int64 map);
- old: EAGER_INT32_INPUTS on with the int64 map (each decode store casts);
- new: EAGER_INT32_INPUTS + INT32_FUTURE_MAP (Int32SpecFutureMap).

Asserted: new vs off identical outputs, Engram history / KV and stored rows /
values; per busy decode step eager launches == off and exactly the 2 store casts
fewer than old; extend casts are warmed; no served store form, gather, cast or
compiled-op key outside the warm set (the warmup's scratch map is int32);
inert with RELAY_PAD; the seq_lens_cpu host widening; the worker's refusals.
"""

from __future__ import annotations

import collections
import functools
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import test_dsv41_relay_pad_c4 as RP  # noqa: E402

from sglang.srt.compilation.compiled_op import compiled_op  # noqa: E402
from sglang.srt.environ import envs as core_envs  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.experimental.speculative import block_spec_worker as bsw  # noqa: E402
from sglang_tpu.experimental.speculative import (  # noqa: E402
    int32_future_map,
    relay_pad,
)
from sglang_tpu.experimental.speculative.int32_future_map import (  # noqa: E402
    Int32SpecFutureMap,
)

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

FLAG = "SGLANG_TPU_DSV41_INT32_FUTURE_MAP"
INT32 = "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS"


# Compiled ops the world never warms: its stubs of the forwards, and
# accept_greedy_step, warmed in serving through its compiled_op warmup (the
# spec-op context, spec_ops.py accept_greedy_step), which the world does not run;
# its inputs are the bucket state, not the map's rows (asserted unchanged).
UNWARMED_IN_WORLD = ("accept_greedy_step",)


def _excluded(name: str) -> bool:
    return name.startswith("stub_") or name in UNWARMED_IN_WORLD


_STUB_TARGET_EXTEND = RP.stub_target_extend


@compiled_op()
def stub_target_extend_int64(last_tokens, positions, rows, history):
    """stub_target_extend with production's sampled dtype: the samplers widen
    their tokens to int64 (sampler.py Sampler.forward, TpuSampler.forward)."""
    tokens, hidden = _STUB_TARGET_EXTEND.__wrapped__(
        last_tokens, positions, rows, history
    )
    return tokens.to(torch.int64), hidden


@functools.cache
def _arm(name: str, sampler: str = "int64"):
    """(world, census, snapshots, stores) of one arm over the c256 script, the
    extend's sampled tokens int64 (production) or int32."""
    int32, flag = {"off": (False, False), "old": (True, False), "new": (True, True)}[
        name
    ]
    stub = {"int64": stub_target_extend_int64, "int32": _STUB_TARGET_EXTEND}[sampler]
    with (
        patch.object(RP, "C256_SET", {**RP.C256_SET, FLAG: flag}),
        patch.object(RP, "stub_target_extend", stub),
    ):
        return RP._fresh_run(True, int32=int32)


SAMPLERS = pytest.mark.parametrize("sampler", ["int64", "int32"])


def _decode_step(step) -> bool:
    return not step[1].startswith("extend")


def _counts(census):
    return {
        step: len(RP._launches(events)) for step, events in RP._per_step(census).items()
    }


def _served_eager(census):
    return {
        (name, key)
        for step, phase, kind, name, key, site in census.events
        if kind == "eager" and step is not None and phase != "warmup"
    }


def _warm_eager(census):
    """Eager keys the warmup ran (casts are recorded by source form only)."""
    return {
        (name, key)
        for step, phase, kind, name, key, site in census.events
        if kind == "eager" and phase == "warmup"
    } | set(census.eager_warm)


def _cast_launches(events, phase):
    return [e for e in events if e[0] == phase and e[1] == "eager" and e[2] == "to"]


# (a) ---------------------------------------------------------------------------


@SAMPLERS
def test_int32_map_installed_and_same_values_as_flag_off(sampler):
    w_off, _, snaps_off, s_off = _arm("off", sampler)
    w_new, _, snaps_new, s_new = _arm("new", sampler)
    w_old = _arm("old", sampler)[0]
    assert type(w_new.future_map) is Int32SpecFutureMap
    assert w_new.future_map.new_seq_lens_buf.dtype == torch.int32
    assert w_new.future_map.output_tokens_buf.dtype == torch.int32
    for world in (w_off, w_old):
        assert type(world.future_map) is RP.FutureMap
        assert world.future_map.new_seq_lens_buf.dtype == torch.int64
    assert w_off.log == w_new.log == w_old.log
    lives = {len(e[1]) for e in w_off.log if e[0] == "decode_out"}
    assert {*range(1, 9), 10, 13, 19} <= lives, lives
    assert len(snaps_off) == len(snaps_new)
    for step, ((h0, kv0), (h1, kv1)) in enumerate(zip(snaps_off, snaps_new)):
        assert torch.equal(h0, h1), step
        assert torch.equal(kv0, kv1), step
    # The same stores, in order, rows and values (dtypes differ by design).
    rows = lambda s: [(x[0], x[1], x[2], x[5], x[6]) for x in RP._serving(s)]  # noqa: E731
    assert rows(s_off) == rows(s_new)
    assert len(rows(s_new)) > 50
    assert all(x[4][-1] == torch.int32 for x in RP._serving(s_new))
    # The relay buffers hold the same values.
    for buf in ("new_seq_lens_buf", "output_tokens_buf"):
        assert (
            getattr(w_off.future_map, buf).tolist()
            == getattr(w_new.future_map, buf).tolist()
        ), buf


# (b) ---------------------------------------------------------------------------


@SAMPLERS
def test_launch_census_decode_equal_off_and_two_casts_fewer_than_old(sampler):
    c_off, c_old, c_new = (_arm(n, sampler)[1] for n in ("off", "old", "new"))
    n_off, n_old, n_new = _counts(c_off), _counts(c_old), _counts(c_new)
    assert n_off.keys() == n_old.keys() == n_new.keys()
    per_new = RP._per_step(c_new)
    per_old = RP._per_step(c_old)
    decode_steps = [s for s in n_off if _decode_step(s) and s[1] != "flush"]
    assert len(decode_steps) > 20
    for step in decode_steps:
        assert n_new[step] == n_off[step], (step, n_off[step], n_new[step])
        assert n_old[step] - n_new[step] == 2, (step, n_old[step], n_new[step])
        # The two: old's publish / stash casts of the int32 rows; new has none.
        assert (
            len(_cast_launches(per_old[step], "forward"))
            + len(_cast_launches(per_old[step], "stash"))
            - len(_cast_launches(per_new[step], "forward"))
            - len(_cast_launches(per_new[step], "stash"))
            == 2
        ), step
    extends = [s for s in n_off if not _decode_step(s)]
    assert extends
    warm = _warm_eager(c_new)
    for step in extends:
        casts = [
            (e[0], e[3][0][1])
            for e in per_new[step]
            if e[1] == "eager" and e[2] == "to" and e[0] != "warmup"
        ]
        if sampler == "int64":
            # Production: the extend's int64 batch.seq_lens and sampled tokens
            # are cast at the int32 map's publish / stash (old and off store
            # them as they are): 2 launches more, both warmed.
            assert n_new[step] == n_off[step] + 2 == n_old[step] + 2, (
                step,
                n_off[step],
                n_old[step],
                n_new[step],
            )
            assert sorted(casts) == [
                ("forward", "torch.int64"),
                ("stash", "torch.int64"),
            ], casts
        else:
            # int32 tokens: stored as they are (old casts them to int64), the
            # seq lens cast at the publish (off casts the tokens in
            # state_to_spec_info): one cast in every arm.
            assert n_new[step] == n_off[step] == n_old[step], (
                step,
                n_off[step],
                n_old[step],
                n_new[step],
            )
            assert casts == [("forward", "torch.int64")], casts
        served_casts = {
            ("to", e[3])
            for e in per_new[step]
            if e[1] == "eager" and e[2] == "to" and e[0] != "warmup"
        }
        assert served_casts <= warm, served_casts - warm
    # Every served cast (and other eager key) of the new arm was warmed or is
    # one the flag-off arm serves too.
    new = _served_eager(c_new) - _served_eager(c_off) - _warm_eager(c_new)
    assert not new, sorted(new, key=repr)


# (c) ---------------------------------------------------------------------------


@SAMPLERS
def test_served_store_forms_gathers_and_compiled_keys_were_warmed(sampler):
    _, census, _, stores = _arm("new", sampler)
    warm_stores = [s for s in stores if s[1] == "warmup"]
    # The warmup's scratch map is the served class: int32 buffers.
    assert warm_stores and all(s[4][-1] == torch.int32 for s in warm_stores)
    warm = {s[2:5] for s in stores if s[1] in ("warmup", "warmup:entry")}
    # Decode and extend stores, and the entry forms the casts read.
    served = {s[2:5] for s in RP._serving(stores) + RP._serving(stores, entries=True)}
    assert served and not served - warm, sorted(served - warm, key=repr)
    keys = collections.defaultdict(set)
    for step, phase, kind, name, key, site in census.events:
        if kind == "compiled" and phase != "warmup" and step is not None:
            keys[name].add(key)
    assert keys["live_relay_rows"] and keys["pad_state_rows"], dict(keys)
    for name in ("live_relay_rows", "pad_state_rows"):
        missing = keys[name] - census.warm[name]
        assert not missing, (name, missing)
    # pad_state_rows now takes the int32 resolve gathers.
    assert all(
        k[1][0][1] == k[1][1][1] == torch.int32 for k in keys["pad_state_rows"]
    ), keys["pad_state_rows"]
    # Every served compiled key but the world's unwarmed ops' was warmed (an op
    # warmup never built has an empty warm set: every key of it is missing).
    arms = {n: _arm(n, sampler)[1] for n in ("off", "old")}
    arms["new"] = census

    def unwarmed(c):
        return {
            (name, key)
            for step, phase, kind, name, key, site in c.events
            if kind == "compiled"
            and phase != "warmup"
            and step is not None
            and not _excluded(name)
            and key not in c.warm.get(name, set())
        }

    for arm, c in arms.items():
        assert not unwarmed(c), (arm, sorted(unwarmed(c), key=repr))
    # The excluded non-stub ops serve the same keys with either int32 map arm.
    for name in UNWARMED_IN_WORLD:
        served = lambda c: {  # noqa: E731
            e[4] for e in c.events if e[2] == "compiled" and e[3] == name and e[0]
        }
        assert served(census) and served(census) == served(arms["old"]), name
    # The extend's [:bs] token views of the sampled bucket (the TP8 layout's
    # sync) are warmed with the int32 map, as are the cap rows' (DP attention).
    warm_entries = {s[4] for s in stores if s[1] == "warmup:entry" and s[2] == "tokens"}
    for dtype in (torch.int64, torch.int32):
        assert ("view", (8,), 0, (5,), dtype) in warm_entries, dtype
        assert ("view", (RP.FRESH_CAP,), 0, (5,), dtype) in warm_entries, dtype
    # Served gathers / stores on the int32 buffers were warmed (the off arm's
    # are on int64 buffers, so subtraction would not hide them).
    int32_eager = {
        (name, key)
        for name, key in _served_eager(census)
        if name in ("__getitem__", "index_copy_") and "torch.int32" in repr(key)
    }
    assert int32_eager and not int32_eager - _warm_eager(census), sorted(
        int32_eager - _warm_eager(census), key=repr
    )


# (d) ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", [False, True])
def test_inert_with_relay_pad(flag):
    built = []
    real_init = Int32SpecFutureMap.__init__

    def init(self, *args, **kwargs):
        built.append(self)
        real_init(self, *args, **kwargs)

    flags = {**RP.C4_SET, INT32: True, FLAG: flag}
    with patch.object(Int32SpecFutureMap, "__init__", init):
        world, census, snaps = RP._run(True, flags=flags)
    assert not built
    fm = world.future_map
    assert type(fm) is relay_pad.PaddedSpecFutureMap
    assert fm.new_seq_lens_buf.dtype == fm.output_tokens_buf.dtype == torch.int32
    if flag:
        base_world, base_census, base_snaps = _relay_pad_int32_flag_off()
        assert world.log == base_world.log
        strip = lambda c: [e[:5] for e in c.events]  # noqa: E731
        assert strip(census) == strip(base_census)
        assert dict(census.warm) == dict(base_census.warm)
        for (h0, kv0), (h1, kv1) in zip(snaps, base_snaps):
            assert torch.equal(h0, h1) and torch.equal(kv0, kv1)


@functools.cache
def _relay_pad_int32_flag_off():
    return RP._run(True, flags={**RP.C4_SET, INT32: True, FLAG: False})


# (e) ---------------------------------------------------------------------------


def test_resolve_seq_lens_cpu_widens_the_host_mirror():
    pool = SimpleNamespace(req_to_token=torch.zeros((5, 8), dtype=torch.int64), size=5)
    fm = Int32SpecFutureMap("cpu", RP._DSPARK, pool, needs_cpu_seq_lens=True)
    assert fm.new_seq_lens_buf.dtype == torch.int32
    fm.new_seq_lens_buf = torch.tensor([0, 11, 22, 33, 44], dtype=torch.int32)
    fi = torch.tensor([3, 1], dtype=torch.int64)
    batch = SimpleNamespace(
        spec_info=SimpleNamespace(future_indices=fi),
        seq_lens=None,
        seq_lens_cpu=None,
        seq_lens_sum=None,
    )
    fm.resolve_seq_lens_cpu(batch)
    assert batch.seq_lens.dtype == torch.int32
    assert batch.seq_lens.tolist() == [33, 11]
    assert batch.seq_lens_cpu.dtype == torch.int64
    assert batch.seq_lens_cpu.tolist() == [33, 11]
    assert batch.seq_lens_sum == 44
    # The GPU-only path leaves the mirror unset.
    fm.needs_cpu_seq_lens = False
    fm.resolve_seq_lens_cpu(batch)
    assert batch.seq_lens_cpu is None


# refusals ---------------------------------------------------------------------


def _schedule(**fields):
    return patch.object(bsw, "get_schedule", lambda: SimpleNamespace(**fields))


def test_eager_int32_without_relay_pad_needs_the_flag():
    check = functools.partial(
        bsw._check_eager_int32_support, RP._DSPARK, sampled_drafts=False
    )
    with tpu_envs.SGLANG_TPU_DSV41_EAGER_INT32_INPUTS.override(True):
        with tpu_envs.SGLANG_TPU_DSV41_INT32_FUTURE_MAP.override(False):
            with pytest.raises(
                NotImplementedError,
                match="^SGLANG_TPU_DSV41_EAGER_INT32_INPUTS needs "
                "SGLANG_TPU_DSV41_RELAY_PAD$",
            ):
                check(relay_pad=False)
            check(relay_pad=True)
        with tpu_envs.SGLANG_TPU_DSV41_INT32_FUTURE_MAP.override(True):
            with _schedule(disable_overlap_schedule=False):
                check(relay_pad=False)
                with core_envs.SGLANG_OPT_DSV41_DSPARK_POST_FOLD.override(True):
                    with pytest.raises(NotImplementedError, match="POST_FOLD"):
                        check(relay_pad=False)
            with _schedule(disable_overlap_schedule=True):
                with pytest.raises(NotImplementedError, match="overlap"):
                    check(relay_pad=False)
            with (
                _schedule(disable_overlap_schedule=False),
                pytest.raises(NotImplementedError, match="greedy drafts"),
            ):
                bsw._check_eager_int32_support(
                    RP._DSPARK, relay_pad=False, sampled_drafts=True
                )
            eagle = SimpleNamespace(is_dspark=lambda: False)
            with pytest.raises(NotImplementedError, match="DSpark only"):
                bsw._check_eager_int32_support(
                    eagle, relay_pad=False, sampled_drafts=False
                )
    # Flag-off: nothing to refuse.
    with tpu_envs.SGLANG_TPU_DSV41_EAGER_INT32_INPUTS.override(False):
        check(relay_pad=False)


def test_decision_and_refused_static_verify_relay():
    int32_future_map._reset_for_tests()
    cases = [
        ({FLAG: False, INT32: True}, (False, "flag_off")),
        ({FLAG: True, INT32: False}, (False, "eager_int32_off")),
        (
            {FLAG: True, INT32: True, "SGLANG_TPU_DSV41_RELAY_PAD": True},
            (False, "relay_pad_on"),
        ),
        ({FLAG: True, INT32: True}, (True, "installed")),
    ]
    for flags, expected in cases:
        flags = {"SGLANG_TPU_DSV41_RELAY_PAD": False, **flags}
        with contextlib_overrides(flags):
            assert int32_future_map._decision() == expected
            assert int32_future_map.serves() is expected[0]
            assert int32_future_map.future_map_int_dtype() == (
                torch.int32 if expected[0] else torch.int64
            )
    # A map whose base adopted the int64 static-verify relay is refused.
    pool = SimpleNamespace(req_to_token=torch.zeros((5, 8), dtype=torch.int64))
    real = RP.FutureMap.__init__

    def init(self, *args, **kwargs):
        real(self, *args, **kwargs)
        self._relay = object()

    with patch.object(RP.FutureMap, "__init__", init):
        with pytest.raises(ValueError, match="POST_FOLD"):
            Int32SpecFutureMap("cpu", RP._DSPARK, pool)


def contextlib_overrides(flags):
    import contextlib

    stack = contextlib.ExitStack()
    for name, value in flags.items():
        stack.enter_context(getattr(tpu_envs, name).override(value))
    return stack


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
