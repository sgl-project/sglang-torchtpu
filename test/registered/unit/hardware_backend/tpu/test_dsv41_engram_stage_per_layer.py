"""SGLANG_TPU_DSV41_ENGRAM_STAGE_PER_LAYER: with ENGRAM_STAGE_COMPILED, the
compiled verify stage returns each Engram layer's staged ids as its own output
instead of one joint [L, T * C] array that stage() unbinds into views of one
buffer. A view is materialized by an eager program wherever it is read as a
whole tensor (the split cut's host copy of the cut layer's ids, the next
compiled program's inputs); owned per-layer outputs need none.

Through the public entry (EngramDeviceHistory.stage): the staged ids are
bit-identical with the env off and on; on, every verify's entries are owned,
contiguous and in separate buffers, in the warmup and in serving alike, and
also when the program's outputs come back as fresh buffers (as a TPU program's
always do; CPU eager would otherwise hide a form change); off, they stay views.
The in-verify joint function and decode / extend are untouched."""

import logging
import sys

import pytest
import torch
from test_dsv41_engram_stage_compiled import (  # noqa: F401  (autouse fixtures)
    MM,
    _assert_same,
    _clear_device_histories,
    _compiled_ops_active,
    _FakeDirect,
    _fresh_programs,
    _replay,
    _run,
    _script,
    _two_reqs,
    _verify_batch,
)

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import engram_device_history

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

BLOCKS = [[1, 4, 6, 2], [MM, 0, 5, 3]]


def _per_layer(on):
    return tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_PER_LAYER.override(on)


def _owned_separate(staged):
    """Each entry its own contiguous buffer at offset 0, no two sharing storage."""
    ptrs = [t.untyped_storage().data_ptr() for t in staged]
    return (
        all(t._base is None for t in staged)
        and all(t.is_contiguous() and t.storage_offset() == 0 for t in staged)
        and len(set(ptrs)) == len(ptrs)
    )


def _form(staged):
    return tuple(
        (
            tuple(t.shape),
            t.dtype,
            t._base is None,
            t.is_contiguous(),
            t.storage_offset(),
        )
        for t in staged
    )


def _stage_verify(run, reqs):
    fb = _verify_batch(reqs, BLOCKS, 2)
    return run.owner.stage(fb.input_ids, fb)


@pytest.mark.parametrize("seed", range(8))
def test_randomized_differential_per_layer_off_vs_on(seed):
    """8 seeds x 24 random ops (admission, extend, decode, verify, commit,
    finish, idle): every staged id and the history after every op are
    bit-identical with the env off and on, both with the compiled stage."""
    script = _script(seed)
    with _compiled_ops_active(), _per_layer(False):
        trace_off = _replay(_run(True), script)
    engram_device_history._verify_stage_program.cache_clear()
    with _compiled_ops_active(), _per_layer(True):
        trace_on = _replay(_run(True), script)
        assert sum(len(p.calls) for p in _FakeDirect.instances) > 0
    _assert_same(trace_off, trace_on)


def test_on_verify_entries_are_owned_and_separate():
    with _compiled_ops_active(), _per_layer(True):
        run = _run(True)
        reqs = _two_reqs(run)
        staged = _stage_verify(run, reqs)
        assert len(staged) > 1
        assert _owned_separate(staged)


def test_off_verify_entries_are_views_of_one_buffer():
    """The defect the env removes: unbind views share the joint array."""
    with _compiled_ops_active(), _per_layer(False):
        run = _run(True)
        reqs = _two_reqs(run)
        staged = _stage_verify(run, reqs)
        assert all(t._base is not None for t in staged)
        assert len({t.untyped_storage().data_ptr() for t in staged}) == 1


def test_form_is_the_same_in_warmup_and_serving():
    """The downstream programs' input form (shape, dtype, owned) does not depend
    on the phase that staged it, so serving reuses the warmup's specializations."""
    with _compiled_ops_active(), _per_layer(True):
        run = _run(True)
        reqs = _two_reqs(run)
        _FakeDirect.phase = "warmup"
        warm = _stage_verify(run, reqs)
        _FakeDirect.phase = "serving"
        serve = _stage_verify(run, reqs)
    assert _form(warm) == _form(serve)
    assert _owned_separate(serve)


def test_fresh_program_outputs_keep_the_form_and_ids():
    """A TPU program returns fresh buffers. Mimic that (each output re-allocated)
    and check the staged form and ids do not change: CPU eager alone cannot show
    a view-to-owned flip."""
    with _compiled_ops_active(), _per_layer(True):
        run = _run(True)
        reqs = _two_reqs(run)
        plain = _stage_verify(run, reqs)
    engram_device_history._verify_stage_program.cache_clear()
    original = _FakeDirect.__call__

    def fresh(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        if isinstance(out, tuple):
            return tuple(torch.empty_like(t).copy_(t) for t in out)
        return torch.empty_like(out).copy_(out)

    with _compiled_ops_active(), _per_layer(True):
        _FakeDirect.__call__ = fresh
        try:
            run = _run(True)
            reqs = _two_reqs(run)
            got = _stage_verify(run, reqs)
        finally:
            _FakeDirect.__call__ = original
    assert _form(got) == _form(plain)
    assert all(torch.equal(a, b) for a, b in zip(got, plain, strict=True))


def test_joint_function_is_unchanged_and_per_layer_is_keyed():
    """The in-verify path (VerifyStageInputs.words) traces program.joint, which
    still returns the joint [L, T * C] array; per_layer is part of the program
    cache key, so no stale program is reused across settings."""
    op = object()
    make = engram_device_history._verify_stage_program
    on = make(op, ("tpu", 0), True)
    off = make(op, ("tpu", 0), False)
    assert on is not off
    assert on.per_layer and on.joint is not on.fn
    assert not off.per_layer and off.joint is off.fn
    assert make(op, ("tpu", 0), True) is on


def test_eager_fallback_keeps_the_owned_form(caplog):
    """A ragged verify (the compiled stage's eager fallback) stages the same
    owned per-layer form as the program, so a bucket never mixes forms."""
    with _compiled_ops_active(), _per_layer(True):
        run = _run(True)
        reqs = _two_reqs(run)
        fb = _verify_batch(reqs, [[1, 4], [MM, 0, 5]], 2, ragged=True)
        staged = run.owner.stage(fb.input_ids, fb)
        assert _FakeDirect.instances == [] or all(
            not p.calls for p in _FakeDirect.instances
        )
    assert _owned_separate(staged)


def test_idle_padding_form_is_owned():
    """Idle / zero-token forwards stage padding words: each entry contiguous at
    offset 0 (one shared tensor, as before), i.e. no view inputs either."""
    with _compiled_ops_active(), _per_layer(True):
        run = _run(True)
        words = run.owner._padding_words(8)
    assert all(t._base is None and t.is_contiguous() for t in words)


def test_without_stage_compiled_the_env_is_inert():
    """PER_LAYER alone builds no program; decode never takes it either way."""
    with _compiled_ops_active(), _per_layer(True):
        run = _run(False)
        assert run.owner._verify_program is None
        reqs = _two_reqs(run)
        _stage_verify(run, reqs)
        run.decode(reqs, [6, 5], pad_b=2)
        assert _FakeDirect.instances == []


def test_engagement_line(caplog):
    with (
        _compiled_ops_active(),
        _per_layer(True),
        caplog.at_level(logging.INFO, logger=engram_device_history.__name__),
    ):
        run = _run(True)
        reqs = _two_reqs(run)
        _stage_verify(run, reqs)
    lines = [
        r.getMessage()
        for r in caplog.records
        if "site=engram_stage_per_layer" in r.getMessage()
    ]
    assert lines == ["[dsv41] site=engram_stage_per_layer used=True"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
