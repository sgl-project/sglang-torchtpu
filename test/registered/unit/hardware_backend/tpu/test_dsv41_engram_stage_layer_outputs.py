"""SGLANG_TPU_DSV41_ENGRAM_STAGE_LAYER_OUTPUTS: with the compiled verify stage
(SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED) on, the program returns each Engram
layer's staged words as its own output buffer instead of one [L, T * C] output
that stage() unbinds into views (on TPU the forward's launch materialized the
view with an eager as_strided program). Through the public entries
(EngramDeviceHistory.stage and the forward shim): the staged ids and the
history are bit-identical to the joint program and to the eager path; nothing
runs eagerly after the program; the forward binds no view; the warmup's verify
forwards compile one specialization per bucket and serving adds none.

The program runs through a direct_compile stand-in that, as a TPU executable,
returns every output leaf as a fresh buffer."""

import contextlib
import logging
import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from test_dsv41_engram_device_history import (  # noqa: F401  (autouse fixture)
    IMAGE,
    MM,
    NUM_COLS,
    _clear_device_histories,
    _mode,
    _Req,
    _Run,
)
from test_dsv41_engram_stage_compiled import (
    _HASH,
    BLOCK,
    _assert_same,
    _bucket,
    _FakeDirect,
    _marked_cpu_ops,
    _OpLog,
    _replay,
    _script,
    _shim,
    _shim_forward,
    _tokens,
    _two_reqs,
    _verify_batch,
)
from torch.utils._pytree import tree_map

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import engram_device_history

# Nightly only: ~118 s in the single-chip phase, too slow for the 45-minute
# TPU PR gate (execution budget) on this branch.
register_tpu_ci(
    est_time=150,
    suite="nightly-tpu-4-v7",
    nightly=True,
)


@pytest.fixture(autouse=True)
def _fresh_programs():
    engram_device_history._verify_stage_program.cache_clear()
    engram_device_history._STAGE_COMPILED_LOGGED.clear()
    yield
    engram_device_history._verify_stage_program.cache_clear()


class _FreshDirect(_FakeDirect):
    """_FakeDirect whose outputs are fresh buffers, as a TPU executable's are
    (the CPU function's outputs may share storage with its inputs or with each
    other; a PJRT execute's never do)."""

    def __call__(self, *args, **kwargs):
        out = super().__call__(*args, **kwargs)
        # The executable's output copy belongs to the program region.
        _FakeDirect.inside = True
        try:
            return tree_map(lambda t: t.clone(), out)
        finally:
            _FakeDirect.inside = False


@contextlib.contextmanager
def _active():
    _FakeDirect.instances = []
    _FakeDirect.phase = "warmup"
    with (
        patch.object(engram_device_history, "_direct_compile_active", lambda: True),
        patch.object(engram_device_history, "_direct_compile", lambda: _FreshDirect),
    ):
        yield


def _run(stage_compiled, layer_outputs, **kw):
    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED.override(stage_compiled),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_LAYER_OUTPUTS.override(layer_outputs),
    ):
        return _Run(**kw)


def _view_inputs(staged):
    """The staged tensors direct_compile's view-input census
    (_log_view_inputs) would name: each costs an eager as_strided program at
    the forward's launch on TPU."""
    return [
        t
        for t in staged
        if t._base is not None or t.storage_offset() != 0 or not t.is_contiguous()
    ]


# ---------------------------------------------------------------------------
# Differential: bitwise against the joint program and the eager path.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_randomized_differential_vs_joint_and_eager(seed):
    """12 seeds x 24 random ops (admit, extend, decode, verify + commit, finish,
    idle, bucket changes, 15 % ragged): staged ids and history after every op
    bit-identical across eager / joint program / per-layer program."""
    script = _script(seed)
    trace_eager = _replay(_run(False, False), script)
    with _active():
        trace_joint = _replay(_run(True, False), script)
    with _active():
        run = _run(True, True)
        trace_layers = _replay(run, script)
        (program,) = _FakeDirect.instances
        assert run.owner._verify_program.layer_outputs
    _assert_same(trace_eager, trace_layers)
    _assert_same(trace_joint, trace_layers)
    want = 2 * sum(1 for s in script if s[0] == "verify" and not s[5])
    assert len(program.calls) == want


@pytest.mark.parametrize("fused_casts", [False, True])
@pytest.mark.parametrize("async_upload", [False, True])
def test_differential_with_the_other_engram_flags(fused_casts, async_upload):
    script = _script(202, steps=30)
    flags = dict(fused_casts=fused_casts, async_upload=async_upload)
    with _active():
        trace_joint = _replay(_run(True, False, **flags), script)
    with _active():
        trace_layers = _replay(_run(True, True, **flags), script)
        assert sum(len(p.calls) for p in _FakeDirect.instances) > 0
    _assert_same(trace_joint, trace_layers)


# ---------------------------------------------------------------------------
# Form and launch census: no view, no eager op after the program.
# ---------------------------------------------------------------------------


def _stage_ops(layer_outputs, pad_b=2):
    with patch.object(
        engram_device_history,
        "_cpu_ops",
        _marked_cpu_ops(engram_device_history._cpu_ops),
    ):
        run = _run(True, layer_outputs)
    reqs = _two_reqs(run)
    fb = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], pad_b)
    run.owner.stage(fb.input_ids, fb)  # constants + signature outside the census
    _HASH["calls"] = []
    log = _OpLog()
    with log:
        staged = run.owner.stage(fb.input_ids, fb)
    ops = [(name, where) for name, where in log.ops if where != "hash"]
    return ops, list(_HASH["calls"]), staged


def test_launch_census_and_output_form():
    """Joint program: the program, then an eager ``unbind`` whose L views reach
    the forward (L - 0 view inputs; on TPU the launch materializes them with an
    eager as_strided program). Per-layer: the program only (nothing eager after
    it), and L own buffers: offset 0, contiguous, no base, distinct storages,
    int32 [T * C], the same values."""
    with _active():
        ops_joint, hash_joint, staged_joint = _stage_ops(False)
    with _active():
        ops_layers, hash_layers, staged_layers = _stage_ops(True)
    assert hash_joint == hash_layers == ["program"]
    outside_joint = [n for n, w in ops_joint if w == "eager"]
    outside_layers = [n for n, w in ops_layers if w == "eager"]
    after_joint = outside_joint[outside_joint.index("unbind") :]
    assert after_joint == ["unbind"]
    # Per-layer: the eager stream is the joint one without its trailing unbind.
    assert outside_layers == outside_joint[: outside_joint.index("unbind")]
    assert outside_layers == outside_joint[:-1]
    inside_layers = [n for n, w in ops_layers if w == "program"]
    # The program's per-layer copies, then the stand-in's output copies.
    assert inside_layers[-5:] == ["unbind", "clone", "clone", "clone", "clone"]

    assert len(staged_joint) == len(staged_layers) == 2
    assert len(_view_inputs(staged_joint)) == 2
    assert _view_inputs(staged_layers) == []
    storages = set()
    for a, b in zip(staged_joint, staged_layers, strict=True):
        assert b.dtype == torch.int32 and b.shape == a.shape == (2 * BLOCK * NUM_COLS,)
        assert torch.equal(a, b)
        assert b._base is None and b.storage_offset() == 0 and b.is_contiguous()
        storages.add(b.untyped_storage().data_ptr())
    assert len(storages) == 2
    print(
        f"[launch census] after-program eager ops: joint={after_joint} "
        f"layers={[]}; view inputs to the forward: joint="
        f"{len(_view_inputs(staged_joint))} layers=0"
    )


def test_eager_fallbacks_keep_their_form():
    """A ragged verify and a frozen unwarmed signature still take the eager
    path (unbind views of the eager op's output), with the same ids."""
    with _active():
        run = _run(True, True)
        reqs = _two_reqs(run)
        fb = _verify_batch(reqs, [[1, 2], [3, 4, 5]], 4, ragged=True)
        ragged = run.owner.stage(fb.input_ids, fb)
        assert not _FakeDirect.instances or not _FakeDirect.instances[0].calls
        assert len(_view_inputs(ragged)) == 2
        fb2 = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], 2)
        run.owner.stage(fb2.input_ids, fb2)
        with patch.object(engram_device_history, "_serving_frozen", lambda: True):
            fb4 = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], 4)
            got4 = run.owner.stage(fb4.input_ids, fb4)
        (program,) = _FakeDirect.instances
        assert len(program.calls) == 1
    eager = _run(False, False)
    _two_reqs(eager)
    want4 = eager.owner.stage(fb4.input_ids, fb4)
    assert all(torch.equal(a, b) for a, b in zip(got4, want4, strict=True))


# ---------------------------------------------------------------------------
# Warmup census through the forward shim.
# ---------------------------------------------------------------------------


def test_warmup_compiles_every_bucket_and_serving_adds_none():
    """The TARGET_VERIFY warmup's dummy batches (the decoder policy's layout) at
    every verify bucket, through the forward shim, compile the per-layer
    program once per bucket; 200 frozen serving verifies add no
    specialization, always take the program, and hand the forward L own
    buffers equal to the joint program's ids."""
    from sglang_tpu.compilation.decoder_compile_policy import (
        _DummyForwardBatchFields,
    )

    buckets = (1, 2, 4, 8)
    with _active():
        run = _run(True, True)
        shim = _shim(run)
        for bs in buckets:
            layout = _DummyForwardBatchFields.default(
                bs * BLOCK,
                bs,
                False,
                BLOCK,
                device="cpu",
                slot=run.owner.pad_row,
                out_cache_loc_dtype=torch.int64,
            )
            fb = SimpleNamespace(
                forward_mode=_mode("verify"),
                input_ids=layout.input_ids,
                positions=layout.positions,
                req_pool_indices=layout.req_pool_indices,
                ragged_verify_layout=None,
                spec_info=SimpleNamespace(draft_token_num=BLOCK),
                tpu_engram_local_ids=None,
                tpu_engram_staged=None,
            )
            staged = _shim_forward(shim, fb)
            assert isinstance(staged, tuple) and _view_inputs(staged) == []
        (program,) = _FakeDirect.instances
        warmed = dict(program.cache)
        assert sorted(_tokens(k) for k in warmed) == [b * BLOCK for b in buckets]
        assert set(warmed.values()) == {"warmup"}

        _FakeDirect.phase = "serving"
        rng = random.Random(11)
        reqs = [_Req([rng.randint(0, 6) for _ in range(5)], s) for s in range(8)]
        for r in reqs:
            run.extend([r], [0], [len(r)], pad_t=8, pad_b=1)
        joint = _run(True, False)
        for r in reqs:
            twin = _Req(r.origin_input_ids, r.kv.req_pool_idx)
            joint.extend([twin], [0], [len(twin)], pad_t=8, pad_b=1)
        before = len(program.calls)
        with patch.object(engram_device_history, "_serving_frozen", lambda: True):
            for _ in range(200):
                live = rng.sample(reqs, rng.randint(1, 8))
                blocks = [[rng.randint(0, 6) for _ in range(BLOCK)] for _ in live]
                fb = _verify_batch(live, blocks, _bucket(len(live)))
                fb.tpu_engram_local_ids = fb.tpu_engram_staged = None
                staged = _shim_forward(shim, fb)
                assert _view_inputs(staged) == []
                want = joint.owner.stage(fb.input_ids, fb)
                assert all(torch.equal(a, b) for a, b in zip(staged, want, strict=True))
        assert program.cache == warmed
        assert len(program.calls) - before == 200


# ---------------------------------------------------------------------------
# Engagement, default off.
# ---------------------------------------------------------------------------


def test_engagement_line(caplog):
    with (
        _active(),
        caplog.at_level(logging.INFO, logger=engram_device_history.__name__),
    ):
        run = _run(True, True)
        reqs = _two_reqs(run)
        for _ in range(3):
            fb = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], 2)
            run.owner.stage(fb.input_ids, fb)
    lines = [
        r.getMessage()
        for r in caplog.records
        if "site=engram_stage_compiled" in r.getMessage()
    ]
    assert len(lines) == 1
    assert lines[0].startswith(
        "[dsv41] site=engram_stage_compiled rows=8 used=True outputs=layers signature="
    )


def test_default_off_and_needs_stage_compiled(caplog):
    """Unset, the program is the joint one (its line unchanged); set without
    STAGE_COMPILED, no program exists at all."""
    assert not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_LAYER_OUTPUTS.get()
    with (
        _active(),
        caplog.at_level(logging.INFO, logger=engram_device_history.__name__),
    ):
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED.override(True):
            run = _Run()
        assert not run.owner._verify_program.layer_outputs
        reqs = _two_reqs(run)
        fb = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], 2)
        assert len(_view_inputs(run.owner.stage(fb.input_ids, fb))) == 2
        assert run.owner._verify_program.fn.__name__ == "verify_stage_hash_ids"
        off = _run(False, True)
        assert off.owner._verify_program is None
    lines = [
        r.getMessage()
        for r in caplog.records
        if "engram_stage_compiled" in r.getMessage()
    ]
    assert lines and all("outputs=" not in m for m in lines)


def test_program_cached_per_output_form():
    op = object()
    make = engram_device_history._verify_stage_program
    assert make(op, ("tpu", 0), True) is make(op, ("tpu", 0), True)
    assert make(op, ("tpu", 0), True) is not make(op, ("tpu", 0), False)
    assert make(op, ("tpu", 0), True).layer_outputs


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
