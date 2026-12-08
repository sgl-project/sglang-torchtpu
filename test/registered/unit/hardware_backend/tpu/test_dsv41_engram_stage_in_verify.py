"""SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY: a TARGET_VERIFY's Engram stage (the
compiled stage program of SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED) is traced into
the verify forward's own program: the forward shim carries the stage inputs on
the attention metadata (_forward_device_history -> _carrying_engram), and the
DSV4.1 backend's bind_forward_metadata hashes them inside the trace.

Through the public entry (the forward shim, with the verify forward replaced by
a direct_compile stand-in that keys by bucket, checks the traced input
structure on every call and traces on fresh buffers): the staged ids and the
history after every op are bit-identical to today's separate stage program; one
launch fewer per verify; one verify specialization per bucket, all from the
warmup's dummy verifies, none while serving; decode / extend / declined
processes keep the separate stage; a verify that breaks the static choice
raises. Runs the device ops on JAX's CPU backend."""

import contextlib
import logging
import random
from types import SimpleNamespace
from unittest.mock import patch

import jax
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
    _want,
)
from test_dsv41_engram_stage_compiled import (
    _HASH,
    BLOCK,
    _bucket,
    _compiled_ops_active,
    _FakeDirect,
    _marked_cpu_ops,
    _OpLog,
    _script,
    _shim,
    _two_reqs,
    _verify_batch,
)

from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import engram_device_history, engram_host
from sglang_tpu.models.deepseek_v41.attention_backend import (
    DSV41TPUAttnBackend,
    DSV41TPUForwardMetadata,
)

# Nightly only: ~97 s in the single-chip phase, too slow for the 45-minute
# TPU PR gate (execution budget) on this branch.
register_tpu_ci(
    est_time=120,
    suite="nightly-tpu-4-v7",
    nightly=True,
)


@pytest.fixture(autouse=True)
def _fresh_programs():
    engram_device_history._verify_stage_program.cache_clear()
    engram_device_history._STAGE_COMPILED_LOGGED.clear()
    engram_device_history._IN_VERIFY_LOGGED.clear()
    engram_device_history._IN_VERIFY_VIEWS_LOGGED.clear()
    # No runtime context here: the mixed-verify config reads as off (its own
    # test turns it on).
    with patch.object(engram_device_history, "_mixed_verify_configured", lambda: False):
        yield
    engram_device_history._verify_stage_program.cache_clear()


def _run(in_verify, *, layer_outputs=False, **kw):
    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED.override(True),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_LAYER_OUTPUTS.override(layer_outputs),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY.override(in_verify),
    ):
        return _Run(**kw)


# ---------------------------------------------------------------------------
# The verify forward: direct_compile stand-in + the backend's binding.
# ---------------------------------------------------------------------------


class _FakeVerifyForward:
    """The decoder policy's compiled verify forward (direct_compile over
    trace_forward), on CPU. Key: (mode, batch, tokens), as DSV4.1's. The first
    call of a key "traces" and records the input treedef; every call asserts
    the same treedef (direct_compile fetches each leaf by its traced key path)
    and, once frozen, a new key raises (fail_on_recompile). The trace runs on
    an unflattened copy whose leaves are fresh buffers (an executable's inputs),
    binds the metadata through the backend, and returns the staged words the
    Engram layers read (engram_host.staged_inputs), as fresh outputs."""

    def __init__(self):
        self.cache: dict = {}
        self.calls: list = []
        self.phase = "warmup"
        self.frozen = False
        self.carried: list = []

    def __call__(self, metadata, input_ids, positions, fb):
        mode = "verify" if fb.forward_mode.is_target_verify() else "other"
        key = (mode, int(fb.req_pool_indices.shape[0]), int(input_ids.shape[0]))
        path_leaves, treedef = jax.tree_util.tree_flatten_with_path(metadata)
        entry = self.cache.get(key)
        if entry is None:
            if self.frozen:
                raise RuntimeError(f"fail_on_recompile: new verify key {key}")
            self.cache[key] = (treedef, self.phase)
        else:
            assert entry[0] == treedef, (key, entry[0], treedef)
        self.calls.append(key)
        self.carried.append(metadata.engram[1])
        with _harness_region():
            # A launch reads each traced leaf off the live call by its key path
            # (direct_compile._leaf_getter: attribute / item reads).
            leaves = []
            for path, leaf in path_leaves:
                if isinstance(leaf, torch.Tensor):
                    got = _get_path(metadata, path)
                    assert got is leaf, jax.tree_util.keystr(path)
                    leaf = leaf.clone()
                leaves.append(leaf)
            traced = jax.tree_util.tree_unflatten(treedef, leaves)
        backend = _CTX["backend"]
        _FakeDirect.inside = True
        try:
            with backend.bind_forward_metadata(traced, fb.forward_mode):
                assert backend.forward_metadata is traced
                _, staged = engram_host.staged_inputs(None)
                with _harness_region():
                    out = tuple(t.clone() for t in staged)
            assert backend.forward_metadata is metadata
        finally:
            _FakeDirect.inside = False
        return out


_CTX: dict = {"harness": False}


def _get_path(value, path):
    """direct_compile._get_path (not importable without torch_tpu): how a launch
    resolves each traced leaf on the live call."""
    for key in path:
        if isinstance(key, jax.tree_util.SequenceKey):
            value = value[key.idx]
        elif isinstance(key, jax.tree_util.DictKey):
            value = value[key.key]
        elif isinstance(key, jax.tree_util.GetAttrKey):
            value = getattr(value, key.name)
        else:
            raise TypeError(type(key).__name__)
    return value


@contextlib.contextmanager
def _harness_region():
    """The stand-ins' own tensor work (metadata leaves, the executable's fresh
    input and output copies): left out of the op census."""
    _CTX["harness"] = True
    try:
        yield
    finally:
        _CTX["harness"] = False


class _CensusLog(_OpLog):
    """_OpLog that drops the stand-ins' own work."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if _CTX["harness"]:
            return func(*args, **(kwargs or {}))
        return super().__torch_dispatch__(func, types, args, kwargs)


def _metadata(num_tokens, bs):
    """A fresh DSV41TPUForwardMetadata (init_forward_metadata's), small leaves."""
    i32 = dict(dtype=torch.int32)
    return DSV41TPUForwardMetadata(
        positions=torch.zeros(num_tokens, **i32),
        query_start_loc=torch.zeros(bs + 1, **i32),
        token_rows=torch.zeros(num_tokens, **i32),
        token_req_pool=torch.zeros(num_tokens, **i32),
        valid=torch.ones(num_tokens, dtype=torch.bool),
        compress_valid=torch.ones(num_tokens, dtype=torch.bool),
        out_cache_loc=torch.zeros(num_tokens, **i32),
        full_pages=torch.zeros((bs, 1), **i32),
        swa_pages=torch.zeros((bs, 4), **i32),
        swa_minimum=torch.zeros(bs, **i32),
        low_ratio={},
    )


class _Harness:
    """A forward shim (the public entry warmup and serving take) over one run,
    with the DSV4.1 backend in the forward context and the verify forward
    stand-in, wrapped by _carrying_engram as the policy installs it."""

    def __init__(self, run):
        from sglang_tpu.models.deepseek_v41.compile_policy import _carrying_engram

        self.run = run
        self.shim = _shim(run)
        self.backend = object.__new__(DSV41TPUAttnBackend)
        self.backend.forward_metadata = None
        self.forward = _FakeVerifyForward()
        self.call = _carrying_engram(
            lambda ids, pos, fb: self.forward(
                self.backend.forward_metadata, ids, pos, fb
            )
        )

    def __call__(self, fb):
        from sglang_tpu.compilation.compiled_forward_shim import CompiledForwardShim

        def orig_shim(s, fn, ids, pos, fbatch, *a, **kw):
            return fn(ids, pos, fbatch)

        fb.tpu_engram_local_ids = fb.tpu_engram_staged = None
        num_tokens = int(fb.input_ids.shape[0])
        with _harness_region():
            self.backend.forward_metadata = _metadata(
                num_tokens, int(fb.req_pool_indices.shape[0])
            )
        _CTX["backend"] = self.backend
        with (
            patch.object(CompiledForwardShim, "_forward", orig_shim),
            forward_context(ForwardContext(attn_backend=self.backend)),
        ):
            out = self.shim._forward(self.call, fb.input_ids, fb.positions, fb)
        assert fb.tpu_engram_staged is None  # the shim restores the batch
        return out


def _launches(harness):
    """Compiled launches so far: separate stage programs + verify forwards."""
    stage = sum(len(p.calls) for p in _FakeDirect.instances)
    return stage + len(harness.forward.calls)


def _check_ids(staged, reqs, blocks):
    want = _want(
        [
            _Req(r.full_untruncated_fill_ids + list(b), None)
            for r, b in zip(reqs, blocks)
        ],
        [len(r) for r in reqs],
        [BLOCK] * len(reqs),
    )
    assert len(staged) == 2
    for layer in (0, 1):
        got = staged[layer].view(-1, NUM_COLS).to(torch.int64)
        for k in range(len(reqs)):
            rows = slice(k * BLOCK, (k + 1) * BLOCK)
            assert torch.equal(got[rows], want[rows, layer])


# ---------------------------------------------------------------------------
# Randomized differential through the shim: separate stage program vs in-verify.
# ---------------------------------------------------------------------------


def _replay(harness, script):
    """Replay ``script`` (no ragged verifies); verifies run through the shim and
    the verify forward, then commit. Returns (op, staged, history) per op and
    the launches each verify took."""
    run = harness.run
    reqs: dict[int, _Req] = {}
    trace, per_verify = [], []
    for step in script:
        op = step[0]
        staged = ()
        if op == "admit":
            _, slot, tokens = step
            reqs[slot] = req = _Req(tokens, slot)
            n = len(tokens)
            staged = run.extend([req], [0], [n], pad_t=_bucket(n, 8), pad_b=1)
        elif op == "finish":
            reqs.pop(step[1])
            run.live.pop(step[1], None)
        elif op == "extend":
            _, slot, tokens = step
            req = reqs[slot]
            start = len(req)
            req.output_ids += tokens
            staged = run.extend(
                [req], [start], [len(tokens)], pad_t=_bucket(len(tokens), 8), pad_b=1
            )
        elif op == "decode":
            _, slots, tokens, _ = step
            run.decode([reqs[s] for s in slots], tokens, pad_b=_bucket(len(slots)))
        elif op == "verify":
            _, slots, blocks, accepted, pad_b, _ragged = step
            batch = [reqs[s] for s in slots]
            before = run.owner.history.clone()
            launches = _launches(harness)
            staged = harness(_verify_batch(batch, blocks, pad_b))
            per_verify.append(_launches(harness) - launches)
            _check_ids(staged, batch, blocks)
            assert torch.equal(run.owner.history, before)  # a verify commits nothing
            run.commit(batch, blocks, accepted, pad_b=pad_b)
        else:
            fb = SimpleNamespace(forward_mode=_mode("idle"))
            staged = run.owner.stage(torch.zeros(step[1], dtype=torch.int64), fb)
        run.check_history()
        trace.append((op, tuple(t.clone() for t in staged), run.owner.history.clone()))
    return trace, per_verify


def _no_ragged(script):
    return [s[:5] + (False,) if s[0] == "verify" else s for s in script]


def _assert_same(trace_off, trace_on):
    assert len(trace_off) == len(trace_on)
    for i, ((op, s_off, h_off), (op_on, s_on, h_on)) in enumerate(
        zip(trace_off, trace_on, strict=True)
    ):
        assert op == op_on
        assert len(s_off) == len(s_on), (i, op)
        for a, b in zip(s_off, s_on, strict=True):
            assert a.dtype == b.dtype == torch.int32, (i, op)
            assert a.shape == b.shape and torch.equal(a, b), (i, op)
        assert torch.equal(h_off, h_on), (i, op)


@pytest.mark.parametrize("layer_outputs", [False, True])
@pytest.mark.parametrize("seed", range(8))
def test_randomized_differential_vs_the_separate_stage_program(seed, layer_outputs):
    """8 seeds x 24 random ops (admit, extend, decode, verify + commit, finish,
    idle, bucket changes), STAGE_LAYER_OUTPUTS off and on: every staged id and
    the history after every op are bit-identical to today's separate compiled
    stage; the separate stage runs once per verify off and never on, so each
    verify takes 2 launches off and 1 on."""
    script = _no_ragged(_script(seed))
    with _compiled_ops_active():
        off = _Harness(_run(False, layer_outputs=layer_outputs))
        trace_off, launches_off = _replay(off, script)
        _FakeDirect.instances = []
        on = _Harness(_run(True, layer_outputs=layer_outputs))
        trace_on, launches_on = _replay(on, script)
        assert _FakeDirect.instances == []  # no separate stage program built
    _assert_same(trace_off, trace_on)
    assert launches_off == [2] * len(launches_off)
    assert launches_on == [1] * len(launches_on)
    assert len(off.forward.calls) == len(on.forward.calls) == len(launches_on)


@pytest.mark.parametrize("fused_casts", [False, True])
@pytest.mark.parametrize("async_upload", [False, True])
def test_differential_with_the_other_engram_flags(fused_casts, async_upload):
    """Same differential with ENGRAM_FUSED_CASTS and ENGRAM_ASYNC_UPLOAD on either
    side (decode and extend keep their stage either way)."""
    script = _no_ragged(_script(202, steps=30))
    flags = dict(fused_casts=fused_casts, async_upload=async_upload)
    with _compiled_ops_active():
        trace_off, _ = _replay(_Harness(_run(False, **flags)), script)
        trace_on, launches = _replay(_Harness(_run(True, **flags)), script)
    _assert_same(trace_off, trace_on)
    assert launches and set(launches) == {1}


def test_verify_reads_the_history_before_its_commit():
    """The in-verify stage carries the history the separate stage would read
    (the one before this verify's commit); the commit after the forward makes a
    new history and leaves the carried one untouched (no in-place write, no
    donation), so the forward and the commit keep their order."""
    with _compiled_ops_active():
        harness = _Harness(_run(True))
        run = harness.run
        reqs = _two_reqs(run)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        for accepted in ([2, 4], [0, 1]):
            before = run.owner.history
            snapshot = before.clone()
            harness(_verify_batch(reqs, blocks, 2))
            carried = harness.forward.carried[-1]
            assert isinstance(carried, engram_device_history.VerifyStageInputs)
            assert carried.history is before
            run.commit(reqs, blocks, accepted, pad_b=2)
            assert run.owner.history is not before
            assert torch.equal(before, snapshot)
            run.check_history()


# ---------------------------------------------------------------------------
# Launch and compile census through the shim.
# ---------------------------------------------------------------------------


def _verify_ops(in_verify):
    """(aten ops of one steady verify with their region, regions of the hash op,
    launches) through the shim; the hash op's own CPU ops are excluded."""
    with patch.object(
        engram_device_history,
        "_cpu_ops",
        _marked_cpu_ops(engram_device_history._cpu_ops),
    ):
        harness = _Harness(_run(in_verify))
    reqs = _two_reqs(harness.run)
    blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
    harness(_verify_batch(reqs, blocks, 2))  # warm constants and the signature
    fb = _verify_batch(reqs, blocks, 2)
    _HASH["calls"] = []
    launches = _launches(harness)
    log = _CensusLog()
    with log:
        staged = harness(fb)
    ops = [(name, where) for name, where in log.ops if where != "hash"]
    return ops, list(_HASH["calls"]), _launches(harness) - launches, staged


def test_launch_census_one_launch_fewer_per_verify():
    """Off (separate stage): the stage program, then the verify forward. On: the
    verify forward only, with the hash op called inside it; the eager op stream
    outside the programs loses the stage's unbind and gains nothing."""
    with _compiled_ops_active():
        ops_off, hash_off, launches_off, staged_off = _verify_ops(False)
        _FakeDirect.instances = []
        ops_on, hash_on, launches_on, staged_on = _verify_ops(True)
        assert _FakeDirect.instances == []
    assert (launches_off, launches_on) == (2, 1)
    assert hash_off == hash_on == ["program"]
    for a, b in zip(staged_off, staged_on, strict=True):
        assert torch.equal(a, b)
    eager_off = [name for name, where in ops_off if where == "eager"]
    eager_on = [name for name, where in ops_on if where == "eager"]
    assert eager_off == ["unbind"]
    assert eager_on == []
    # Inside the verify program on: the stage's casts (as the separate program
    # ran them), then the forward's own work.
    inside_on = [name for name, where in ops_on if where == "program"]
    assert inside_on[:4] == ["_to_copy", "clamp_max", "_to_copy", "_to_copy"]


def test_warmup_census_one_verify_specialization_per_bucket():
    """Startup: the TARGET_VERIFY warmup's dummy batches (the decoder policy's
    own layout) through the shim at every bucket trace one verify forward per
    bucket and build no separate stage program. Then frozen, 200 random serving
    verifies at every bucket hit only those keys, with the traced input
    structure, one launch each, ids equal hash_on_host."""
    from sglang_tpu.compilation.decoder_compile_policy import (
        _DummyForwardBatchFields,
    )

    buckets = (1, 2, 4, 8)
    with _compiled_ops_active():
        harness = _Harness(_run(True))
        run = harness.run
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
            harness(
                SimpleNamespace(
                    forward_mode=_mode("verify"),
                    input_ids=layout.input_ids,
                    positions=layout.positions,
                    req_pool_indices=layout.req_pool_indices,
                    ragged_verify_layout=None,
                    spec_info=SimpleNamespace(draft_token_num=BLOCK),
                )
            )
        warmed = dict(harness.forward.cache)
        assert sorted(warmed) == [("verify", b, b * BLOCK) for b in buckets]
        assert {phase for _, phase in warmed.values()} == {"warmup"}

        harness.forward.phase = "serving"
        harness.forward.frozen = True
        rng = random.Random(11)
        reqs = [_Req([rng.randint(0, 6) for _ in range(5)], s) for s in range(8)]
        for r in reqs:
            run.extend([r], [0], [len(r)], pad_t=8, pad_b=1)
        before = _launches(harness)
        with patch.object(engram_device_history, "_serving_frozen", lambda: True):
            for _ in range(200):
                live = rng.sample(reqs, rng.randint(1, 8))
                blocks = [[rng.randint(0, 6) for _ in range(BLOCK)] for _ in live]
                staged = harness(_verify_batch(live, blocks, _bucket(len(live))))
                _check_ids(staged, live, blocks)
        assert harness.forward.cache == warmed  # 0 new verify specializations
        assert _launches(harness) - before == 200
        assert _FakeDirect.instances == []


def test_view_source_keeps_the_structure_and_the_launch_count(caplog):
    """With SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS a 1-D view among the metadata
    leaves would be lifted into packed_bases (another structure under the same
    key). The carried stage inputs are opaque to lift_views: a view source is
    carried as is (no eager copy), with the warmed verify's structure, one
    launch, no eager op outside the programs, the same ids, and one WARNING
    for the view form the warmup did not have."""
    with (
        _compiled_ops_active(),
        tpu_envs.SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS.override(True),
        caplog.at_level(logging.INFO, logger=engram_device_history.__name__),
    ):
        harness = _Harness(_run(True))
        reqs = _two_reqs(harness.run)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        want = harness(_verify_batch(reqs, blocks, 2))  # warmup: own buffers
        with patch.object(engram_device_history, "_serving_frozen", lambda: True):
            fb = _verify_batch(reqs, blocks, 2)
            fb.input_ids = torch.cat([fb.input_ids, fb.input_ids])[:8]
            assert fb.input_ids._base is not None and fb.input_ids._base.dim() == 1
            launches = _launches(harness)
            log = _CensusLog()
            with log:
                got = harness(fb)  # the stand-in asserts the warmed treedef
            assert _launches(harness) - launches == 1
            assert [n for n, where in log.ops if where == "eager"] == []
            harness(fb)
        carried = harness.forward.carried[-1]
        assert carried.input_ids is fb.input_ids
        assert len(harness.forward.cache) == 1
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    warn = [r for r in caplog.records if "source views" in r.getMessage()]
    assert len(warn) == 1 and warn[0].levelno == logging.WARNING


# ---------------------------------------------------------------------------
# Static fallbacks, contract violations, engagement, default off.
# ---------------------------------------------------------------------------


def _staged_words_form(harness):
    carried = harness.forward.carried[-1]
    return isinstance(carried, tuple) and all(
        isinstance(t, torch.Tensor) for t in carried
    )


def test_without_direct_compile_the_separate_stage_serves(caplog):
    """No direct_compile (off TPU, compile off, another tracer): in-verify
    declines for the process (why=no_direct_compile) and stage() serves, the
    same ids."""
    with caplog.at_level(logging.INFO, logger=engram_device_history.__name__):
        harness = _Harness(_run(True))
        reqs = _two_reqs(harness.run)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        got = harness(_verify_batch(reqs, blocks, 2))
        assert _staged_words_form(harness)
    _check_ids(got, reqs, blocks)
    assert harness.run.owner._in_verify_why == "no_direct_compile"
    assert any(
        "site=engram_stage_in_verify used=False why=no_direct_compile bucket=8"
        in r.getMessage()
        for r in caplog.records
    )


def test_ragged_verify_mode_keeps_the_separate_stage(caplog, monkeypatch):
    """A ragged verify mode configured (SGLANG_RAGGED_VERIFY_MODE != static):
    declined for the whole process, read once; the separate compiled stage
    serves every verify (2 launches)."""
    monkeypatch.setenv("SGLANG_RAGGED_VERIFY_MODE", "cap-accept")
    with (
        _compiled_ops_active(),
        caplog.at_level(logging.INFO, logger=engram_device_history.__name__),
    ):
        harness = _Harness(_run(True))
        reqs = _two_reqs(harness.run)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        launches = _launches(harness)
        got = harness(_verify_batch(reqs, blocks, 2))
        assert _launches(harness) - launches == 2
        assert _staged_words_form(harness)
    _check_ids(got, reqs, blocks)
    assert harness.run.owner._in_verify_why == "ragged_verify_mode"
    assert any("why=ragged_verify_mode" in r.getMessage() for r in caplog.records)


def test_decode_extend_and_empty_keep_stage(caplog):
    """Decided by mode and bucket: a decode through the shim and an empty verify
    keep stage(), logged once per bucket."""
    with (
        _compiled_ops_active(),
        caplog.at_level(logging.INFO, logger=engram_device_history.__name__),
    ):
        harness = _Harness(_run(True))
        run = harness.run
        reqs = _two_reqs(run)
        owner = run.owner
        for _ in range(2):
            fb = SimpleNamespace(
                forward_mode=_mode("decode"),
                input_ids=torch.tensor([6, 5]),
                positions=torch.tensor([len(r) for r in reqs]),
                out_cache_loc=torch.tensor([1, 2]),
                req_pool_indices=torch.tensor([r.kv.req_pool_idx for r in reqs]),
            )
            assert owner.stage_in_verify(fb.input_ids, fb) is None
        empty = SimpleNamespace(
            forward_mode=_mode("verify"),
            input_ids=torch.zeros(0, dtype=torch.int64),
            positions=torch.zeros(0, dtype=torch.int64),
            req_pool_indices=torch.zeros(0, dtype=torch.int64),
            ragged_verify_layout=None,
            spec_info=SimpleNamespace(draft_token_num=BLOCK),
        )
        assert owner.stage_in_verify(empty.input_ids, empty) is None
    msgs = [r.getMessage() for r in caplog.records]
    assert sum("used=False why=mode_other bucket=2" in m for m in msgs) == 1
    assert sum("used=False why=empty bucket=0" in m for m in msgs) == 1


def test_mixed_verify_server_declines_for_the_process(caplog):
    """A mixed prefill + verify server (enable_mixed_chunk + spec + DP): declined
    for the whole process, read once; the separate compiled stage serves."""
    with (
        _compiled_ops_active(),
        patch.object(engram_device_history, "_mixed_verify_configured", lambda: True),
        caplog.at_level(logging.INFO, logger=engram_device_history.__name__),
    ):
        harness = _Harness(_run(True))
        reqs = _two_reqs(harness.run)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        launches = _launches(harness)
        got = harness(_verify_batch(reqs, blocks, 2))
        assert _launches(harness) - launches == 2
        assert _staged_words_form(harness)
    _check_ids(got, reqs, blocks)
    assert harness.run.owner._in_verify_why == "mixed_verify"
    assert any(
        "why=mixed_verify bucket=8 bs=2" in r.getMessage() for r in caplog.records
    )


def test_unreachable_contract_asserts():
    """The per-call checks left once engaged are asserts the static decision
    makes unreachable on a served verify (ragged / mixed attributes come only
    from configs that decline; sources are the forward's own device inputs):
    here forced, they fire."""
    with _compiled_ops_active():
        harness = _Harness(_run(True))
        owner = harness.run.owner
        reqs = _two_reqs(harness.run)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        harness(_verify_batch(reqs, blocks, 2))
        for attr in ("ragged_verify_layout", "mixed_verify", "mixed_host_rows"):
            fb = _verify_batch(reqs, blocks, 2)
            setattr(fb, attr, object())
            with pytest.raises(AssertionError, match="ragged or mixed"):
                owner.stage_in_verify(fb.input_ids, fb)
        owner.device = "tpu:0"
        fb = _verify_batch(reqs, blocks, 2)
        with pytest.raises(AssertionError, match="off tpu:0"):
            owner.stage_in_verify(fb.input_ids, fb)


def test_signature_over_every_leaf_captured_at_warmup():
    """The bucket signature covers all ten carried leaves (tables, history,
    sources, starts, lens: shape and dtype); it is captured before the freeze
    only, after a successful build (a failing _verify_runs registers nothing);
    a served verify whose leaves differ trips the (unreachable) assert, and a
    bucket first met after the freeze is not captured."""
    with _compiled_ops_active():
        harness = _Harness(_run(True))
        owner = harness.run.owner
        reqs = _two_reqs(harness.run)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        fb = _verify_batch(reqs, blocks, 2)
        with (
            patch.object(owner, "_verify_runs", side_effect=RuntimeError("runs")),
            pytest.raises(RuntimeError, match="runs"),
        ):
            owner.stage_in_verify(fb.input_ids, fb)
        assert owner._in_verify_signatures == {}
        harness(_verify_batch(reqs, blocks, 2))
        ((bucket, (signature, views)),) = owner._in_verify_signatures.items()
        assert bucket == (2, 8) and views == (False, False, False)
        assert len(signature) == 10
        assert signature[8:] == (((2,), torch.int32), ((2,), torch.int32))
        assert signature[4] == (tuple(owner.history.shape), torch.int32)
        with patch.object(engram_device_history, "_serving_frozen", lambda: True):
            for mutate in (
                lambda f: setattr(f, "positions", f.positions.to(torch.int32)),
                lambda f: setattr(f, "req_pool_indices", f.req_pool_indices.int()),
            ):
                g = _verify_batch(reqs, blocks, 2)
                mutate(g)
                with pytest.raises(AssertionError, match="was traced with"):
                    owner.stage_in_verify(g.input_ids, g)
            with patch.object(
                owner, "_verify_runs", lambda fb, n: (torch.zeros(2), torch.zeros(2))
            ):
                g = _verify_batch(reqs, blocks, 2)
                with pytest.raises(AssertionError, match="was traced with"):
                    owner.stage_in_verify(g.input_ids, g)
            harness(_verify_batch(reqs, blocks, 4))  # first met frozen
        assert set(owner._in_verify_signatures) == {(2, 8)}


def test_needs_stage_compiled():
    """IN_VERIFY traces the compiled stage's function: without
    ENGRAM_STAGE_COMPILED the owner refuses to build."""
    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED.override(False),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY.override(True),
        pytest.raises(ValueError, match="needs SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED"),
    ):
        _Run()


def test_engagement_line_once_per_bucket(caplog):
    with (
        _compiled_ops_active(),
        caplog.at_level(logging.INFO, logger=engram_device_history.__name__),
    ):
        harness = _Harness(_run(True))
        reqs = _two_reqs(harness.run)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        for pad_b in (2, 2, 4, 2, 4):
            harness(_verify_batch(reqs, blocks, pad_b))
    lines = [
        r.getMessage()
        for r in caplog.records
        if "site=engram_stage_in_verify" in r.getMessage()
    ]
    assert lines == [
        "[dsv41] site=engram_stage_in_verify used=True bucket=8 bs=2",
        "[dsv41] site=engram_stage_in_verify used=True bucket=16 bs=4",
    ]


def test_default_off_is_inert(caplog):
    """Unset: stage_in_verify returns at once, the shim carries the staged words
    as before (through the separate compiled stage), nothing logs."""
    with (
        _compiled_ops_active(),
        caplog.at_level(logging.INFO, logger=engram_device_history.__name__),
    ):
        harness = _Harness(_run(False))
        owner = harness.run.owner
        assert owner._stage_in_verify is False
        reqs = _two_reqs(harness.run)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        fb = _verify_batch(reqs, blocks, 2)
        with patch.object(owner, "_verify_runs", pytest.fail):
            assert owner.stage_in_verify(fb.input_ids, fb) is None
        harness(fb)
        assert _staged_words_form(harness)
        assert owner._in_verify_why is None
    assert not any("engram_stage_in_verify" in r.getMessage() for r in caplog.records)


def test_binding_expands_and_restores():
    """The backend's bind_forward_metadata installs the metadata, swaps carried
    stage inputs for their words while bound, and restores both; metadata
    without carried stage inputs (no Engram, staged words) passes through."""
    backend = object.__new__(DSV41TPUAttnBackend)
    backend.forward_metadata = outer = object()
    with _compiled_ops_active():
        run = _run(True)
        reqs = _two_reqs(run)
        fb = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], 2)
        inputs = run.owner.stage_in_verify(fb.input_ids, fb)
    md = _metadata(8, 2)
    ids = torch.zeros(8, dtype=torch.int32)
    md.engram = (ids, inputs)
    with backend.bind_forward_metadata(md, None):
        assert backend.forward_metadata is md
        local, words = md.engram
        assert local is ids and len(words) == 2
        assert all(torch.equal(a, b) for a, b in zip(words, inputs.words()))
    assert backend.forward_metadata is outer and md.engram[1] is inputs
    for engram in (None, (ids, (torch.zeros(4), torch.ones(4)))):
        md.engram = engram
        with backend.bind_forward_metadata(md, None):
            assert md.engram is engram
        assert md.engram is engram


def test_stage_inputs_pytree_keys_and_aux():
    """VerifyStageInputs flattens to its ten tensors keyed by name (GetAttr
    keys, as direct_compile requires), with the program as aux data whose repr
    is rank- and run-independent."""
    with _compiled_ops_active():
        run = _run(True)
        reqs = _two_reqs(run)
        fb = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], 2)
        inputs = run.owner.stage_in_verify(fb.input_ids, fb)
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(inputs)
    names = [p[0].name for p, _ in path_leaves]
    assert names == list(engram_device_history.VerifyStageInputs.FIELDS)
    assert "_VerifyStageProgram(local)" in str(treedef)
    assert "0x" not in str(treedef)
    rebuilt = jax.tree_util.tree_unflatten(treedef, [leaf for _, leaf in path_leaves])
    assert rebuilt.program is inputs.program


def test_program_identity_follows_the_op_name():
    """Aux equality: programs over the same named hash op (TPU) compare and hash
    equal whatever their device or layer_outputs, and repr prints the name only;
    the CPU stand-ins (no name) are equal only to themselves."""
    named = SimpleNamespace(name="sglang_tpu_pallas::dsv41_engram_dh_verify_x")
    other = SimpleNamespace(name="sglang_tpu_pallas::dsv41_engram_dh_verify_y")
    make = engram_device_history._VerifyStageProgram
    a, b = make(named, False), make(named, True)
    assert a == b and hash(a) == hash(b) and repr(a) == repr(b)
    assert repr(a) == f"_VerifyStageProgram({named.name})"
    assert a != make(other)
    local = object()
    c, d = make(local), make(local)
    assert c == c and c != d


def test_carrying_drops_the_stage_inputs_after_the_launch():
    """_carrying_engram clears carried stage inputs once the call returns (the
    pre-commit history is not kept on the metadata), raises included; a
    deferred warmup call keeps them for wait(); staged words stay as before."""
    from sglang_tpu.compilation.pending_call import PendingCall
    from sglang_tpu.models.deepseek_v41.compile_policy import _carrying_engram

    with _compiled_ops_active():
        run = _run(True)
        reqs = _two_reqs(run)
        fb = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], 2)
        inputs = run.owner.stage_in_verify(fb.input_ids, fb)
    backend = object.__new__(DSV41TPUAttnBackend)
    words = (torch.zeros(4), torch.ones(4))
    pending = PendingCall(lambda: None)

    def boom(*a):
        raise RuntimeError("launch")

    cases = (
        (inputs, lambda *a: "out", None),
        (inputs, lambda *a: pending, inputs),
        (words, lambda *a: "out", words),
    )
    with forward_context(ForwardContext(attn_backend=backend)):
        for staged, fn, kept in cases:
            backend.forward_metadata = _metadata(8, 2)
            fb.tpu_engram_local_ids, fb.tpu_engram_staged = "ids", staged
            _carrying_engram(fn)(fb.input_ids, fb.positions, fb)
            engram = backend.forward_metadata.engram
            if kept is None:
                assert engram is None
            elif kept is words:  # re-tupled, same tensors
                assert all(a is b for a, b in zip(engram[1], words, strict=True))
            else:
                assert engram[1] is kept
        backend.forward_metadata = _metadata(8, 2)
        fb.tpu_engram_staged = inputs
        with pytest.raises(RuntimeError, match="launch"):
            _carrying_engram(boom)(fb.input_ids, fb.positions, fb)
        assert backend.forward_metadata.engram is None


def test_log_dedup_includes_the_batch_bucket(caplog):
    with caplog.at_level(logging.INFO, logger=engram_device_history.__name__):
        for bs in (2, 2, 4):
            engram_device_history._log_in_verify(True, "", 8, bs)
    lines = [r.getMessage() for r in caplog.records]
    assert lines == [
        "[dsv41] site=engram_stage_in_verify used=True bucket=8 bs=2",
        "[dsv41] site=engram_stage_in_verify used=True bucket=8 bs=4",
    ]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
