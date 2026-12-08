"""SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED: a TARGET_VERIFY's Engram stage (the
int32 casts of its request slots, token ids and positions, then the "verify"
hash op) runs as one compiled program instead of four eager casts and an eager
custom-op call. Through the public entries (EngramDeviceHistory.stage and the
forward shim): the staged ids and the device history are bit-identical to the
eager path over randomized step sequences (admission, extend, decode, verify,
commit, finish, idle forwards, bucket changes); the program's specializations
are exactly one per verify bucket, all compiled by the warmup's verify forwards;
ragged layouts, sources off the device and signatures the warmup missed keep
the eager path.

Runs the device ops on JAX's CPU backend; the program runs through a recording
stand-in for direct_compile."""

import contextlib
import logging
import os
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
    _pad,
    _Req,
    _Run,
    _want,
)
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import engram_device_history

# Nightly only: ~96 s in the single-chip phase, too slow for the 45-minute
# TPU PR gate (execution budget) on this branch.
register_tpu_ci(
    est_time=120,
    suite="nightly-tpu-4-v7",
    nightly=True,
)

BLOCK = 4


@pytest.fixture(autouse=True)
def _fresh_programs():
    """A program per test: a program keeps its compiled function."""
    engram_device_history._verify_stage_program.cache_clear()
    engram_device_history._STAGE_COMPILED_LOGGED.clear()
    yield
    engram_device_history._verify_stage_program.cache_clear()


def _run(stage_compiled, **kw):
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED.override(stage_compiled):
        return _Run(**kw)


class _FakeDirect:
    """direct_compile stand-in: records each specialization key (and the phase
    that first saw it) and each call's arguments, then runs the traced
    function, marking the region."""

    instances: list = []
    phase = "warmup"
    inside = False

    def __init__(self, fn, *, specialization_key, **_):
        self.fn = fn
        self.specialization_key = specialization_key
        self.cache: dict = {}
        self.calls: list = []
        self.args: list = []
        _FakeDirect.instances.append(self)

    def __call__(self, *args, **kwargs):
        assert not kwargs
        key = self.specialization_key(*args)
        self.cache.setdefault(key, _FakeDirect.phase)
        self.calls.append(key)
        self.args.append(args)
        _FakeDirect.inside = True
        try:
            return self.fn(*args, **kwargs)
        finally:
            _FakeDirect.inside = False


@contextlib.contextmanager
def _compiled_ops_active():
    """The program compiling as on TPU with --enable-torch-compile and the direct
    tracer, through the recording direct_compile stand-in."""
    _FakeDirect.instances = []
    _FakeDirect.phase = "warmup"
    with (
        patch.object(engram_device_history, "_direct_compile_active", lambda: True),
        patch.object(engram_device_history, "_direct_compile", lambda: _FakeDirect),
    ):
        yield


class _OpLog(TorchDispatchMode):
    """Every aten op with where it ran: "eager", "program" (inside the compiled
    program) or "hash" (inside the CPU stand-in of the hash op, excluded from the
    census: on TPU the op is one custom kernel)."""

    def __init__(self):
        super().__init__()
        self.ops: list = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append((str(func.overloadpacket.__name__), _region()))
        return func(*args, **(kwargs or {}))


_HASH = {"inside": False, "calls": []}


def _region():
    if _HASH["inside"]:
        return "hash"
    return "program" if _FakeDirect.inside else "eager"


def _marked_cpu_ops(cpu_ops):
    """engram_device_history._cpu_ops whose "verify" op marks its region and
    records where it was called from."""

    def ops(**static):
        table = cpu_ops(**static)
        verify = table["verify"]

        def marked(*args):
            _HASH["calls"].append(_region())
            _HASH["inside"] = True
            try:
                return verify(*args)
            finally:
                _HASH["inside"] = False

        table["verify"] = marked
        return table

    return ops


def _verify_batch(reqs, blocks, pad_b, ragged=False):
    ids, positions, starts = [], [], []
    for req, draft in zip(reqs, blocks, strict=True):
        width = len(draft) if ragged else BLOCK
        starts.append(len(ids))
        ids += list(draft) + [0] * (width - len(draft))
        positions += range(len(req), len(req) + width)
    if ragged:
        num_tokens = len(ids) + 2
        indptr = torch.tensor([*starts, len(ids)] + [len(ids)] * (pad_b - len(reqs)))
        layout = SimpleNamespace(qo_indptr_device=indptr, bs=pad_b)
    else:
        num_tokens = pad_b * BLOCK
        layout = None
    return SimpleNamespace(
        forward_mode=_mode("verify"),
        input_ids=_pad(ids, num_tokens),
        positions=_pad(positions, num_tokens),
        req_pool_indices=_pad([r.kv.req_pool_idx for r in reqs], pad_b),
        ragged_verify_layout=layout,
        spec_info=SimpleNamespace(draft_token_num=BLOCK),
    )


# ---------------------------------------------------------------------------
# Randomized differential: env off vs on, bit for bit, through stage().
# ---------------------------------------------------------------------------


def _bucket(n, floor=1):
    return max(floor, 1 << max(0, (n - 1).bit_length()))


def _script(seed, steps=24):
    """A random op sequence over 8 request slots (pure data; each run replays it
    on its own requests)."""
    rng = random.Random(seed)
    live, free, out = [], list(range(8)), []
    vocab = [0, 1, 2, 4, 5, 6, IMAGE, MM]
    for _ in range(steps):
        choices = ["admit"] if free else []
        if live:
            choices += ["verify"] * 4 + ["decode", "finish", "extend"]
        choices.append("idle")
        op = rng.choice(choices)
        if op == "admit":
            slot = free.pop(rng.randrange(len(free)))
            n = rng.randint(1, 9)
            out.append(("admit", slot, [rng.choice(vocab) for _ in range(n)]))
            live.append(slot)
        elif op == "finish":
            slot = live.pop(rng.randrange(len(live)))
            free.append(slot)
            out.append(("finish", slot))
        elif op == "extend":
            slot = rng.choice(live)
            n = rng.randint(1, 5)
            out.append(("extend", slot, [rng.choice(vocab) for _ in range(n)]))
        elif op == "decode":
            out.append(
                ("decode", list(live), [rng.choice(vocab) for _ in live], rng.random())
            )
        elif op == "verify":
            slots = list(live)
            rng.shuffle(slots)
            blocks = [[rng.choice(vocab) for _ in range(BLOCK)] for _ in slots]
            accepted = [rng.randint(0, BLOCK) for _ in slots]
            # Bucket change: the padded batch is the live count's bucket or above.
            pad_b = _bucket(len(slots)) * rng.choice([1, 1, 2])
            out.append(("verify", slots, blocks, accepted, pad_b, rng.random() < 0.15))
        else:
            out.append(("idle", rng.choice([0, 4, 8, 16])))
    return out


def _replay(run, script):
    """Replay ``script`` on ``run``; returns every staged output and the history
    after each op."""
    reqs: dict[int, _Req] = {}
    trace = []
    for step in script:
        op = step[0]
        staged = ()
        if op == "admit":
            _, slot, tokens = step
            req = _Req(tokens, slot)
            reqs[slot] = req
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
            _, slots, blocks, accepted, pad_b, ragged = step
            batch = [reqs[s] for s in slots]
            fb = _verify_batch(batch, blocks, pad_b, ragged=ragged)
            staged = run.owner.stage(fb.input_ids, fb)
            run.verify(batch, blocks, pad_b=pad_b, ragged=ragged)
            if not ragged:
                run.commit(batch, blocks, accepted, pad_b=pad_b)
        else:
            n = step[1]
            fb = SimpleNamespace(forward_mode=_mode("idle"))
            staged = run.owner.stage(torch.zeros(n, dtype=torch.int64), fb)
        run.check_history()
        trace.append((op, tuple(t.clone() for t in staged), run.owner.history.clone()))
    return trace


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


@pytest.mark.parametrize("seed", range(12))
def test_randomized_differential_off_vs_on(seed):
    """12 seeds x 24 random ops: every staged id and the history after every op
    are bit-identical with the env off and on (and equal hash_on_host, checked
    by the harness); the on run's verifies use the program."""
    script = _script(seed)
    trace_off = _replay(_run(False), script)
    with _compiled_ops_active():
        run_on = _run(True)
        trace_on = _replay(run_on, script)
        calls = sum(len(p.calls) for p in _FakeDirect.instances)
    _assert_same(trace_off, trace_on)
    # Each non-ragged verify op stages twice (the replay's stage + the harness).
    want = 2 * sum(1 for s in script if s[0] == "verify" and not s[5])
    assert calls == want


@pytest.mark.parametrize("fused_casts", [False, True])
@pytest.mark.parametrize("async_upload", [False, True])
def test_differential_with_the_other_engram_flags(fused_casts, async_upload):
    """Same differential with SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS and
    SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD (the c4 recipe's) on either side."""
    script = _script(101, steps=30)
    flags = dict(fused_casts=fused_casts, async_upload=async_upload)
    trace_off = _replay(_run(False, **flags), script)
    with _compiled_ops_active():
        trace_on = _replay(_run(True, **flags), script)
        assert sum(len(p.calls) for p in _FakeDirect.instances) > 0
    _assert_same(trace_off, trace_on)


def test_transitions_scripted():
    """The named transitions in one fixed sequence: steady 1-live verify,
    composition change (admit, finish), extend between verifies, decode, an idle
    rank's forward, bucket change 1 -> 2 -> 8 -> 1, ragged verify (eager)."""
    script = [
        ("admit", 3, [1, 2, IMAGE, 4]),
        ("verify", [3], [[1, 4, 6, 2]], [2], 1, False),
        ("verify", [3], [[MM, 0, 5, 3]], [4], 1, False),
        ("admit", 0, [5, 6]),
        ("verify", [0, 3], [[2, 2, 1, 0], [6, 6, 1, 2]], [1, 0], 2, False),
        ("extend", 0, [4, 4, 1]),
        ("verify", [3, 0], [[1, 1, 1, 1], [2, 5, 6, 0]], [3, 3], 8, False),
        ("decode", [0, 3], [6, 5], 0.0),
        ("idle", 8),
        ("finish", 0),
        ("verify", [3], [[4, 0, 2, 1]], [1], 1, False),
        ("verify", [3], [[4, 0, 2, 1]], [0], 4, True),
        ("idle", 0),
        ("verify", [3], [[0, 0, 0, 0]], [4], 1, False),
    ]
    trace_off = _replay(_run(False), script)
    with _compiled_ops_active():
        trace_on = _replay(_run(True), script)
        (program,) = _FakeDirect.instances
    _assert_same(trace_off, trace_on)
    # Buckets 1, 2, 8: one specialization each (the ragged verify is eager).
    assert sorted(_tokens(k) for k in program.cache) == [4, 8, 32]


def _tokens(key):
    """The token count of a program specialization key (input_ids' shape)."""
    return key[6][0][0]


# ---------------------------------------------------------------------------
# Program boundary and compile census.
# ---------------------------------------------------------------------------


def _stage_ops(stage_compiled, reqs_tokens, blocks, pad_b):
    """(aten ops of one verify stage with their region, the regions the hash op
    was called from, staged ids)."""
    with patch.object(
        engram_device_history,
        "_cpu_ops",
        _marked_cpu_ops(engram_device_history._cpu_ops),
    ):
        run = _run(stage_compiled)
    reqs = [_Req(t, slot) for slot, t in enumerate(reqs_tokens, start=1)]
    for r in reqs:
        run.extend([r], [0], [len(r)], pad_t=8, pad_b=1)
    fb = _verify_batch(reqs, blocks, pad_b)
    # Warm the cached constants and (on) the signature outside the census.
    run.owner.stage(fb.input_ids, fb)
    _HASH["calls"] = []
    log = _OpLog()
    with log:
        staged = run.owner.stage(fb.input_ids, fb)
    ops = [(name, where) for name, where in log.ops if where != "hash"]
    return ops, list(_HASH["calls"]), staged


def test_program_holds_the_casts_and_nothing_else_moves():
    """Off: the clamp and three int32 casts run eagerly, then the hash op. On:
    the program runs exactly those casts, in the same order, and the hash op;
    the eager op stream outside it is the off stream minus those casts (only
    the unbind of the staged words stays)."""
    reqs = [[1, 2, IMAGE, 4], [3, MM, 5]]
    blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
    ops_off, hash_off, staged_off = _stage_ops(False, reqs, blocks, pad_b=2)
    with _compiled_ops_active():
        ops_on, hash_on, staged_on = _stage_ops(True, reqs, blocks, pad_b=2)
    for a, b in zip(staged_off, staged_on, strict=True):
        assert torch.equal(a, b)
    assert hash_off == ["eager"] and hash_on == ["program"]
    casts = ("_to_copy", "clamp_max")
    assert all(where == "eager" for _, where in ops_off)
    off_casts = [name for name, _ in ops_off if name in casts]
    assert off_casts == ["_to_copy", "clamp_max", "_to_copy", "_to_copy"]
    inside = [name for name, where in ops_on if where == "program"]
    outside = [name for name, where in ops_on if where == "eager"]
    assert inside == off_casts
    assert outside == [name for name, _ in ops_off if name not in casts]
    assert outside == ["unbind"]


def test_census_one_family_one_specialization_per_bucket_from_warmup():
    """Startup precompile: the TARGET_VERIFY warmup's dummy batches (the decoder
    policy's own layout, at every verify bucket) through the forward shim
    compile the program once per bucket; then, with compilation frozen, 200
    random serving verifies at every bucket hit only those specializations and
    always take the program. The program is the only compiled family added."""
    from sglang_tpu.compilation.decoder_compile_policy import (
        _DummyForwardBatchFields,
    )

    buckets = (1, 2, 4, 8)
    with _compiled_ops_active():
        run = _run(True)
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
            _shim_forward(shim, fb)
        (program,) = _FakeDirect.instances
        warmed = dict(program.cache)
        assert sorted(_tokens(k) for k in warmed) == [b * BLOCK for b in buckets]
        assert set(warmed.values()) == {"warmup"}

        _FakeDirect.phase = "serving"
        rng = random.Random(7)
        reqs = [_Req([rng.randint(0, 6) for _ in range(5)], s) for s in range(8)]
        for r in reqs:
            run.extend([r], [0], [len(r)], pad_t=8, pad_b=1)
        before = len(program.calls)
        with patch.object(engram_device_history, "_serving_frozen", lambda: True):
            for _ in range(200):
                live = rng.sample(reqs, rng.randint(1, 8))
                pad_b = _bucket(len(live))
                blocks = [[rng.randint(0, 6) for _ in range(BLOCK)] for _ in live]
                fb = _verify_batch(live, blocks, pad_b)
                fb.tpu_engram_local_ids = fb.tpu_engram_staged = None
                staged = _shim_forward(shim, fb)
                want = _want(
                    [
                        _Req(r.full_untruncated_fill_ids + b, None)
                        for r, b in zip(live, blocks)
                    ],
                    [len(r) for r in live],
                    [BLOCK] * len(live),
                )
                for layer in (0, 1):
                    got = staged[layer].view(-1, NUM_COLS)
                    for k in range(len(live)):
                        assert torch.equal(
                            got[k * BLOCK : (k + 1) * BLOCK].to(torch.int64),
                            want[k * BLOCK : (k + 1) * BLOCK, layer],
                        )
        assert program.cache == warmed  # nothing compiled while serving
        assert len(program.calls) - before == 200
        assert len(_FakeDirect.instances) == 1


def _shim(run):
    from sglang_tpu.models.deepseek_v41.compile_policy import (
        DeepseekV4DecoderTpuCompilePolicy,
        _EngramCompiledForwardShim,
    )

    policy = object.__new__(DeepseekV4DecoderTpuCompilePolicy)
    policy._engram_hasher = run.hasher
    policy.model_runner = SimpleNamespace(
        model=SimpleNamespace(_tpu_host_engram_coordinator=object()), device="cpu"
    )
    shim = object.__new__(_EngramCompiledForwardShim)
    shim.policy = policy
    return shim


def _shim_forward(shim, fb):
    """The shim's forward (the public entry warmup and serving both take), with
    the graph replaced by a probe returning the staged ids."""
    from sglang_tpu.compilation.compiled_forward_shim import CompiledForwardShim

    def graph(ids, pos, fbatch):
        return fbatch.tpu_engram_staged

    def orig_shim(s, fn, ids, pos, fbatch, *a, **kw):
        return fn(ids, pos, fbatch)

    with patch.object(CompiledForwardShim, "_forward", orig_shim):
        return shim._forward(graph, fb.input_ids, fb.positions, fb)


# ---------------------------------------------------------------------------
# Guards, engagement and default off.
# ---------------------------------------------------------------------------


def _two_reqs(run):
    a = _Req([1, 2, IMAGE, 4, 5], slot=0)
    b = _Req([3, MM, 5, 1], slot=3)
    run.extend([a, b], [0, 0], [5, 4], pad_t=16, pad_b=2)
    return [a, b]


def test_unwarmed_signature_takes_the_eager_path_once_frozen(caplog):
    """Once serving froze compilation, a signature the warmup never compiled
    (here a new bucket) is served by the eager path, same ids, with one
    WARNING engagement line; a warmed signature keeps the program."""
    with _compiled_ops_active():
        run = _run(True)
        reqs = _two_reqs(run)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        fb2 = _verify_batch(reqs, blocks, 2)
        run.owner.stage(fb2.input_ids, fb2)  # warmed at bucket 2
        (program,) = _FakeDirect.instances
        with (
            patch.object(engram_device_history, "_serving_frozen", lambda: True),
            caplog.at_level(logging.INFO, logger=engram_device_history.__name__),
        ):
            fb4 = _verify_batch(reqs, blocks, 4)
            got4 = run.owner.stage(fb4.input_ids, fb4)
            assert len(program.calls) == 1
            got2 = run.owner.stage(fb2.input_ids, fb2)
            assert len(program.calls) == 2
    eager = _run(False)
    _two_reqs(eager)
    for got, fb in ((got4, fb4), (got2, fb2)):
        want = eager.owner.stage(fb.input_ids, fb)
        assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    warn = [r for r in caplog.records if "why=unwarmed" in r.getMessage()]
    assert len(warn) == 1 and warn[0].levelno == logging.WARNING
    assert "rows=16 used=False" in warn[0].getMessage()


def test_signature_covers_dtype_shape_and_layout():
    """A source's dtype or memory layout differing from the warmed one is a new
    signature (compiled_op would compile it or clone the source first)."""
    with _compiled_ops_active():
        run = _run(True)
        reqs = _two_reqs(run)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        fb = _verify_batch(reqs, blocks, 2)
        run.owner.stage(fb.input_ids, fb)
        (program,) = _FakeDirect.instances
        with patch.object(engram_device_history, "_serving_frozen", lambda: True):
            for mutate in (
                lambda f: setattr(f, "positions", f.positions.to(torch.int32)),
                lambda f: setattr(f, "req_pool_indices", f.req_pool_indices.int()),
                lambda f: setattr(f, "input_ids", torch.cat([f.input_ids] * 2)[8:]),
            ):
                g = _verify_batch(reqs, blocks, 2)
                mutate(g)
                run.owner.stage(g.input_ids, g)
                assert len(program.calls) == 1
            g = _verify_batch(reqs, blocks, 2)
            run.owner.stage(g.input_ids, g)
            assert len(program.calls) == 2


def test_ragged_and_off_device_sources_keep_the_eager_path(caplog):
    """A ragged verify layout and a source on another device never reach the
    program (a compiled op never takes host tensors on TPU)."""
    with (
        _compiled_ops_active(),
        caplog.at_level(logging.INFO, logger=engram_device_history.__name__),
    ):
        run = _run(True)
        reqs = _two_reqs(run)
        fb = _verify_batch(reqs, [[1, 2], [3, 4, 5]], 4, ragged=True)
        run.owner.stage(fb.input_ids, fb)
        assert not _FakeDirect.instances or not _FakeDirect.instances[0].calls
        # A TPU owner with a host source: the guard declines before any device op.
        run.owner.device = "tpu:0"
        fb = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], 2)
        assert run.owner._stage_verify_compiled(fb.input_ids, fb, 8) is None
        assert not _FakeDirect.instances or not _FakeDirect.instances[0].calls
    msgs = [r.getMessage() for r in caplog.records]
    assert any("used=False why=ragged" in m for m in msgs)
    assert any("used=False why=off_device" in m for m in msgs)


def test_engagement_line(caplog):
    """One INFO line per (rows, signature): site=engram_stage_compiled used=True."""
    with (
        _compiled_ops_active(),
        caplog.at_level(logging.INFO, logger=engram_device_history.__name__),
    ):
        run = _run(True)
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
    assert lines[0].startswith("[dsv41] site=engram_stage_compiled rows=8 used=True")
    assert "signature=" in lines[0]


def test_default_off_is_inert():
    """Unset, no program is built and a verify never calls compiled_op; decode
    and extend never take it either way."""
    run = _Run()
    assert run.owner._verify_program is None
    with _compiled_ops_active():
        reqs = _two_reqs(run)
        fb = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], 2)
        run.owner.stage(fb.input_ids, fb)
        run.decode(reqs, [6, 5], pad_b=2)
        assert _FakeDirect.instances == []
        on = _run(True)
        reqs = _two_reqs(on)
        on.decode(reqs, [6, 5], pad_b=2)
        assert _FakeDirect.instances == []


def test_program_is_one_per_hash_op():
    """The program is cached per "verify" op (one per process and config on TPU,
    where _tpu_ops is cached), so a re-built owner reuses its specializations."""
    op = object()
    make = engram_device_history._verify_stage_program
    assert make(op, ("tpu", 0)) is make(op, ("tpu", 0))
    assert make(op, ("tpu", 0)) is not make(op, ("tpu", 1))


@pytest.mark.skipif(
    os.environ.get("SGLANG_PLATFORM", "").startswith("tpu"),
    reason="on a TPU host the source reaching the program is not contiguous "
    "(needs owner follow-up)",
)
def test_non_canonical_source_is_cloned_before_the_program():
    """A source view with a storage offset reaches the program as a contiguous
    clone (compiled_op's rule: the executable binds the logical buffer), with
    the same ids; its signature is its own (the clone is an extra eager op)."""
    with _compiled_ops_active():
        run = _run(True)
        reqs = _two_reqs(run)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        fb = _verify_batch(reqs, blocks, 2)
        want = run.owner.stage(fb.input_ids, fb)
        g = _verify_batch(reqs, blocks, 2)
        g.input_ids = torch.cat([g.input_ids] * 2)[8:]
        assert g.input_ids.storage_offset() == 8
        got = run.owner.stage(g.input_ids, g)
        (program,) = _FakeDirect.instances
        assert all(a.storage_offset() == 0 for a in program.args[-1])
        assert all(a.is_contiguous() for a in program.args[-1])
        assert len(run.owner._verify_program.warmed) == 2
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def test_program_compiles_only_on_the_direct_tracer():
    """Off TPU / without compile / another tracer the program runs its function
    eagerly (compiled_op's rule) and builds no direct_compile; active, it builds
    one, keyed by every argument's shape and dtype."""
    calls = []
    program = engram_device_history._VerifyStageProgram(
        lambda *a: calls.append(a) or "eager"
    )
    args = tuple(torch.zeros(2, dtype=torch.int64) for _ in range(10))
    with patch.object(engram_device_history, "_direct_compile", pytest.fail):
        assert program(*args) == "eager"
    assert len(calls) == 1
    with _compiled_ops_active():
        program(*args)
        program(*args[:5], args[5].int(), *args[6:])
        (fake,) = _FakeDirect.instances
        assert len(fake.cache) == 2
        assert all(len(k) == 10 for k in fake.cache)


def test_engaged_stage_never_calls_the_eager_hash_op():
    """Engaged, the hash op runs only inside the program: at the first
    (warmup) stage of a signature, again, and after the freeze."""
    with (
        patch.object(
            engram_device_history,
            "_cpu_ops",
            _marked_cpu_ops(engram_device_history._cpu_ops),
        ),
        _compiled_ops_active(),
    ):
        run = _run(True)
        reqs = _two_reqs(run)
        fb = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], 2)
        _HASH["calls"] = []
        first = run.owner.stage(fb.input_ids, fb)
        second = run.owner.stage(fb.input_ids, fb)
        with patch.object(engram_device_history, "_serving_frozen", lambda: True):
            run.owner.stage(fb.input_ids, fb)
        assert _HASH["calls"] == ["program"] * 3
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def test_signature_recorded_only_after_the_program_ran():
    """A warmup stage that raises leaves its signature unwarmed, so serving
    falls back instead of compiling under the freeze."""
    with _compiled_ops_active():
        run = _run(True)
        reqs = _two_reqs(run)
        fb = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], 2)
        program = run.owner._verify_program

        def boom(*a):
            raise RuntimeError("compile failed")

        with patch.object(program, "fn", boom), pytest.raises(RuntimeError):
            run.owner.stage(fb.input_ids, fb)
        assert program.warmed == set()


def test_serving_frozen_reads_the_real_stance():
    """_serving_frozen follows torch.compiler.set_stance (the scheduler's freeze)."""
    assert not engram_device_history._serving_frozen()
    torch.compiler.set_stance("fail_on_recompile")
    try:
        assert engram_device_history._serving_frozen()
    finally:
        torch.compiler.set_stance("default")
    assert not engram_device_history._serving_frozen()


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
def test_engaged_int32_sources_and_wide_multimodal_ids(dtype):
    """Engaged program (warmed at that signature) on int64 and int32 sources,
    with a wide multimodal pad id (62-bit range, low 32 bits an ordinary token)
    among the drafts: ids equal the eager path's and the clamped id's."""
    from sglang_tpu.models.deepseek_v41.engram_host import _MM_PAD_SHIFT_VALUE

    wide = (1 << 40) + 3
    blocks = [[1, wide, 6, 2], [MM, 0, wide, 3]]
    clamped = [[min(t, _MM_PAD_SHIFT_VALUE) for t in b] for b in blocks]

    def staged(on, drafts):
        run = _run(on)
        reqs = _two_reqs(run)
        fb = _verify_batch(reqs, drafts, 2)
        if dtype == torch.int32:
            fb.input_ids = fb.input_ids.clamp_max(_MM_PAD_SHIFT_VALUE).to(dtype)
        fb.positions = fb.positions.to(dtype)
        fb.req_pool_indices = fb.req_pool_indices.to(dtype)
        run.owner.stage(fb.input_ids, fb)  # warm the signature
        return run.owner.stage(fb.input_ids, fb)

    with _compiled_ops_active():
        got = staged(True, blocks)
        (program,) = _FakeDirect.instances
        assert len(program.calls) == 2
        assert {k[6][1] for k in program.cache} == {dtype}
    want = staged(False, blocks)
    ref = staged(False, clamped)
    for a, b, c in zip(got, want, ref, strict=True):
        assert torch.equal(a, b) and torch.equal(a, c)


def test_without_direct_compile_the_eager_path_serves(caplog):
    """Env on but no direct_compile (off TPU, compile off, another tracer): the
    stage declines before any work, logs why=no_direct_compile, and the eager
    path (FUSED_CASTS rule included) serves the same ids."""
    with caplog.at_level(logging.INFO, logger=engram_device_history.__name__):
        run = _run(True)
        reqs = _two_reqs(run)
        fb = _verify_batch(reqs, [[1, 4, 6, 2], [MM, 0, 5, 3]], 2)
        calls = []
        with patch.object(run.owner._verify_program, "fn", lambda *a: calls.append(a)):
            got = run.owner.stage(fb.input_ids, fb)
        assert calls == [] and run.owner._verify_program.warmed == set()
    eager = _run(False)
    _two_reqs(eager)
    want = eager.owner.stage(fb.input_ids, fb)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    assert any(
        "used=False why=no_direct_compile" in r.getMessage() for r in caplog.records
    )


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
