"""SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS through TpuBlockSpecWorker.draft /
verify / the idle draft-verify, on CPU: the real block inputs, forward_draft_rows,
the DSpark forward hook and greedy Markov drafts run under a stand-in for the
compiled draft program (traced with torch.compiler.is_compiling(), outputs
flattened with jax tree_util as direct_compile does, and handed back as fresh
buffers as a TPU executable's are).

- off: no extra output, DraftResult.verify_tokens None, build_verify_tokens runs.
- on: the verify tokens equal build_verify_tokens(bonus, drafts) bit for bit over
  a randomized multi-step run (buckets, live rows, accept lengths, both widths);
  one launch fewer per cycle (busy and idle rank).
- warmup census: the draft block warmup of every bucket fixes the program's
  outputs; serving adds no specialization and no output after the freeze.
- fallbacks (eager draft, Dynamo trace, SPEC_DRAFT_GREEDY re-broadcast, a
  bucket mismatch, another dtype) build them as before; the engagement line
  reports each. The worker reads the flag once at init and marks the draft
  model; the traced forward reads only the mark.
"""

import contextlib
import logging
import types

import pytest
import torch
from jax import tree_util

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.compilation import slot_metadata
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import base_spec_worker as base
from sglang_tpu.experimental.speculative import block_spec_worker as bsw
from sglang_tpu.experimental.speculative import draft_forward, spec_ops
from sglang_tpu.experimental.speculative.spec_types import (
    BucketState,
    SpecState,
    TpuSpecVerifyInput,
    VerifyRows,
)
from sglang_tpu.models.deepseek_v41 import draft_verify_tokens as dvt
from sglang_tpu.models.deepseek_v41 import dspark, hooks

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

FLAG = tpu_envs.SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS
GAMMA = 5
VOCAB = 48
HIDDEN = 16
MASK = VOCAB - 1
BUCKETS = (1, 2, 4, 8)
LOGGER = "sglang_tpu.models.deepseek_v41.draft_verify_tokens"


def _register_base_output():
    # direct_compile registers it on TPU (it imports torch_tpu, absent here).
    try:
        tree_util.register_dataclass(LogitsProcessorOutput)
    except ValueError:
        pass


_register_base_output()


class _Model(torch.nn.Module):
    """The pieces of DeepseekV4ForCausalLMDSpark greedy_markov_drafts reads."""

    def __init__(self, sample_from_anchor: bool, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.gamma = GAMMA
        self.sample_from_anchor = sample_from_anchor
        self.lm_head = None
        head = self.markov_head = torch.nn.Module()
        head.vocab_size = VOCAB
        head.markov_w1 = torch.nn.Linear(8, VOCAB, bias=False)
        head.markov_w2 = torch.nn.Linear(8, VOCAB, bias=False)
        with torch.no_grad():
            head.markov_w1.weight.copy_(torch.randn(VOCAB, 8, generator=gen))
            head.markov_w2.weight.copy_(torch.randn(VOCAB, 8, generator=gen))
        self.embed = torch.randn(VOCAB, HIDDEN, generator=gen)
        self.head_w = torch.randn(VOCAB, HIDDEN, generator=gen)

    def compute_base_logits(self, rows):
        return rows @ self.head_w.T, rows


def _original(model, input_ids, positions, forward_batch, *args, **kwargs):
    """The DSpark draft stages: a hidden per row from its token and position."""
    hidden = model.embed[input_ids] + torch.sin(positions.float())[:, None]
    return LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)


@contextlib.contextmanager
def _tracing():
    # As direct_compile's trace: torch.compiler.is_compiling() is True.
    previous = torch.compiler._is_compiling_flag
    torch.compiler._is_compiling_flag = True
    try:
        yield
    finally:
        torch.compiler._is_compiling_flag = previous


class _DraftRunner:
    """The draft runner's compiled block forward: one specialization per
    (mode, token rows, width), its output pytree fixed at its first trace (the
    warmup); serving after freeze() may add none. compiled=False is an eager
    draft forward."""

    def __init__(self, model, *, compiled=True):
        self.model = model
        self.attn_backend = None
        self.compiled = compiled
        self.programs = {}
        self.frozen = False
        self.launches = 0

    def key(self, fb):
        return (
            fb.forward_mode,
            tuple(fb.input_ids.shape),
            int(fb.spec_info.draft_token_num),
        )

    def forward(self, fb):
        self.launches += 1
        if not self.compiled:
            out = hooks.tpu_dsv41_dspark_forward(
                _original, self.model, fb.input_ids, fb.positions, fb
            )
            return types.SimpleNamespace(logits_output=out)
        with _tracing():
            out = hooks.tpu_dsv41_dspark_forward(
                _original, self.model, fb.input_ids, fb.positions, fb
            )
        leaves, treedef = tree_util.tree_flatten(out)
        assert all(isinstance(leaf, torch.Tensor) for leaf in leaves), treedef
        key = self.key(fb)
        if key not in self.programs:
            assert not self.frozen, f"serving specialization after freeze: {key}"
            self.programs[key] = treedef
        assert self.programs[key] == treedef, (key, treedef)
        # Executable outputs are fresh buffers, never views of the inputs.
        fresh = [leaf.clone() for leaf in leaves]
        return types.SimpleNamespace(
            logits_output=tree_util.tree_unflatten(treedef, fresh)
        )


class _TpSync:
    def __init__(self, sites=()):
        self.sites = frozenset(sites)
        self.synced = 0

    def enabled(self, site):
        return site in self.sites

    def sync(self, site, values):
        if site in self.sites:
            self.synced += 1
            # Rank 0's drafts overwrite this rank's in place (a broadcast).
            values.copy_((values + 1) % VOCAB)
        return values


def _worker(runner, *, width, on, tp_sync=None):
    """A block worker past __init__: _init_draft_verify_tokens reads the flag
    once (as __init__ does) and marks the draft model when it is on."""
    cls = type("_Worker", (bsw.TpuBlockSpecWorker,), {})
    cls.__abstractmethods__ = frozenset()
    w = object.__new__(cls)
    w._draft_block_width = width
    w._mask_token_id = MASK
    w._draft_runner = runner
    w._spec_algorithm = None
    w._draft_block_spec_info = types.SimpleNamespace(draft_token_num=width)
    w._step_host_rows = None
    w._block_draft_worker = types.SimpleNamespace(draft_context=contextlib.nullcontext)
    w._all_drafts = {b: torch.full((b,), GAMMA, dtype=torch.int32) for b in BUCKETS}
    w._sampled_drafts = False
    w._tp_sync = tp_sync or _TpSync()
    w._target_worker = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(attn_backend=None)
    )
    w._slot_kv_len_bound = lambda verify_input: 0
    with FLAG.override(on):
        w._init_draft_verify_tokens()
    return w


@pytest.fixture(autouse=True)
def _cpu_stubs(monkeypatch):
    monkeypatch.setattr(dspark, "serves_dspark_draft", lambda: True)
    monkeypatch.setattr(slot_metadata, "prepare", lambda *a, **k: None)
    monkeypatch.setattr(draft_forward, "enable_num_token_non_padded", lambda: False)
    monkeypatch.setattr(draft_forward, "set_bucket_dp_metadata", lambda *a, **k: None)
    dvt._LOGGED.clear()
    yield
    dvt._LOGGED.clear()


@pytest.fixture
def launches(monkeypatch):
    """Per-op launch counts of the step's compiled ops (CPU runs them eagerly)."""
    counts = {"build_draft_block_inputs": 0, "build_verify_tokens": 0}

    def counted(name, op):
        def call(*args, **kwargs):
            counts[name] += 1
            return op(*args, **kwargs)

        return call

    monkeypatch.setattr(
        bsw,
        "build_draft_block_inputs",
        counted("build_draft_block_inputs", spec_ops.build_draft_block_inputs),
    )
    monkeypatch.setattr(
        base,
        "build_verify_tokens",
        counted("build_verify_tokens", spec_ops.build_verify_tokens),
    )
    return counts


def _step_inputs(gen, *, pbs, live, seq_lens, bonus, width):
    """A bucket's draft inputs: live rows first, padding rows (slot 0) after."""
    req = torch.zeros(pbs, dtype=torch.int64)
    req[:live] = torch.arange(1, live + 1)
    live_mask = req != 0
    positions = seq_lens[:, None] + torch.arange(GAMMA + 1)
    cache_locs = torch.randint(1, 10**5, (pbs, GAMMA + 1), generator=gen)
    cache_locs[~live_mask] = 0
    rows = VerifyRows(
        positions=positions,
        cache_locs=cache_locs,
        flat_positions=positions.reshape(-1),
        flat_cache_locs=cache_locs.reshape(-1),
    )
    verify_input = TpuSpecVerifyInput(
        verify_cache_candidates=None,
        verify_cache_candidates_cpu=None,
        committed_lens=None,
        committed_lens_cpu=None,
        req_pool_indices=req,
        req_pool_indices_cpu=req.clone(),
        seq_lens_cpu=seq_lens[:live].clone(),
        host_len_slack=0,
        future_indices=None,
    )
    state = SpecState(bonus_tokens=bonus, seq_lens=seq_lens, req_pool_indices=req)
    bucket = BucketState(
        key=req, state=state, live_mask=live_mask, temperatures=None, top_ks=None
    )
    return bucket, rows, verify_input


def _random_bucket(gen, pbs, width):
    live = int(torch.randint(0, pbs + 1, (1,), generator=gen))
    seq_lens = torch.zeros(pbs, dtype=torch.int64)
    seq_lens[:live] = torch.randint(1, 4000, (live,), generator=gen)
    bonus = torch.zeros(pbs, dtype=torch.int64)
    bonus[:live] = torch.randint(0, VOCAB, (live,), generator=gen)
    return _step_inputs(
        gen, pbs=pbs, live=live, seq_lens=seq_lens, bonus=bonus, width=width
    )


@pytest.mark.parametrize("anchor", [True, False], ids=["width_gamma", "width_gamma1"])
def test_randomized_differential_over_steps(anchor, launches):
    """Flag on: every step's DraftResult.verify_tokens is bitwise
    build_verify_tokens(bonus, drafts) (dtype included) and the drafts equal
    the flag-off drafts; the next step's bonus and lengths follow a random
    accept length per row (finalize_accept), so the anchor row changes."""
    width = GAMMA if anchor else GAMMA + 1
    gen = torch.Generator().manual_seed(1234 + width)
    # Same weights; each worker marks (or not) its own draft model.
    workers = {
        on: _worker(_DraftRunner(_Model(sample_from_anchor=anchor)), width=width, on=on)
        for on in (False, True)
    }
    checked = 0
    for pbs in BUCKETS:
        bucket, rows, verify_input = _random_bucket(gen, pbs, width)
        for _ in range(12):
            results = {}
            for on in (False, True):
                results[on] = workers[on].draft(None, bucket, rows, verify_input)
            off, on = results[False], results[True]
            assert off.verify_tokens is None
            assert torch.equal(off.draft_tokens, on.draft_tokens)
            want = spec_ops.build_verify_tokens(
                bucket.state.bonus_tokens, on.draft_tokens
            )
            assert on.verify_tokens is not None
            assert on.verify_tokens.dtype == want.dtype
            assert torch.equal(on.verify_tokens, want)
            # A fresh executable output, not a view of the drafts or the inputs.
            assert on.verify_tokens.untyped_storage().data_ptr() not in {
                on.draft_tokens.untyped_storage().data_ptr(),
                bucket.state.bonus_tokens.untyped_storage().data_ptr(),
            }
            checked += 1
            # Accept a random prefix; the target's bonus is a random token.
            correct = torch.randint(0, GAMMA + 1, (pbs,), generator=gen)
            target = torch.randint(0, VOCAB, (pbs,), generator=gen)
            accept = spec_ops.finalize_accept(
                on.draft_tokens,
                correct,
                target,
                bucket.state.seq_lens,
                bucket.live_mask,
            )
            live = int(bucket.live_mask.sum())
            bonus = torch.where(bucket.live_mask, accept.bonus_tokens, 0)
            bucket, rows, verify_input = _step_inputs(
                gen,
                pbs=pbs,
                live=live,
                seq_lens=accept.next_seq_lens,
                bonus=bonus,
                width=width,
            )
    assert checked == 12 * len(BUCKETS)
    # draft() itself never launches build_verify_tokens (verify() does, off).
    assert launches["build_verify_tokens"] == 0


def test_flag_off_is_inert():
    """Off: the draft model is not marked, the traced draft returns the plain
    LogitsProcessorOutput (the same output pytree as before),
    DraftResult.verify_tokens is None, no line. In a fresh process the flag-off
    worker and draft forward never import draft_verify_tokens."""
    gen = torch.Generator().manual_seed(0)
    runner = _DraftRunner(_Model(sample_from_anchor=True))
    worker = _worker(runner, width=GAMMA, on=False)
    assert not hasattr(runner.model, dspark.EMITS_VERIFY_TOKENS_ATTR)
    bucket, rows, verify_input = _random_bucket(gen, 4, GAMMA)
    result = worker.draft(None, bucket, rows, verify_input)
    assert result.verify_tokens is None
    (treedef,) = runner.programs.values()
    plain = LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=torch.zeros(1),
        next_draft_tokens=torch.zeros(1),
    )
    assert treedef == tree_util.tree_structure(plain)
    assert not dvt._LOGGED


def test_dynamic_attribute_would_be_dropped():
    """Why the carrier is a declared field: an undeclared attribute on the
    registered LogitsProcessorOutput does not survive the output flattening."""
    out = LogitsProcessorOutput(next_token_logits=None, hidden_states=torch.ones(2))
    out.verify_tokens = torch.arange(3)
    leaves, treedef = tree_util.tree_flatten(out)
    back = tree_util.tree_unflatten(treedef, leaves)
    assert not hasattr(back, "verify_tokens")
    carried = dvt.DSparkDraftOutput(
        next_token_logits=None,
        hidden_states=torch.ones(2),
        dsv41_verify_tokens=torch.arange(3),
    )
    leaves, treedef = tree_util.tree_flatten(carried)
    back = tree_util.tree_unflatten(treedef, leaves)
    assert torch.equal(back.dsv41_verify_tokens, torch.arange(3))


def _verify_cycle(worker, bucket, rows, verify_input, seen):
    """One busy-rank cycle through TpuSpecWorker.verify (target forward stubbed)."""

    def forward_target_verify(**kwargs):
        seen.append(kwargs["verify_tokens"])
        return types.SimpleNamespace(hidden_states=None)

    worker.make_verify_input = lambda **kwargs: None
    worker._forward_target_verify = forward_target_verify
    worker._verify_logits_output_mode = lambda *a: None
    worker._accept = lambda *a: None
    worker._check_rank_agreement = lambda accept: None
    draft_result = worker.draft(None, bucket, rows, verify_input)
    worker.verify(None, bucket, rows, draft_result, verify_input)
    return draft_result


def test_launch_census_one_fewer_per_cycle(launches):
    """Busy cycle (draft + verify) and idle cycle (_forward_idle_draft_verify):
    off = block inputs + draft program + build_verify_tokens (+ verify); on =
    block inputs + draft program (+ verify). The verify reads the same tokens."""
    gen = torch.Generator().manual_seed(7)
    per_cycle = {}
    for on in (False, True):
        for k in launches:
            launches[k] = 0
        runner = _DraftRunner(_Model(sample_from_anchor=True))
        worker = _worker(runner, width=GAMMA, on=on)
        seen = []
        bucket, rows, verify_input = _random_bucket(gen, 4, GAMMA)
        result = _verify_cycle(worker, bucket, rows, verify_input, seen)
        want = spec_ops.build_verify_tokens(
            bucket.state.bonus_tokens, result.draft_tokens
        )
        assert torch.equal(seen[0], want)
        busy = runner.launches + sum(launches.values())
        # Idle rank: all-padding inputs, the greedy draft, the idle verify.
        for k in launches:
            launches[k] = 0
        runner.launches = 0
        idle_seen = []
        pbs = 4
        bonus = torch.zeros(pbs, dtype=torch.int64)
        seq_lens = torch.zeros(pbs, dtype=torch.int64)
        idle_bucket, idle_rows, idle_vi = _step_inputs(
            gen, pbs=pbs, live=0, seq_lens=seq_lens, bonus=bonus, width=GAMMA
        )
        inputs = types.SimpleNamespace(
            rows=idle_rows,
            verify_input=idle_vi,
            accept_lens=torch.zeros(pbs, dtype=torch.int64),
            live_mask=idle_bucket.live_mask,
        )
        worker._forward_idle_verify = lambda **kw: idle_seen.append(kw["verify_tokens"])
        worker.commit = lambda *a: None
        drafted = []
        draft = worker.draft
        worker.draft = lambda *a: drafted.append(draft(*a)) or drafted[-1]
        worker._forward_idle_draft_verify(
            batch=None,
            state=idle_bucket.state,
            inputs=inputs,
            idle_bucket=idle_bucket,
        )
        assert torch.equal(
            idle_seen[0],
            spec_ops.build_verify_tokens(bonus, drafted[0].draft_tokens),
        )
        idle = runner.launches + sum(launches.values())
        per_cycle[on] = (busy, idle, launches["build_verify_tokens"])
    # (busy, idle, build_verify_tokens on the idle cycle)
    assert per_cycle[False] == (3, 3, 1)
    assert per_cycle[True] == (2, 2, 0)


def test_warmup_census_no_new_specialization_after_freeze():
    """Warm the draft block at every bucket as block_compile_policy's
    _precompile_draft_block does (TARGET_VERIFY, the block width, dummy zeros),
    freeze, then serve random steps: no new program key, each program's output
    pytree (with the verify tokens) is the warmed one, no build_verify_tokens."""
    gen = torch.Generator().manual_seed(3)
    runner = _DraftRunner(_Model(sample_from_anchor=True))
    worker = _worker(runner, width=GAMMA, on=True)
    for pbs in BUCKETS:
        zeros = torch.zeros(pbs, dtype=torch.int64)
        bucket, rows, verify_input = _step_inputs(
            gen, pbs=pbs, live=pbs, seq_lens=zeros + 1, bonus=zeros, width=GAMMA
        )
        worker.draft(None, bucket, rows, verify_input)
    warmed = dict(runner.programs)
    assert len(warmed) == len(BUCKETS)
    for treedef in warmed.values():
        assert treedef.num_leaves == 3  # hidden, drafts, verify tokens
    runner.frozen = True
    for _ in range(40):
        pbs = BUCKETS[int(torch.randint(0, len(BUCKETS), (1,), generator=gen))]
        bucket, rows, verify_input = _random_bucket(gen, pbs, GAMMA)
        result = worker.draft(None, bucket, rows, verify_input)
        assert result.verify_tokens is not None
    assert runner.programs == warmed


def _pick_why(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == LOGGER and "used=" in r.getMessage()
    ]


def test_fallback_eager_draft(caplog, launches):
    """An eager draft forward returns no verify tokens: verify() builds them."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    gen = torch.Generator().manual_seed(5)
    runner = _DraftRunner(_Model(sample_from_anchor=True), compiled=False)
    worker = _worker(runner, width=GAMMA, on=True)
    bucket, rows, verify_input = _random_bucket(gen, 2, GAMMA)
    seen = []
    result = _verify_cycle(worker, bucket, rows, verify_input, seen)
    assert result.verify_tokens is None
    assert launches["build_verify_tokens"] == 1
    assert torch.equal(
        seen[0],
        spec_ops.build_verify_tokens(bucket.state.bonus_tokens, result.draft_tokens),
    )
    assert _pick_why(caplog) == [
        "[dsv41] site=draft_emits_verify_tokens used=False why=not_emitted bucket=2"
    ]


def test_fallback_greedy_tp_sync(caplog, launches):
    """SPEC_DRAFT_GREEDY rewrites the drafts after the draft program: the
    program's tokens are stale, so verify() builds them from the synced drafts."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    gen = torch.Generator().manual_seed(6)
    runner = _DraftRunner(_Model(sample_from_anchor=True))
    sync = _TpSync({SpecTpSyncSite.SPEC_DRAFT_GREEDY})
    worker = _worker(runner, width=GAMMA, on=True, tp_sync=sync)
    bucket, rows, verify_input = _random_bucket(gen, 4, GAMMA)
    seen = []
    result = _verify_cycle(worker, bucket, rows, verify_input, seen)
    assert sync.synced == 1
    assert result.verify_tokens is None
    assert launches["build_verify_tokens"] == 1
    assert torch.equal(
        seen[0],
        spec_ops.build_verify_tokens(bucket.state.bonus_tokens, result.draft_tokens),
    )
    assert _pick_why(caplog) == [
        "[dsv41] site=draft_emits_verify_tokens used=False why=greedy_tp_sync bucket=4"
    ]


def test_fallback_not_traced_as_block_draft():
    """Only a traced block draft (TARGET_VERIFY) of a marked model emits: an
    extend-mode, eager or unmarked forward returns the plain output, and the
    env alone (without the worker's mark) changes nothing."""
    model = _Model(sample_from_anchor=True)
    ids = torch.zeros(2 * GAMMA, dtype=torch.int64)
    pos = torch.arange(2 * GAMMA)
    fb = types.SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=types.SimpleNamespace(draft_token_num=GAMMA),
    )
    with FLAG.override(True), _tracing():
        out = dspark.dspark_forward(_original, model, ids, pos, fb)
    assert type(out) is LogitsProcessorOutput
    dvt.mark(model)
    ids = torch.zeros(2 * GAMMA, dtype=torch.int64)
    pos = torch.arange(2 * GAMMA)
    for mode, traced in (
        (ForwardMode.EXTEND, True),
        (ForwardMode.MIXED, True),
        (ForwardMode.TARGET_VERIFY, False),
    ):
        fb = types.SimpleNamespace(
            forward_mode=mode,
            spec_info=types.SimpleNamespace(draft_token_num=GAMMA),
        )
        with _tracing() if traced else contextlib.nullcontext():
            out = dspark.dspark_forward(_original, model, ids, pos, fb)
        assert type(out) is LogitsProcessorOutput, mode
    fb.forward_mode = ForwardMode.TARGET_VERIFY
    with _tracing():
        out = dspark.dspark_forward(_original, model, ids, pos, fb)
    assert isinstance(out, dvt.DSparkDraftOutput)


def test_fallback_shape_and_dtype(caplog):
    """A bucket or dtype mismatch (e.g. a trimmed output) is never used."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    bonus = torch.arange(4, dtype=torch.int64)
    drafts = torch.zeros((4, GAMMA), dtype=torch.int64)
    good = spec_ops.build_verify_tokens(bonus, drafts)
    assert (
        dvt.pick(good, bonus_tokens=bonus, draft_tokens=drafts, greedy_synced=False)
        is good
    )
    assert (
        dvt.pick(
            good[: 3 * (GAMMA + 1)],
            bonus_tokens=bonus,
            draft_tokens=drafts,
            greedy_synced=False,
        )
        is None
    )
    assert (
        dvt.pick(
            good.to(torch.int32),
            bonus_tokens=bonus,
            draft_tokens=drafts,
            greedy_synced=False,
        )
        is None
    )
    assert _pick_why(caplog) == [
        "[dsv41] site=draft_emits_verify_tokens used=True why=draft_program bucket=4",
        "[dsv41] site=draft_emits_verify_tokens used=False why=shape bucket=4",
        "[dsv41] site=draft_emits_verify_tokens used=False why=dtype bucket=4",
    ]


def test_engagement_line_once_per_bucket(caplog):
    """used=True once per bucket however many steps, logged on the host; the
    traced forward logs nothing (no Python side effect while tracing)."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    gen = torch.Generator().manual_seed(9)
    runner = _DraftRunner(_Model(sample_from_anchor=True))
    worker = _worker(runner, width=GAMMA, on=True)
    for pbs in (2, 4, 2, 4, 2):
        bucket, rows, verify_input = _random_bucket(gen, pbs, GAMMA)
        worker.draft(None, bucket, rows, verify_input)
    assert _pick_why(caplog) == [
        "[dsv41] site=draft_emits_verify_tokens used=True why=draft_program bucket=2",
        "[dsv41] site=draft_emits_verify_tokens used=True why=draft_program bucket=4",
    ]
    assert len([r for r in caplog.records if r.name == LOGGER]) == 2


def test_dynamo_fullgraph_trace_keeps_plain_output(caplog):
    """torch.compile(fullgraph=True) (the Dynamo tracer) with the model marked:
    the trace succeeds (no logging or Python state touched while tracing) and
    returns no verify tokens, so the worker would fall back (not_emitted)."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    model = _Model(sample_from_anchor=True)
    dvt.mark(model)
    bs = 2
    ids = torch.randint(
        0, VOCAB, (bs * GAMMA,), generator=torch.Generator().manual_seed(1)
    )
    pos = torch.arange(bs * GAMMA)
    fb = types.SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=types.SimpleNamespace(draft_token_num=GAMMA),
    )

    def fn(input_ids, positions):
        out = dspark.dspark_forward(_original, model, input_ids, positions, fb)
        return out.next_draft_tokens, getattr(out, "dsv41_verify_tokens", None)

    eager_drafts, eager_vt = fn(ids, pos)  # also logs markov_shard's line eagerly
    assert eager_vt is None  # not tracing: nothing emitted
    torch._dynamo.reset()
    drafts, vt = torch.compile(fn, backend="eager", fullgraph=True)(ids, pos)
    assert vt is None
    assert torch.equal(drafts, eager_drafts)
    assert not [r for r in caplog.records if r.name == LOGGER]


@pytest.mark.parametrize("bonus_dtype", [torch.int32, torch.int64])
def test_dtype_follows_build_verify_tokens(bonus_dtype):
    """Serving: bonus_tokens is int64 (state_to_spec_info, the idle zeros, the
    accept) and the greedy drafts are int64 (greedy_markov_drafts and
    markov_shard.sharded_drafts both end in .to(torch.int64)); input_ids carry
    the bonus dtype (build_draft_block_inputs builds the mask tokens in it). For
    every bonus dtype the worker's tokens have build_verify_tokens' dtype and
    values, so pick never falls back on dtype."""
    gen = torch.Generator().manual_seed(11)
    worker = _worker(
        _DraftRunner(_Model(sample_from_anchor=True)), width=GAMMA, on=True
    )
    pbs, live = 4, 3
    seq_lens = torch.tensor([5, 90, 400, 0], dtype=torch.int64)
    bonus = torch.tensor([3, 17, 40, 0], dtype=bonus_dtype)
    bucket, rows, verify_input = _step_inputs(
        gen, pbs=pbs, live=live, seq_lens=seq_lens, bonus=bonus, width=GAMMA
    )
    result = worker.draft(None, bucket, rows, verify_input)
    assert result.draft_tokens.dtype == torch.int64
    want = spec_ops.build_verify_tokens(bonus, result.draft_tokens)
    assert result.verify_tokens is not None
    assert result.verify_tokens.dtype == want.dtype == torch.int64
    assert torch.equal(result.verify_tokens, want)


@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("drafts_dtype", [torch.int32, torch.int64])
def test_attach_dtype_combos(ids_dtype, drafts_dtype):
    """attach() alone, every int32/int64 pair of (input_ids = bonus dtype,
    drafts): output dtype and values equal build_verify_tokens(bonus, drafts)."""
    bs = 3
    bonus = torch.tensor([7, 2**31 - 1, 0], dtype=ids_dtype)
    ids = torch.cat(
        [bonus[:, None], torch.full((bs, GAMMA - 1), MASK, dtype=ids_dtype)], 1
    ).reshape(-1)
    drafts = torch.arange(bs * GAMMA, dtype=drafts_dtype).reshape(bs, GAMMA)
    out = LogitsProcessorOutput(next_token_logits=None, hidden_states=torch.ones(1))
    fb = types.SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    with _tracing():
        got = dvt.attach(out, ids, drafts, width=GAMMA, forward_batch=fb)
    want = spec_ops.build_verify_tokens(bonus, drafts)
    vt = dvt.emitted(got)
    assert vt.dtype == want.dtype == torch.promote_types(ids_dtype, drafts_dtype)
    assert torch.equal(vt, want)
    assert (
        dvt.pick(vt, bonus_tokens=bonus, draft_tokens=drafts, greedy_synced=False) is vt
    )


def test_stale_padding_rows_match():
    """Padding rows of state.bonus_tokens may hold stale, non-zero tokens (a
    finished request's last bonus): build_draft_block_inputs carries every row of
    bonus_tokens into input row 0 (only lengths are masked), so the emitted
    tokens equal build_verify_tokens(state.bonus_tokens, drafts) on padding rows
    too: the verify program's input is bitwise unchanged, every row."""
    gen = torch.Generator().manual_seed(12)
    worker = _worker(
        _DraftRunner(_Model(sample_from_anchor=False)), width=GAMMA + 1, on=True
    )
    pbs, live = 8, 3
    seq_lens = torch.zeros(pbs, dtype=torch.int64)
    seq_lens[:live] = torch.tensor([10, 20, 30])
    bonus = torch.randint(1, VOCAB, (pbs,), generator=gen)  # stale padding rows
    bucket, rows, verify_input = _step_inputs(
        gen, pbs=pbs, live=live, seq_lens=seq_lens, bonus=bonus, width=GAMMA + 1
    )
    result = worker.draft(None, bucket, rows, verify_input)
    want = spec_ops.build_verify_tokens(bonus, result.draft_tokens)
    assert torch.equal(result.verify_tokens, want)
    assert torch.equal(result.verify_tokens.view(pbs, -1)[live:, 0], bonus[live:])


def test_sampled_branch_ignores_graph_tokens(caplog):
    """Flag on, sampled drafts (temperatures + _sampled_drafts): the result keeps
    the sampler's own verify tokens, never the greedy program's, and pick is
    not consulted (no engagement line)."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    gen = torch.Generator().manual_seed(13)
    runner = _DraftRunner(_Model(sample_from_anchor=True))
    worker = _worker(runner, width=GAMMA, on=True)
    worker._sampled_drafts = True
    sampled_vt = torch.full((4 * (GAMMA + 1),), -7, dtype=torch.int64)
    worker._sample_draft_block = lambda *a, **k: types.SimpleNamespace(
        draft_tokens=torch.zeros((4, GAMMA), dtype=torch.int64),
        draft_logits=torch.zeros((4, GAMMA, VOCAB)),
        verify_tokens=sampled_vt,
        draft_candidates=None,
    )
    bucket, rows, verify_input = _random_bucket(gen, 4, GAMMA)
    bucket = bucket._replace(
        temperatures=torch.ones(4), top_ks=torch.ones(4, dtype=torch.int32)
    )
    result = worker.draft(None, bucket, rows, verify_input)
    assert result.verify_tokens is sampled_vt
    assert not [r for r in caplog.records if r.name == LOGGER]


def test_compiled_tail_commit_unchanged(monkeypatch):
    """SGLANG_TPU_SPEC_COMPILED_TAIL on: a full draft -> verify -> commit cycle
    hands the device Engram history the same commit inputs (bonus, accept
    tokens, slots, lengths) with the flag on and off; the verify reads the same
    tokens. The tail reads state.bonus_tokens and the accept, never the
    verify-token tensor."""
    from sglang_tpu.models.deepseek_v41 import engram_host

    calls = {}

    class _Owner:
        def __init__(self, on):
            self.on = on

        def commit_accepted(self, **kw):
            calls[self.on] = kw

    seen = {}
    for on in (False, True):
        gen = torch.Generator().manual_seed(14)
        owner = _Owner(on)
        monkeypatch.setattr(engram_host, "device_history", lambda hasher: owner)
        worker = _worker(
            _DraftRunner(_Model(sample_from_anchor=True)), width=GAMMA, on=on
        )
        worker._compiled_tail_flag = True
        worker._target_worker = types.SimpleNamespace(
            model_runner=types.SimpleNamespace(
                attn_backend=None,
                ngram_embedding_manager=types.SimpleNamespace(engram_hasher=object()),
            )
        )
        worker._block_draft_worker = types.SimpleNamespace(
            draft_context=contextlib.nullcontext,
            write_draft_kv=lambda **kw: torch.zeros(1),
        )
        worker._draft_swa_candidates = lambda verify_input: None
        pbs = 4
        bucket, rows, verify_input = _random_bucket(gen, pbs, GAMMA)
        correct = torch.randint(0, GAMMA + 1, (pbs,), generator=gen)
        target = torch.randint(0, VOCAB, (pbs,), generator=gen)
        tokens = []

        def forward_target_verify(**kw):
            tokens.append(kw["verify_tokens"])
            return types.SimpleNamespace(
                hidden_states=torch.zeros(pbs * (GAMMA + 1), 4)
            )

        worker.make_verify_input = lambda **kw: None
        worker._forward_target_verify = forward_target_verify
        worker._verify_logits_output_mode = lambda *a: None
        worker._check_rank_agreement = lambda accept: None
        worker._accept = lambda bucket_, draft_result, logits: spec_ops.finalize_accept(
            draft_result.draft_tokens,
            correct,
            target,
            bucket_.state.seq_lens,
            bucket_.live_mask,
        )
        draft_result = worker.draft(None, bucket, rows, verify_input)
        assert (draft_result.verify_tokens is not None) == on
        logits, accept = worker.verify(None, bucket, rows, draft_result, verify_input)
        worker.commit(None, bucket.state, rows, verify_input, logits, accept)
        seen[on] = tokens[0]
    assert torch.equal(seen[False], seen[True])
    assert calls[False].keys() == calls[True].keys()
    for key in calls[False]:
        assert torch.equal(calls[False][key], calls[True][key]), key


def test_flag_off_never_imports_the_module():
    """Fresh process, flag unset: the worker's init read and a traced DSpark
    block forward leave draft_verify_tokens (and its pytree registration)
    unimported and the model unmarked."""
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import sys, types, torch
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang_tpu.experimental.speculative import block_spec_worker as bsw
        from sglang_tpu.models.deepseek_v41 import dspark
        cls = type("W", (bsw.TpuBlockSpecWorker,), {})
        cls.__abstractmethods__ = frozenset()
        w = object.__new__(cls)
        model = types.SimpleNamespace()
        w._draft_runner = types.SimpleNamespace(model=model)
        w._init_draft_verify_tokens()
        assert w._emits_verify_tokens() is False
        assert not hasattr(model, dspark.EMITS_VERIFY_TOKENS_ATTR)
        dspark.greedy_markov_drafts = lambda m, h, i, width: torch.zeros((2, 5), dtype=torch.int64)
        orig = lambda m, i, p, fb: LogitsProcessorOutput(
            next_token_logits=None, hidden_states=torch.ones(10, 4))
        fb = types.SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY,
                                   spec_info=types.SimpleNamespace(draft_token_num=5))
        torch.compiler._is_compiling_flag = True
        out = dspark.dspark_forward(orig, model, torch.zeros(10, dtype=torch.int64),
                                    torch.arange(10), fb)
        torch.compiler._is_compiling_flag = False
        assert type(out) is LogitsProcessorOutput
        assert "sglang_tpu.models.deepseek_v41.draft_verify_tokens" not in sys.modules
        print("FLAG_OFF_UNTOUCHED")
        """
    )
    env = {
        k: v
        for k, v in __import__("os").environ.items()
        if k != "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS"
    }
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=600,
        stdin=subprocess.DEVNULL,
        env=env,
    )
    assert "FLAG_OFF_UNTOUCHED" in proc.stdout, proc.stderr[-3000:]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
