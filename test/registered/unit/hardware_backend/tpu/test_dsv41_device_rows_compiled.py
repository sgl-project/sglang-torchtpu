# SPDX-License-Identifier: Apache-2.0
"""CPU tests: SGLANG_TPU_DSV41_DEVICE_ROWS_COMPILED builds a DSV4.1 spec forward's
position-dependent metadata (_device_row_metadata, non-window) as one compiled op
instead of ~60 deferred eager ops. Through the public entries (the backend's
init_forward_metadata / build_forward_metadata) with the env off vs on: every
field bitwise, the same tensor form and aliasing, the op called once per forward
with canonical inputs only (the compiled-op wrapper copies nothing outside it),
and every serving specialization equal to one the startup precompile's dummy
forward (the real _DummyForwardBatchFields) already compiles.

Off TPU the compiled op runs its function eagerly (compiled_op), so the CPU tests
patch _compiled_rows_device to take the compiled branch."""

import contextlib
import inspect
import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils._pytree import tree_flatten, tree_map

from sglang.srt.compilation.compiled_op import _canonical_tensor, _specialization_key
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.compilation import host_input_mirror, slot_metadata
from sglang_tpu.compilation.decoder_compile_policy import (
    DecoderTpuCompilePolicy,
    _DummyForwardBatchFields,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import attention_backend as ab

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

SLOTS = 12
MAX_CONTEXT = 1 << 16
PAGE = ab.FULL_PAGE_TOKENS
BUCKETS = (1, 2, 4, 8, 16, 32, 64)
TABLE_FIELDS = ("full_pages", "index_pages")


class FB(SimpleNamespace):
    """A ForwardBatch stand-in; like the dataclass, weak-referenceable."""


def _env(name, value):
    return patch.object(tpu_envs, name, SimpleNamespace(get=lambda v=value: v))


def _flags(compiled: bool, **extra):
    """The c4 recipe's flags on this path, plus the env under test."""
    values = dict(
        SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA=True,
        SGLANG_TPU_SPEC_DEVICE_ROWS=True,
        SGLANG_TPU_DSV41_PACKED_METADATA=True,
        SGLANG_TPU_DSV41_PACKED_ROW_UPLOAD=True,
        SGLANG_TPU_DSV41_ROW_LAYOUT_CACHE=True,
        SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES=True,
        SGLANG_TPU_DSV41_VERIFY_SWA_RING=True,
        SGLANG_TPU_DSV41_DEVICE_RING_TABLE=True,
        SGLANG_TPU_DSV41_DEVICE_ROWS_COMPILED=compiled,
    )
    values.update(extra)
    stack = contextlib.ExitStack()
    for k, v in values.items():
        stack.enter_context(_env(k, v))
    stack.enter_context(patch.object(ab, "_compiled_rows_device", return_value=True))
    return stack


@pytest.fixture(autouse=True)
def _fresh():
    host_input_mirror.clear()
    ab._ROW_LAYOUTS.clear()
    ab._COMPILED_ROWS_LOGGED.clear()
    ab._COMPILED_ROWS_WARM.clear()
    ab._COMPILED_ROWS_STATE[:] = [False, 0]
    yield
    host_input_mirror.clear()
    ab._ROW_LAYOUTS.clear()


def _r2t(seed=0):
    rng = random.Random(seed)
    r2t = torch.zeros(SLOTS, MAX_CONTEXT, dtype=torch.int32)
    page = 1
    for s in range(1, SLOTS):
        for p in range(MAX_CONTEXT // PAGE):
            r2t[s, p * PAGE : (p + 1) * PAGE] = torch.arange(
                page * PAGE, (page + 1) * PAGE, dtype=torch.int32
            )
            page += 1 + rng.randrange(2)
    return r2t


R2T = _r2t()

# kind -> (draft backend?, extra flags)
LAYOUTS = {
    "draft_ring": (True, {}),
    "verify_ring_device_table": (False, {}),
    "verify_ring_host_table": (False, dict(SGLANG_TPU_DSV41_DEVICE_RING_TABLE=False)),
    "plain": (None, {}),  # no window, no ring: tables carry the SWA table
}


def _backend(kind, device="cpu"):
    draft = LAYOUTS[kind][0]
    be = object.__new__(ab.DSV41TPUAttnBackend)
    be.device = torch.device(device)
    be.req_to_token = R2T
    be.token_to_kv_pool = SimpleNamespace(
        full_to_swa_index_mapping=None,
        swa_valid_from=(torch.arange(SLOTS, dtype=torch.int64) * 3) if draft else None,
    )
    be.request_window = (
        SimpleNamespace(workspace_first_page=4 + 4 * SLOTS, workspace_pages=64)
        if draft is False
        else None
    )
    be.max_context_len = MAX_CONTEXT
    be.low_ratios = () if draft else ab.LOW_RATIOS
    be._slot_tables = None
    be._idle_metadata_inputs = {}
    be.forward_metadata = None
    be.decoder_replay = False
    be.decoder_low_ratios = ()
    return be


def _spec_batch(
    seq_lens, slots, width, *, pos_dtype=torch.int64, loc_dtype=torch.int32
):
    """A spec draft / verify forward at the bucket, as the workers build it:
    device positions and cache slots, host slots and host length bounds."""
    seq = torch.tensor(seq_lens, dtype=torch.int64)
    positions = (seq[:, None] + torch.arange(width)).reshape(-1)
    loc = torch.stack(
        [
            R2T[s, int(L) : int(L) + width].to(torch.int64)
            if s
            else torch.zeros(width, dtype=torch.int64)
            for s, L in zip(slots, seq)
        ]
    ).reshape(-1)
    return FB(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=len(slots),
        positions=positions.to(pos_dtype),
        out_cache_loc=loc.to(loc_dtype),
        seq_lens_cpu=seq + width,
        extend_seq_lens=None,
        extend_seq_lens_cpu=None,
        extend_prefix_lens_cpu=None,
        req_pool_indices=torch.tensor(slots, dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor(slots, dtype=torch.int64),
        encoder_swa_row_floor=None,
        spec_info=SimpleNamespace(draft_token_num=width),
    )


def _warmup_batch(bs, width, loc_dtype=torch.int32):
    """The startup precompile's dummy TARGET_VERIFY forward (draft block and
    target verify), from the real _DummyForwardBatchFields (DSpark: slot 0)."""
    f = _DummyForwardBatchFields.default(
        bs * width,
        bs,
        False,
        width,
        device="cpu",
        slot=0,
        out_cache_loc_dtype=loc_dtype,
    )
    return FB(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=bs,
        positions=f.positions,
        out_cache_loc=f.out_cache_loc,
        seq_lens_cpu=f.seq_lens_cpu,
        extend_seq_lens=None,
        extend_seq_lens_cpu=None,
        extend_prefix_lens_cpu=None,
        req_pool_indices=f.req_pool_indices,
        req_pool_indices_cpu=f.req_pool_indices_cpu,
        encoder_swa_row_floor=None,
        spec_info=SimpleNamespace(draft_token_num=width),
    )


def _forward(be, fb, prepare=True):
    if prepare:
        bound = int(fb.seq_lens_cpu.max())
        slot_metadata.prepare(be, fb.req_pool_indices_cpu, kv_len_bound=bound)
    be.init_forward_metadata(fb)
    return be.forward_metadata


def _leaves(meta):
    out = {}
    for name in ab._METADATA_INPUT_FIELDS:
        v = getattr(meta, name)
        if isinstance(v, torch.Tensor):
            out[name] = v
        elif isinstance(v, dict):
            for r, lm in v.items():
                for f, t in zip(lm._fields, lm):
                    out[f"{name}.{r}.{f}"] = t
        elif v is not None and hasattr(v, "_fields"):
            for f, t in zip(v._fields, v):
                out[f"{name}.{f}"] = t
    return out


def _form(t):
    base = t._base
    return (
        t.dtype,
        tuple(t.shape),
        t.stride(),
        t.storage_offset(),
        None if base is None else (tuple(base.shape), base.dtype),
    )


def _aliases(leaves):
    names = sorted(leaves)
    ptr = {n: leaves[n].untyped_storage().data_ptr() for n in names}
    return {(a, b) for a in names for b in names if a < b and ptr[a] == ptr[b]}


def _assert_same(a, b):
    la, lb = _leaves(a), _leaves(b)
    assert la.keys() == lb.keys()
    for k in la:
        assert _form(la[k]) == _form(lb[k]), (k, _form(la[k]), _form(lb[k]))
        assert torch.equal(la[k], lb[k]), k
    assert _aliases(la) == _aliases(lb)
    assert list(a.low_ratio) == list(b.low_ratio)  # pytree order


class _Recorder:
    """Stands in for the compiled op: the wrapper's binding and canonicalization,
    the specialization key it would compile, then the same function eagerly."""

    def __init__(self):
        self.keys = []
        self.clones = 0
        self.sig = inspect.signature(ab._row_fields_tensors)

    def __call__(self, *args, **kwargs):
        bound = self.sig.bind(*args, **kwargs)
        bound.apply_defaults()
        raw = tree_flatten((bound.args, bound.kwargs))[0]
        canon_args, canon_kwargs = tree_map(
            _canonical_tensor, (bound.args, bound.kwargs)
        )
        canon = tree_flatten((canon_args, canon_kwargs))[0]
        self.clones += sum(
            1 for r, c in zip(raw, canon) if isinstance(r, torch.Tensor) and r is not c
        )
        self.keys.append(_specialization_key(False, *canon_args, **canon_kwargs))
        return ab._row_fields_tensors(*args, **kwargs)


@contextlib.contextmanager
def _recording():
    rec = _Recorder()
    with patch.object(ab, "_row_fields_op", return_value=rec):
        yield rec


# --------------------------------------------------------------------------
# Bitwise off vs on
# --------------------------------------------------------------------------


@pytest.mark.parametrize("row_cache", [False, True])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("kind", list(LAYOUTS))
def test_fields_bitwise_off_vs_on(kind, packed, row_cache):
    extra = dict(LAYOUTS[kind][1])
    extra.update(
        SGLANG_TPU_DSV41_PACKED_ROW_UPLOAD=packed,
        SGLANG_TPU_DSV41_ROW_LAYOUT_CACHE=row_cache and packed,
    )
    width = 5 if LAYOUTS[kind][0] else 6
    steps = [([4096, 9831, 17, 0], [1, 2, 3, 0])] * 2 + [
        ([4100, 9835, 21, 0], [1, 2, 3, 0])
    ]
    out = {}
    for compiled in (False, True):
        ab._ROW_LAYOUTS.clear()
        be = _backend(kind)
        metas = []
        with _flags(compiled, **extra), _recording() as rec:
            for seq_lens, slots in steps:
                metas.append(_forward(be, _spec_batch(seq_lens, slots, width)))
        out[compiled] = (metas, rec)
    for off, on in zip(out[False][0], out[True][0]):
        _assert_same(off, on)
    assert len(out[True][1].keys) == len(steps) and not out[False][1].keys
    assert out[True][1].clones == 0


@pytest.mark.parametrize("kind", list(LAYOUTS))
def test_on_path_runs_no_traced_build(kind):
    width = 5 if LAYOUTS[kind][0] else 6
    with (
        _flags(True, **LAYOUTS[kind][1]),
        patch.object(ab, "_device_row_fields", side_effect=AssertionError("traced")),
        patch.object(ab, "fused_eager_ops", side_effect=AssertionError("fused")),
    ):
        _forward(_backend(kind), _spec_batch([300, 0], [4, 0], width))


@pytest.mark.parametrize("kind", list(LAYOUTS))
def test_fields_are_own_tensors(kind):
    """As the traced packed build: every row field its own buffer, none a view of
    a layout upload or the batch's tensors; only the slot tables pass through."""
    width = 5 if LAYOUTS[kind][0] else 6
    fb = _spec_batch([300, 700], [4, 5], width)
    batch = {
        fb.positions.untyped_storage().data_ptr(),
        fb.out_cache_loc.untyped_storage().data_ptr(),
    }
    with _flags(True, **LAYOUTS[kind][1]):
        meta = _forward(_backend(kind), fb)
    rows = {
        k: t
        for k, t in _leaves(meta).items()
        if not any(f in k for f in TABLE_FIELDS)
        and not (k == "swa_pages" and kind in ("draft_ring", "plain"))
    }
    ptrs = [t.untyped_storage().data_ptr() for t in rows.values()]
    assert all(t._base is None for t in rows.values())
    assert len(set(ptrs)) == len(ptrs)
    assert not set(ptrs) & batch


def test_request_window_keeps_the_traced_build(caplog):
    """Non-ring request-window forwards (not at c4) stay on the traced build."""
    with (
        _flags(True, SGLANG_TPU_DSV41_VERIFY_SWA_RING=False),
        _recording() as rec,
        caplog.at_level("INFO"),
    ):
        on = _forward(_backend("verify_ring_device_table"), _spec_batch([300], [4], 6))
    with _flags(False, SGLANG_TPU_DSV41_VERIFY_SWA_RING=False):
        off = _forward(_backend("verify_ring_device_table"), _spec_batch([300], [4], 6))
    assert not rec.keys
    _assert_same(off, on)
    assert "site=device_rows_compiled used=False reason=request_window" in caplog.text


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("kind", list(LAYOUTS))
def test_randomized_differential(seed, kind):
    """Random compositions, buckets, lengths (incl. idle padding rows) per step."""
    rng = random.Random(seed)
    width = 5 if LAYOUTS[kind][0] else 6
    steps = []
    for _ in range(12):
        bucket = rng.choice((1, 2, 4, 8))
        live = rng.randrange(0, bucket + 1)
        slots = rng.sample(range(1, SLOTS), live) + [0] * (bucket - live)
        seq = [rng.randrange(0, MAX_CONTEXT - 2 * PAGE) for _ in range(live)]
        steps.append((seq + [0] * (bucket - live), slots))
    metas = {}
    for compiled in (False, True):
        ab._ROW_LAYOUTS.clear()
        be = _backend(kind)
        with _flags(compiled, **LAYOUTS[kind][1]):
            metas[compiled] = [_forward(be, _spec_batch(*s, width)) for s in steps]
    for off, on in zip(metas[False], metas[True]):
        _assert_same(off, on)


def test_engagement_line(caplog):
    with _flags(True), caplog.at_level("INFO"):
        _forward(_backend("draft_ring"), _spec_batch([300], [4], 5))
    # The full specialization: every tensor's shape / dtype / device + layout.
    assert "site=device_rows_compiled used=True positions=((5,)" in caplog.text
    assert "buffers=(((9,), 'torch.int32', 'cpu'),) layout=ring=0;ratios=;" in (
        caplog.text
    )


def test_env_off_never_calls_the_op():
    with _flags(False), patch.object(ab, "_row_fields_op", side_effect=AssertionError):
        _forward(_backend("draft_ring"), _spec_batch([300], [4], 5))


# --------------------------------------------------------------------------
# Compile census: the serving specializations are the precompiled ones
# --------------------------------------------------------------------------


def _family(kind, width, loc_dtype, serving_steps):
    """(warmup keys per bucket, serving keys) through the public entry."""
    warm = {}
    for bs in BUCKETS:
        with _flags(True, **LAYOUTS[kind][1]), _recording() as rec:
            # The precompile's dummy forward: init_forward_metadata, no prepare.
            _forward(_backend(kind), _warmup_batch(bs, width, loc_dtype), prepare=False)
        assert len(rec.keys) == 1 and rec.clones == 0
        warm[bs] = rec.keys[0]
    ab.freeze_compiled_rows()
    be = _backend(kind)
    with _flags(True, **LAYOUTS[kind][1]), _recording() as rec:
        for seq, slots in serving_steps:
            _forward(be, _spec_batch(seq, slots, width, loc_dtype=loc_dtype))
    assert rec.clones == 0
    return warm, rec.keys


@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("kind", list(LAYOUTS))
def test_every_serving_specialization_is_precompiled_fixture(kind, loc_dtype):
    """Fixture-level variant: the dummy layout vs bucket-padded serving batches."""
    rng = random.Random(1)
    width = 5 if LAYOUTS[kind][0] else 6
    steps = []
    for bs in BUCKETS:
        for _ in range(2):
            live = rng.randrange(0, min(bs, SLOTS - 1) + 1)
            slots = rng.sample(range(1, SLOTS), live) + [0] * (bs - live)
            seq = [rng.randrange(0, MAX_CONTEXT - 2 * PAGE) for _ in range(live)]
            steps.append((seq + [0] * (bs - live), slots))
    warm, serving = _family(kind, width, loc_dtype, steps)
    assert len(set(warm.values())) == len(BUCKETS)  # one specialization per bucket
    assert set(serving) == set(warm.values())  # every bucket served, none new


def _policy(draft: bool):
    """The DSpark compile policy (block mixin over the decoder policy), with a
    stub runner: only its real dummy-batch construction is used."""
    from sglang_tpu.experimental.compilation.block_compile_policy import (
        TpuBlockSpecDecodeCompilePolicyMixin,
    )

    cls = type(
        "DSparkPolicy",
        (TpuBlockSpecDecodeCompilePolicyMixin, DecoderTpuCompilePolicy),
        {},
    )
    policy = object.__new__(cls)
    policy.model_runner = SimpleNamespace(
        device=torch.device("cpu"),
        spec_algorithm=SimpleNamespace(is_dspark=lambda: True, name="DSPARK"),
        model_config=SimpleNamespace(model_is_mrope=False),
        is_draft_worker=draft,
        req_to_token_pool=SimpleNamespace(),  # not hybrid: no mamba tracking
        dtype=torch.bfloat16,
    )
    policy.is_draft_worker = draft
    policy.dflash_hidden_size = 8  # the draft dummy's input_embeds width only
    return policy


def _policy_warmup_batch(kind, bs, width):
    """The startup precompile's dummy forward, built by the real policy code
    (_make_dummy_forward_batch: the draft block's and the target verify's)."""
    from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info

    draft = bool(LAYOUTS[kind][0])
    spec_info = (
        make_draft_block_spec_info(draft_token_num=width, device=torch.device("cpu"))
        if draft
        else SimpleNamespace(draft_token_num=width)
    )
    # The DP-wide token-count fields need a published parallel config; the
    # metadata build does not read them.
    with patch(
        "sglang_tpu.compilation.decoder_compile_policy.enable_num_token_non_padded",
        return_value=False,
    ):
        return _policy(draft)._make_dummy_forward_batch(
            bs * width, bs, ForwardMode.TARGET_VERIFY, spec_info=spec_info
        )


def _worker_batch(kind, seq_lens, slots, width):
    """A serving draft / verify forward with the device inputs the workers make:
    VerifyRows from the real select_verify_rows over the step's cache-slot
    candidates (int64, as the worker gathers them), and for the draft block the
    real build_draft_block_inputs over those rows."""
    from sglang_tpu.experimental.speculative.spec_ops import (
        build_draft_block_inputs,
        select_verify_rows,
    )

    fb = _spec_batch(seq_lens, slots, width, loc_dtype=torch.int64)
    pbs = len(slots)
    seq = torch.tensor(seq_lens, dtype=torch.int64)
    candidates = torch.stack(
        [
            R2T[s, int(L) : int(L) + 2 * width].to(torch.int64)
            if s
            else torch.zeros(2 * width, dtype=torch.int64)
            for s, L in zip(slots, seq)
        ]
    )
    rows = select_verify_rows(candidates, seq.clone(), seq.clone(), width)
    if LAYOUTS[kind][0]:
        inputs = build_draft_block_inputs(
            torch.ones(pbs, dtype=torch.int64),
            rows,
            seq,
            torch.tensor([s != 0 for s in slots]),
            7,
            width,
        )
        fb.positions, fb.out_cache_loc = inputs.positions, inputs.cache_locs
        # draft_forward.forward_draft_rows' host extend lists.
        live = sum(1 for s in slots if s)
        fb.extend_prefix_lens_cpu = list(seq_lens[:live]) + [0] * (pbs - live)
        fb.extend_seq_lens_cpu = [width] * live + [0] * (pbs - live)
    else:
        fb.positions, fb.out_cache_loc = rows.flat_positions, rows.flat_cache_locs
    return fb


def _grid_keys(kind, width):
    """{bucket: key} from the real startup grid: the target's
    _precompile_target_verify or the draft's _precompile_draft_block, with
    _run_one reduced to its metadata step (the policy's dummy batch, then the
    backend's init_forward_metadata), the model forward stubbed out."""
    from sglang_tpu.compilation import spec_decode_compile_policy as sdcp

    draft = bool(LAYOUTS[kind][0])
    policy = _policy(draft)
    policy.b_bucketer = SimpleNamespace(buckets=list(BUCKETS))
    policy.draft_token_num = width
    policy.model_runner.model = SimpleNamespace(lm_head=None)
    backend = _backend(kind)
    grid = []

    def run_one(*, num_tokens, bs, mode, spec_info=None, attn_backend=None, **_):
        fb = policy._make_dummy_forward_batch(num_tokens, bs, mode, spec_info=spec_info)
        (attn_backend or backend).init_forward_metadata(fb)
        grid.append(bs)

    policy._run_one = run_one
    with (
        _flags(True, **LAYOUTS[kind][1]),
        _recording() as rec,
        patch.object(sdcp, "get_parallel", lambda: SimpleNamespace(tp_rank=1)),
        patch.object(sdcp, "_get_hbm_usage_mb", lambda: 0),
        patch(
            "sglang_tpu.compilation.decoder_compile_policy.enable_num_token_non_padded",
            return_value=False,
        ),
    ):
        if draft:
            with patch(
                "sglang_tpu.models.deepseek_v41.fused_ep_op.log_draft_programs",
                lambda *a, **k: None,
            ):
                policy._precompile_draft_block(backend, block_width=width)
        else:
            policy.make_verify_spec_info = lambda: SimpleNamespace(
                draft_token_num=width
            )
            policy._distributed_top_k_width = lambda: None
            policy._precompile_target_verify()
    assert grid == list(BUCKETS), grid  # the grid warms every bucket once
    assert len(rec.keys) == len(BUCKETS) and rec.clones == 0
    return dict(zip(grid, rec.keys))


@pytest.mark.parametrize("kind", ["draft_ring", "verify_ring_device_table"])
def test_every_serving_specialization_is_precompiled(kind):
    """The c4 draft block and target verify: the real startup grid
    (_precompile_draft_block / _precompile_target_verify over the policy's dummy
    batches) gives one specialization per bucket; serving forwards built from the
    workers' device inputs, at every bucket and random compositions, each call the
    op exactly once with their bucket's warm key, and the wrapper copies nothing."""
    rng = random.Random(2)
    width = 5 if LAYOUTS[kind][0] else 6
    warm = _grid_keys(kind, width)
    assert len(set(warm.values())) == len(BUCKETS)
    ab.freeze_compiled_rows()  # warmup complete: unwarmed keys would trace
    be = _backend(kind)
    served = set()
    with _flags(True, **LAYOUTS[kind][1]), _recording() as rec:
        for bs in BUCKETS:
            for _ in range(2):
                live = rng.randrange(0, min(bs, SLOTS - 1) + 1)
                slots = rng.sample(range(1, SLOTS), live) + [0] * (bs - live)
                seq = [rng.randrange(0, MAX_CONTEXT - 2 * PAGE) for _ in range(live)]
                if _ == 1:  # long contexts: past the SWA ring many times over
                    seq = [MAX_CONTEXT - 2 * PAGE - 1 - i for i in range(live)]
                before = len(rec.keys)
                _forward(be, _worker_batch(kind, seq + [0] * (bs - live), slots, width))
                assert len(rec.keys) == before + 1, bs  # exactly one op call
                served.add(rec.keys[-1])
                assert rec.keys[-1] == warm[bs], bs
    assert rec.clones == 0
    assert served == set(warm.values())
    assert ab._COMPILED_ROWS_STATE[1] == 0  # no serving forward fell back


def _on_meta(fb):
    """The batch's device tensors on "meta", the stand-in device: an upload there
    makes a new storage, as on TPU (on CPU, .to("cpu") returns the tensor itself,
    so two host fields that are one tensor would alias after the "upload")."""
    for name in ("positions", "out_cache_loc", "req_pool_indices"):
        setattr(fb, name, getattr(fb, name).to("meta"))
    return fb


def _lifted_structure(meta):
    """What the compiled forward sees of the metadata under LIFT_PACKED_VIEWS:
    the lifted view specs, the bases' form, and every remaining leaf's form."""
    values, bases, specs = ab._lifted_inputs(meta)
    leaves, treedef = tree_flatten(values)
    groups: dict = {}
    alias = tuple(
        groups.setdefault(t.untyped_storage()._cdata, len(groups))
        for t in [*leaves, *bases]
        if isinstance(t, torch.Tensor)
    )
    return (
        str(treedef),
        tuple(specs),
        tuple((tuple(b.shape), b.dtype) for b in bases),
        tuple(_form(t) if isinstance(t, torch.Tensor) else t for t in leaves),
        alias,  # which leaves / bases share storage
    )


@pytest.mark.parametrize("bs", BUCKETS)
@pytest.mark.parametrize("kind", ["draft_ring", "verify_ring_device_table"])
def test_idle_rank_host_build_matches_the_compiled_input_form(kind, bs):
    """An idle DP rank builds the same forward's metadata on the host (its rows
    are host-mirrored), and runs the same compiled forward: under
    LIFT_PACKED_VIEWS its lifted inputs must have the structure of the busy
    rank's compiled-op build, as they have with the traced build."""
    width = 5 if LAYOUTS[kind][0] else 6
    live = min(bs, 3)
    slots = [1, 2, 3][:live] + [0] * (bs - live)
    seq = [300, 700, 1100][:live] + [0] * (bs - live)
    extra = dict(LAYOUTS[kind][1], SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS=True)
    out = {}
    for compiled in (False, True):
        with _flags(compiled, **extra), _recording() as rec:
            out[("busy", compiled)] = _lifted_structure(
                _forward(
                    _backend(kind, "meta"),
                    _on_meta(_worker_batch(kind, seq, slots, width)),
                )
            )
            assert len(rec.keys) == int(compiled)
            idle = _worker_batch(kind, [0] * bs, [0] * bs, width)
            # Host mirrors as the idle step records them (slots: _record_device_slots).
            mirrored = ("positions", "out_cache_loc", "req_pool_indices")
            host = {n: getattr(idle, n).clone() for n in mirrored}
            idle = _on_meta(idle)
            for name, t in host.items():
                host_input_mirror.record_upload(idle, name, t, getattr(idle, name))
            with patch.object(ab, "in_idle_step", return_value=True):
                be = _backend(kind, "meta")
                be.init_forward_metadata(idle)
            assert len(rec.keys) == int(compiled)  # the idle rank skips the op
            out[("idle", compiled)] = _lifted_structure(be.forward_metadata)
    assert out[("busy", True)] == out[("busy", False)]
    assert out[("idle", True)] == out[("idle", False)] == out[("busy", True)]


# --------------------------------------------------------------------------
# Only warmed modes and keys: no serving-time compile
# --------------------------------------------------------------------------


def test_non_verify_forward_never_takes_the_op():
    """Only TARGET_VERIFY forwards (draft block, target verify) are warmed: a
    non-window forward in another mode reaching the device-row build keeps the
    traced path (no specialization added), with the traced build's fields."""
    out = {}
    for compiled in (False, True):
        ab._ROW_LAYOUTS.clear()
        be = _backend("draft_ring")
        with _flags(compiled), _recording() as rec:
            slot_metadata.prepare(be, torch.tensor([4, 0]), kv_len_bound=306)
            fb = _spec_batch([300, 0], [4, 0], 5)
            tables = be._slot_tables
            fb.forward_mode = ForwardMode.EXTEND  # e.g. a prefill / extend forward
            fb.extend_seq_lens = torch.tensor([5, 0], dtype=torch.int32)
            fb.extend_seq_lens_cpu = [5, 0]
            fb.extend_prefix_lens_cpu = [300, 0]
            out[compiled] = ab._device_row_metadata(
                fb,
                req_pool_indices=fb.req_pool_indices_cpu,
                tables=tables,
                request_window=None,
                swa_ring_valid_from=be.token_to_kv_pool.swa_valid_from,
                device=torch.device("cpu"),
            )
        assert not rec.keys
    assert not ab._COMPILED_ROWS_WARM
    _assert_same(out[False], out[True])


def test_extend_through_the_public_entry_never_takes_the_op():
    with _flags(True), _recording() as rec:
        be = _backend("verify_ring_device_table")
        fb = _spec_batch([300], [4], 6)
        fb.forward_mode = ForwardMode.EXTEND
        fb.spec_info = None
        fb.extend_seq_lens = torch.tensor([6], dtype=torch.int32)
        fb.extend_seq_lens_cpu = [6]
        fb.extend_prefix_lens_cpu = [300]
        be.init_forward_metadata(fb)
    assert not rec.keys


@pytest.mark.parametrize("kind", ["draft_ring", "verify_ring_device_table"])
def test_unwarmed_bucket_after_freeze_takes_the_traced_build(kind, caplog):
    """After warmup completes, a specialization not compiled at startup (here an
    unwarmed bucket) takes the traced build: no op call, bitwise the traced
    fields, a warning; warmed keys keep using the op."""
    width = 5 if LAYOUTS[kind][0] else 6
    be = _backend(kind)
    batch = _spec_batch([300, 700, 0, 0], [4, 5, 0, 0], width, loc_dtype=torch.int64)
    batch_ptrs = {
        batch.positions.untyped_storage().data_ptr(),
        batch.out_cache_loc.untyped_storage().data_ptr(),
    }
    with _flags(True, **LAYOUTS[kind][1]), _recording() as rec:
        for bs in (1, 2):  # startup warms only these
            _forward(be, _warmup_batch(bs, width, torch.int64), prepare=False)
        ab.freeze_compiled_rows()
        warmed = len(rec.keys)
        with caplog.at_level("WARNING"):
            on = _forward(be, batch)
        assert len(rec.keys) == warmed  # the op was not called
        # A warmed bucket (same dtypes as the warmup's) still takes the op.
        _forward(be, _spec_batch([300, 0], [4, 0], width, loc_dtype=torch.int64))
        assert len(rec.keys) == warmed + 1
    ab._ROW_LAYOUTS.clear()
    with _flags(False, **LAYOUTS[kind][1]):
        off = _forward(
            _backend(kind),
            _spec_batch([300, 700, 0, 0], [4, 5, 0, 0], width, loc_dtype=torch.int64),
        )
    _assert_same(off, on)
    # The traced fallback's row fields: own buffers, none the batch's tensors.
    rows = {
        k: t
        for k, t in _leaves(on).items()
        if not any(f in k for f in TABLE_FIELDS)
        and not (k == "swa_pages" and kind == "draft_ring")
    }
    assert all(t._base is None and t.storage_offset() == 0 for t in rows.values())
    assert all(t.is_contiguous() for t in rows.values())
    ptrs = [t.untyped_storage().data_ptr() for t in rows.values()]
    assert len(set(ptrs)) == len(ptrs)
    assert set(ptrs).isdisjoint(batch_ptrs)
    assert ab._COMPILED_ROWS_STATE[1] == 1
    assert "used=False reason=unwarmed" in caplog.text
    assert len(ab._COMPILED_ROWS_WARM) == 2


def test_unwarmed_layout_after_freeze_takes_the_traced_build():
    """A packed-buffer layout not seen at startup (here the unpacked row upload:
    other buffers) also takes the traced build after the freeze."""
    width = 6
    kind = "verify_ring_device_table"
    with _flags(True), _recording() as rec:
        _forward(_backend(kind), _warmup_batch(2, width, torch.int64), prepare=False)
        ab.freeze_compiled_rows()
        warmed = len(rec.keys)
    ab._ROW_LAYOUTS.clear()
    with (
        _flags(
            True,
            SGLANG_TPU_DSV41_PACKED_ROW_UPLOAD=False,
            SGLANG_TPU_DSV41_ROW_LAYOUT_CACHE=False,
        ),
        _recording() as rec2,
    ):
        on = _forward(
            _backend(kind), _spec_batch([300, 0], [4, 0], width, loc_dtype=torch.int64)
        )
    assert not rec2.keys and len(rec.keys) == warmed
    with _flags(
        False,
        SGLANG_TPU_DSV41_PACKED_ROW_UPLOAD=False,
        SGLANG_TPU_DSV41_ROW_LAYOUT_CACHE=False,
    ):
        off = _forward(
            _backend(kind), _spec_batch([300, 0], [4, 0], width, loc_dtype=torch.int64)
        )
    _assert_same(off, on)
    assert ab._COMPILED_ROWS_STATE[1] == 1


def test_warmed_key_matches_compiled_op_specialization():
    """The warmed-set key distinguishes exactly what compiled_op's specialization
    key does for this op: shapes, dtypes, devices (str(device), so tpu:0 vs tpu:1)
    and the layout string."""
    from sglang.srt.compilation.compiled_op import _specialization_key

    def keys(positions, locs, buffers, layout):
        return (
            ab._compiled_rows_key(positions, locs, buffers, layout),
            _specialization_key(False, positions, locs, buffers, layout),
        )

    p, l, b = (
        torch.zeros(6, dtype=torch.int64),
        torch.zeros(6, dtype=torch.int64),
        (torch.zeros(10, dtype=torch.int32),),
    )
    base = keys(p, l, b, "ring=0;ratios=")
    variants = [
        keys(torch.zeros(12, dtype=torch.int64), l, b, "ring=0;ratios="),
        keys(p, l.to(torch.int32), b, "ring=0;ratios="),
        keys(p, l, (torch.zeros(11, dtype=torch.int32),), "ring=0;ratios="),
        keys(p, l, b, "ring=8;ratios="),
        keys(p.to("meta"), l, b, "ring=0;ratios="),
    ]
    for ours, theirs in variants:
        assert (ours != base[0]) and (theirs != base[1])
    assert keys(p.clone(), l.clone(), (b[0].clone(),), "ring=0;ratios=") == base
    assert ab._tensor_sig(p)[2] == str(p.device)
    # Device index (CPU torch has no indexed TPU / meta devices: a stand-in).
    on = [
        SimpleNamespace(shape=(6,), dtype=torch.int64, device=f"tpu:{i}")
        for i in (0, 1)
    ]
    assert ab._tensor_sig(on[0]) != ab._tensor_sig(on[1])
    assert ab._tensor_sig(on[1])[2] == "tpu:1"


def test_block_spec_worker_freezes_at_the_end_of_its_startup_warmups():
    """TpuBlockSpecWorker.init_cuda_graphs (after the target-verify and draft-block
    precompile, before serving) freezes the compiled rows."""
    from sglang_tpu.experimental.speculative import block_spec_worker as bsw

    worker = object.__new__(bsw.TpuBlockSpecWorker)
    worker._sampled_drafts = False
    worker._dp_attention = False
    names = [n for n in dir(bsw.TpuBlockSpecWorker) if n.startswith("_warmup_")]
    seen = []

    def still_open(*_):
        # Runs during the parent init (target / draft precompile) and the block
        # warmups: the rows must not be frozen yet.
        assert not ab._COMPILED_ROWS_STATE[0]
        seen.append(1)

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(bsw.TpuSpecWorker, "init_cuda_graphs", still_open)
        )
        for n in names:
            stack.enter_context(patch.object(bsw.TpuBlockSpecWorker, n, still_open))
        stack.enter_context(
            patch.object(bsw, "get_parallel", lambda: SimpleNamespace(pp_size=1))
        )
        stack.enter_context(
            patch.object(bsw, "snapshot_recompilation_baseline", still_open)
        )
        assert not ab._COMPILED_ROWS_STATE[0]
        bsw.TpuBlockSpecWorker.init_cuda_graphs(worker)
    assert len(seen) >= 3  # parent init, warmups, baseline snapshot all ran first
    assert ab._COMPILED_ROWS_STATE[0]


def test_freeze_comes_from_warmup_complete():
    """TpuPlatform.on_warmup_complete freezes the compiled rows."""
    from sglang_tpu import tpu_platform

    platform = object.__new__(tpu_platform.TpuSRTPlatform)
    exec_ctx = SimpleNamespace(graph=SimpleNamespace(enable_torch_compile=False))
    with (
        patch("sglang.srt.runtime_context.get_exec", return_value=exec_ctx),
        patch(
            "sglang_tpu.compilation.recompilation_checker.maybe_enable_site_tracing",
            lambda: None,
        ),
    ):
        platform.on_warmup_complete()
    assert ab._COMPILED_ROWS_STATE[0]


def test_lift_layout_keeps_a_view_of_another_dtype_whole():
    """A view whose 1-D base has another dtype is not lifted (offsets and the
    slice would be in the base's units): it goes in as itself."""

    class View:  # a contiguous int16 view of an int32 upload, offset 4
        dtype = torch.int16
        shape = (4,)
        _base = torch.zeros(16, dtype=torch.int32)

        def is_contiguous(self):
            return True

        def storage_offset(self):
            return 4

    view = View()
    buffers, layout = ab._lift_layout(
        {"query_start_loc": view}, ring_columns=0, ratios=()
    )
    assert buffers[0] is view and "query_start_loc@0+0:4" in layout
    same = torch.zeros(16, dtype=torch.int32)[4:8]
    buffers, layout = ab._lift_layout(
        {"query_start_loc": same}, ring_columns=0, ratios=()
    )
    assert buffers[0] is same._base and "query_start_loc@0+4:4" in layout


@pytest.mark.parametrize(
    "graph, device, want",
    [
        (dict(enable_torch_compile=True, tpu_compile_tracer="direct"), "tpu", True),
        (dict(enable_torch_compile=True, tpu_compile_tracer="dynamo"), "tpu", False),
        (dict(enable_torch_compile=False, tpu_compile_tracer="direct"), "tpu", False),
        (dict(enable_torch_compile=True, tpu_compile_tracer="direct"), "cpu", False),
    ],
)
def test_compiled_path_needs_tpu_compile_with_the_direct_tracer(graph, device, want):
    """The warmed-key set models direct_compile's specialization: without torch
    compile or with another tracer (Dynamo guards), the traced build serves."""
    fb = SimpleNamespace(positions=SimpleNamespace(device=SimpleNamespace(type=device)))
    exec_ctx = SimpleNamespace(graph=SimpleNamespace(**graph))
    with patch("sglang.srt.runtime_context.get_exec", return_value=exec_ctx):
        assert ab._compiled_rows_device(fb) is want


def test_a_new_backend_reopens_the_compiled_rows():
    """A backend built after a freeze (a new engine in the same process) warms
    again before it serves: its construction reopens the compiled rows."""
    ab.freeze_compiled_rows()
    assert ab._COMPILED_ROWS_STATE[0]

    class Stop(Exception):
        pass

    class Runner:
        @property
        def model_config(self):
            raise Stop

    with pytest.raises(Stop):
        ab.DSV41TPUAttnBackend(Runner())
    assert not ab._COMPILED_ROWS_STATE[0]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
