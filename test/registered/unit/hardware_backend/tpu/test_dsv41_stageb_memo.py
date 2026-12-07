# SPDX-License-Identifier: Apache-2.0
"""CPU tests: SGLANG_TPU_DSV41_STAGEB_MEMO reuses a DSpark draft / verify forward's
device-row plan (matched slot tables, row layout and upload, the row op's lifted
inputs and specialization) across steps.

Through the public entries in the spec worker's order (block_spec_worker
_forward_draft_block, base_spec_worker.verify): slot_metadata.prepare of both
backends, the draft backend's init_forward_metadata on the draft block batch,
prepare(reuse=True) of the target, the target's init_forward_metadata on the
verify batch; idle steps under idle_step(). The batches carry the device rows
the workers build (real select_verify_rows / build_draft_block_inputs). The
c4 switches on this path are on in both arms (device rows compiled, row layout
cache, packed uploads, bounded and cached slot tables, verify SWA ring with the
device ring table).

- flag off: the memo is never consulted;
- flag on: every metadata field bitwise equal to the flag-off build (dtype,
  shape, strides, offset, base, aliasing) over randomized multi-step sequences
  with appends, page boundaries, ring slides, retraction, slot reuse (ABA, with
  and without the same pages), bucket changes, idle <-> busy and extends in
  between; the row op's specialization keys are the same list (no new compile)
  and every serving key is one the warmup grid compiled (frozen);
- invalidation: each guard (tables object, written tables / uploads, ring floors,
  KV-length bound, unwarmed key, check modes) sends the forward to the full
  build; a mutation check shows the differential catches a dropped guard;
- STAGEB_MEMO_CHECK_EVERY re-derives hits and raises on a corrupted plan;
- engagement line;
- a host microbench (``-k microbench -s``) prints init_forward_metadata us off/on.

Off TPU the compiled op runs its function eagerly (compiled_op), so the tests
patch _compiled_rows_device to take the compiled branch, and record the op's
binding / canonicalization / specialization key as the device_rows_compiled
tests do."""

import contextlib
import inspect
import os
import random
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils._pytree import tree_map

from sglang.srt.compilation.compiled_op import _canonical_tensor, _specialization_key
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.compilation import host_input_mirror, slot_metadata
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative.idle_step import idle_step
from sglang_tpu.models.deepseek_v41 import attention_backend as ab

register_tpu_ci(est_time=40, suite="stage-a-test-tpu-unit", chips=1)

SLOTS = 12
MAX_CONTEXT = 1 << 15
PAGE = ab.FULL_PAGE_TOKENS
POOL_PAGES = SLOTS * MAX_CONTEXT // PAGE * 2
DRAFT_W, VERIFY_W = 5, 6
BUCKETS = (1, 2, 4)
WINDOW = 2 * VERIFY_W  # the worker's _slot_kv_len_bound margin


class FB(SimpleNamespace):
    """A ForwardBatch stand-in; like the dataclass, weak-referenceable."""


def _env(name, value):
    return patch.object(tpu_envs, name, SimpleNamespace(get=lambda v=value: v))


C4_FLAGS = dict(
    SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA=True,
    SGLANG_TPU_SPEC_DEVICE_ROWS=True,
    SGLANG_TPU_DSV41_PACKED_METADATA=True,
    SGLANG_TPU_DSV41_PACKED_ROW_UPLOAD=True,
    SGLANG_TPU_DSV41_ROW_LAYOUT_CACHE=True,
    SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES=True,
    SGLANG_TPU_DSV41_VERIFY_SWA_RING=True,
    SGLANG_TPU_DSV41_DEVICE_RING_TABLE=True,
    SGLANG_TPU_DSV41_DEVICE_ROWS_COMPILED=True,
    SGLANG_TPU_DSV41_SLOT_TABLE_CACHE=True,
    SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS=True,
)


def _flags(memo: bool, **extra):
    values = dict(C4_FLAGS, SGLANG_TPU_DSV41_STAGEB_MEMO=memo)
    values.update(extra)
    stack = contextlib.ExitStack()
    for k, v in values.items():
        stack.enter_context(_env(k, v))
    stack.enter_context(patch.object(ab, "_compiled_rows_device", return_value=True))
    return stack


def _reset():
    host_input_mirror.clear()
    ab._ROW_LAYOUTS.clear()
    ab._COMPILED_ROWS_LOGGED.clear()
    ab._COMPILED_ROWS_WARM.clear()
    ab._COMPILED_ROWS_STATE[:] = [False, 0]
    for k in ("hit", "miss", "bypass", "checked"):
        ab._STAGEB_MEMO_STATS[k] = 0
    ab._STAGEB_MEMO_STATS["logged_hit"] = False


@pytest.fixture(autouse=True)
def _fresh():
    _reset()
    yield
    _reset()


class _Recorder:
    """Stands in for the compiled row op: the wrapper's binding and
    canonicalization, the specialization key it would compile, then the same
    function eagerly."""

    def __init__(self):
        self.keys = []
        self.sig = inspect.signature(ab._row_fields_tensors)

    def __call__(self, *args, **kwargs):
        bound = self.sig.bind(*args, **kwargs)
        bound.apply_defaults()
        a, k = tree_map(_canonical_tensor, (bound.args, bound.kwargs))
        self.keys.append(_specialization_key(False, *a, **k))
        return ab._row_fields_tensors(*args, **kwargs)


@contextlib.contextmanager
def _recording():
    rec = _Recorder()
    with patch.object(ab, "_row_fields_op", return_value=rec):
        yield rec


# --------------------------------------------------------------------------
# A rank's request pool: slots, pages, ring floors (the scheduler's side)
# --------------------------------------------------------------------------


class Pool:
    """req_to_token and the draft ring floors, written in place as the scheduler
    and the spec worker do (allocation, extend, retraction, slot reuse)."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.r2t = torch.zeros(SLOTS, MAX_CONTEXT, dtype=torch.int32)
        self.valid_from = torch.zeros(SLOTS, dtype=torch.int64)
        self.seq = {}  # slot -> committed length
        self.next_page = 1

    def _pages(self, slot, start, stop):
        """Allocate fresh pages for positions [start, stop) of ``slot``."""
        for p in range(start // PAGE * PAGE, min(stop, MAX_CONTEXT), PAGE):
            if self.r2t[slot, p] != 0:
                continue  # allocated (page 0 is the null page)
            page = self.next_page
            self.next_page = 1 + (self.next_page + self.rng.randrange(1, 3)) % (
                POOL_PAGES - 1
            )
            self.r2t[slot, p : p + PAGE] = torch.arange(
                page * PAGE, (page + 1) * PAGE, dtype=torch.int32
            )

    def admit(self, slot, length, *, same_pages_as=None):
        """A request takes ``slot`` with ``length`` prefilled tokens (an extend)."""
        if same_pages_as is not None:
            self.r2t[slot] = same_pages_as
        else:
            self.r2t[slot].zero_()
            self._pages(slot, 0, length + 2 * WINDOW)
        self.seq[slot] = length
        # set_swa_valid_from: the ring rows before it belong to the old owner.
        self.valid_from[torch.tensor([slot])] = torch.tensor([length])

    def retract(self, slot):
        self.seq.pop(slot)
        self.r2t[slot].zero_()

    def advance(self, slot, accepted):
        self._pages(slot, self.seq[slot], self.seq[slot] + accepted + 2 * WINDOW)
        self.seq[slot] += accepted


def _backend(pool, draft):
    be = object.__new__(ab.DSV41TPUAttnBackend)
    be.device = torch.device("cpu")
    be.req_to_token = pool.r2t
    be.token_to_kv_pool = SimpleNamespace(
        full_to_swa_index_mapping=None,
        swa_valid_from=pool.valid_from if draft else None,
    )
    be.request_window = (
        None
        if draft
        else SimpleNamespace(workspace_first_page=4 + 4 * SLOTS, workspace_pages=64)
    )
    be.max_context_len = MAX_CONTEXT
    be.low_ratios = () if draft else ab.LOW_RATIOS
    be._slot_tables = None
    be._idle_metadata_inputs = {}
    be.forward_metadata = None
    be.decoder_replay = False
    be.decoder_low_ratios = ()
    return be


class _MaxLen:
    def is_max_len(self):
        return True


def _spec_batch(pool, slots, width, *, draft):
    """The worker's draft block / verify forward at the bucket: device rows from
    the real select_verify_rows (and build_draft_block_inputs for the draft),
    host slots, host length bounds."""
    from sglang_tpu.experimental.speculative.spec_ops import (
        build_draft_block_inputs,
        select_verify_rows,
    )

    seq = torch.tensor([pool.seq.get(s, 0) if s else 0 for s in slots])
    candidates = torch.stack(
        [
            pool.r2t[s, int(L) : int(L) + 2 * width].to(torch.int64)
            if s
            else torch.zeros(2 * width, dtype=torch.int64)
            for s, L in zip(slots, seq)
        ]
    )
    rows = select_verify_rows(candidates, seq.clone(), seq.clone(), width)
    if draft:
        inputs = build_draft_block_inputs(
            torch.ones(len(slots), dtype=torch.int64),
            rows,
            seq,
            torch.tensor([s != 0 for s in slots]),
            7,
            width,
        )
        positions, loc = inputs.positions, inputs.cache_locs
    else:
        positions, loc = rows.flat_positions, rows.flat_cache_locs
    return FB(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=len(slots),
        positions=positions,
        out_cache_loc=loc,
        seq_lens_cpu=seq + width,
        extend_seq_lens=None,
        extend_seq_lens_cpu=None,
        extend_prefix_lens_cpu=None,
        req_pool_indices=torch.tensor(slots, dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor(slots, dtype=torch.int64),
        encoder_swa_row_floor=None,
        spec_info=SimpleNamespace(draft_token_num=width),
        dp_padding_mode=_MaxLen(),
        global_num_tokens_cpu=[len(slots) * width] * 8,
    )


def _bound(pool, slots):
    return max([pool.seq.get(s, 0) for s in slots if s] or [0]) + WINDOW


def _step(pool, draft_be, target_be, slots):
    """One busy spec step's metadata builds, in the worker's order."""
    host = torch.tensor(slots, dtype=torch.int64)
    bound = _bound(pool, slots)
    for be in (draft_be, target_be):
        slot_metadata.prepare(be, host, kv_len_bound=bound)
    draft_be.init_forward_metadata(_spec_batch(pool, slots, DRAFT_W, draft=True))
    draft_meta = draft_be.forward_metadata
    slot_metadata.prepare(target_be, host, reuse=True, kv_len_bound=bound)
    target_be.init_forward_metadata(_spec_batch(pool, slots, VERIFY_W, draft=False))
    return draft_meta, target_be.forward_metadata


def _idle(draft_be, target_be, bucket):
    """An idle DP rank's step: all-padding rows at the bucket."""
    pool = SimpleNamespace(seq={}, r2t=draft_be.req_to_token)
    slots = [0] * bucket
    with idle_step():
        draft_be.init_forward_metadata(_spec_batch(pool, slots, DRAFT_W, draft=True))
        target_be.init_forward_metadata(_spec_batch(pool, slots, VERIFY_W, draft=False))
    return draft_be.forward_metadata, target_be.forward_metadata


# --------------------------------------------------------------------------
# Randomized scenario: one event list, replayed per arm on its own pool
# --------------------------------------------------------------------------


def _events(seed, steps=60):
    """A rank's event list: admit / retract / reuse / advance / idle / bucket."""
    rng = random.Random(seed)
    ev = []
    live = []
    for _ in range(steps):
        r = rng.random()
        free = [s for s in range(1, SLOTS) if s not in live]
        if (not live or r < 0.08) and free and len(live) < max(BUCKETS):
            slot = rng.choice(free)
            # A long context near a page boundary, or a short one.
            length = rng.choice((rng.randrange(PAGE, MAX_CONTEXT // 2), 250, 512 - 3))
            ev.append(("admit", slot, length))
            live.append(slot)
        elif r < 0.12 and live:
            slot = rng.choice(live)
            ev.append(("retract", slot))
            live.remove(slot)
        elif r < 0.16 and live:
            # ABA: the slot's request finishes and a new one takes the slot,
            # half the time on the very same pages (a prefix-cache hit).
            slot = rng.choice(live)
            ev.append(("reuse", slot, rng.randrange(PAGE, MAX_CONTEXT // 2), r < 0.14))
        elif r < 0.20:
            ev.append(("idle", rng.choice(BUCKETS)))
            continue
        for slot in live:
            ev.append(("advance", slot, rng.randrange(1, VERIFY_W + 1)))
        if live:
            bucket = min(b for b in BUCKETS if b >= len(live))
            if rng.random() < 0.2:  # a DP peer moves the bucket up
                bucket = max(BUCKETS)
            order = list(live)
            ev.append(("step", order + [0] * (bucket - len(order))))
    return ev


def _replay(events, memo, seed=0, **extra):
    """Run ``events`` on a fresh pool and backend pair; every forward's metadata
    and the row op's specialization keys."""
    _reset()
    pool = Pool(seed)
    draft_be, target_be = _backend(pool, True), _backend(pool, False)
    metas = []
    with _flags(memo, **extra), _recording() as rec:
        for e in events:
            kind = e[0]
            if kind == "admit":
                pool.admit(e[1], e[2])
            elif kind == "retract":
                pool.retract(e[1])
            elif kind == "reuse":
                old = pool.r2t[e[1]].clone()
                pool.retract(e[1])
                pool.admit(e[1], e[2], same_pages_as=old if e[3] else None)
            elif kind == "advance":
                pool.advance(e[1], e[2])
            elif kind == "idle":
                metas.extend(_idle(draft_be, target_be, e[1]))
            elif kind == "step":
                metas.extend(_step(pool, draft_be, target_be, e[1]))
    return metas, rec.keys, dict(ab._STAGEB_MEMO_STATS)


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


def _assert_same(a, b, where=""):
    la, lb = _leaves(a), _leaves(b)
    assert la.keys() == lb.keys(), where
    for k in la:
        assert _form(la[k]) == _form(lb[k]), (where, k)
        assert torch.equal(la[k], lb[k]), (where, k)
    assert _aliases(la) == _aliases(lb), where
    assert list(a.low_ratio) == list(b.low_ratio), where
    assert a.tail_rows == b.tail_rows and a.engram is None and b.engram is None


def _assert_runs_equal(off, on):
    (m_off, k_off, _), (m_on, k_on, _) = off, on
    assert len(m_off) == len(m_on)
    for i, (a, b) in enumerate(zip(m_off, m_on)):
        _assert_same(a, b, where=f"forward {i}")
    # The same row-op calls with the same specializations, in order.
    assert k_off == k_on


# --------------------------------------------------------------------------
# Off is inert
# --------------------------------------------------------------------------


def test_flag_off_never_consults_the_memo():
    boom = AssertionError("memo consulted with the flag off")
    with (
        patch.object(ab, "_stageb_key", side_effect=boom),
        patch.object(
            ab.DSV41TPUAttnBackend, "_memo_forward_metadata", side_effect=boom
        ),
    ):
        metas, keys, stats = _replay(_events(0, 30), memo=False)
    assert metas and keys
    assert stats["hit"] == stats["miss"] == stats["bypass"] == 0


# --------------------------------------------------------------------------
# Bitwise over randomized multi-step sequences
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_randomized_bitwise_off_vs_on(seed):
    events = _events(seed)
    off = _replay(events, memo=False, seed=seed)
    on = _replay(events, memo=True, seed=seed)
    _assert_runs_equal(off, on)
    stats = on[2]
    assert stats["hit"] > 0 and stats["miss"] > 0


def test_steady_request_hits_between_page_boundaries():
    """One request appending 4 tokens per step: the plan is rebuilt only when the
    bounded tables gain a page (every 256 tokens), else reused."""
    events = [("admit", 3, 160_000 % (MAX_CONTEXT // 2))]
    for _ in range(130):
        events += [("advance", 3, 4), ("step", [3])]
    off = _replay(events, memo=False)
    on = _replay(events, memo=True)
    _assert_runs_equal(off, on)
    stats = on[2]
    # 2 forwards per step; a page boundary every 64 steps costs one miss each.
    assert stats["miss"] <= 2 * (2 + 130 * 4 // PAGE + 1)
    assert stats["hit"] >= 2 * 130 - stats["miss"]


def test_extend_in_between_is_not_memoized():
    """An EXTEND forward between spec steps takes the full build (bypass) and the
    next spec step's plan still matches the full build."""
    events = [("admit", 2, 1000)]
    for _ in range(5):
        events += [("advance", 2, 3), ("step", [2])]
    off = _replay(events, memo=False)
    _reset()
    pool = Pool(0)
    draft_be, target_be = _backend(pool, True), _backend(pool, False)
    with _flags(True), _recording():
        on_metas = []
        pool.admit(2, 1000)
        for i in range(5):
            pool.advance(2, 3)
            on_metas.extend(_step(pool, draft_be, target_be, [2]))
            if i == 2:
                # A prefill chunk of another request on the draft backend (host
                # build, ring): the memo is bypassed, the plan survives.
                pool.admit(5, 300)
                ext = FB(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=1,
                    positions=torch.arange(256, 300),
                    out_cache_loc=pool.r2t[5, 256:300].to(torch.int64),
                    seq_lens_cpu=torch.tensor([300]),
                    extend_seq_lens=torch.tensor([44]),
                    extend_seq_lens_cpu=[44],
                    extend_prefix_lens_cpu=[256],
                    req_pool_indices=torch.tensor([5]),
                    req_pool_indices_cpu=torch.tensor([5]),
                    encoder_swa_row_floor=None,
                    spec_info=None,
                )
                bypass = ab._STAGEB_MEMO_STATS["bypass"]
                draft_be.init_forward_metadata(ext)
                assert ab._STAGEB_MEMO_STATS["bypass"] == bypass + 1
    for i, (a, b) in enumerate(zip(off[0], on_metas)):
        _assert_same(a, b, where=f"forward {i}")


def test_every_serving_specialization_was_warmed():
    """Warm the startup grid (the precompile's dummy batch per bucket, through
    init_forward_metadata), freeze, then serve with the memo: no unwarmed
    fallback, and every serving key is a warmed one."""
    from sglang_tpu.compilation.decoder_compile_policy import _DummyForwardBatchFields

    _reset()
    pool = Pool(3)
    warm = set()
    with _flags(True), _recording() as rec:
        for draft, width in ((True, DRAFT_W), (False, VERIFY_W)):
            for bs in BUCKETS:
                f = _DummyForwardBatchFields.default(
                    bs * width,
                    bs,
                    False,
                    width,
                    device="cpu",
                    slot=0,
                    out_cache_loc_dtype=torch.int64,
                )
                fb = FB(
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
                _backend(pool, draft).init_forward_metadata(fb)
        warm = set(rec.keys)
    ab.freeze_compiled_rows()
    events = _events(11)
    pool = Pool(11)
    draft_be, target_be = _backend(pool, True), _backend(pool, False)
    with _flags(True), _recording() as rec:
        for e in events:
            if e[0] == "admit":
                pool.admit(e[1], e[2])
            elif e[0] == "retract":
                pool.retract(e[1])
            elif e[0] == "reuse":
                pool.retract(e[1])
                pool.admit(e[1], e[2])
            elif e[0] == "advance":
                pool.advance(e[1], e[2])
            elif e[0] == "step":
                _step(pool, draft_be, target_be, e[1])
    assert ab._COMPILED_ROWS_STATE[1] == 0  # no unwarmed fallback
    assert rec.keys and set(rec.keys) <= warm
    assert ab._STAGEB_MEMO_STATS["hit"] > 0


# --------------------------------------------------------------------------
# Invalidation
# --------------------------------------------------------------------------


def _two_steps(pool, draft_be, target_be, slots, between=None):
    _step(pool, draft_be, target_be, slots)
    if between is not None:
        between()
    before = dict(ab._STAGEB_MEMO_STATS)
    out = _step(pool, draft_be, target_be, slots)
    after = ab._STAGEB_MEMO_STATS
    return out, after["hit"] - before["hit"], after["miss"] - before["miss"]


def _fresh_pair(seed=0):
    pool = Pool(seed)
    pool.admit(4, 3000)
    return pool, _backend(pool, True), _backend(pool, False)


def test_repeat_hits_both_forwards():
    pool, d, t = _fresh_pair()
    with _flags(True), _recording():
        _, hits, misses = _two_steps(pool, d, t, [4])
    assert (hits, misses) == (2, 0)


@pytest.mark.parametrize(
    "event",
    ["page_boundary", "retract_readmit", "valid_from", "bucket", "slot_change"],
)
def test_guard_sends_the_forward_to_the_full_build(event):
    pool, d, t = _fresh_pair()
    slots = [4]

    def between():
        if event == "page_boundary":
            pool.advance(4, PAGE)  # the bounded tables gain a page
        elif event == "retract_readmit":
            pool.retract(4)
            pool.admit(4, 2000)  # new pages, new ring floor
        elif event == "valid_from":
            pool.valid_from[torch.tensor([4])] = torch.tensor([7])
        elif event == "bucket":
            slots.append(0)
        elif event == "slot_change":
            pool.admit(6, 3000)
            slots[0] = 6

    with _flags(True), _recording():
        _step(pool, d, t, slots)
        between()
        off_pool = pool  # the full build of the same state, memo off
        before = dict(ab._STAGEB_MEMO_STATS)
        on = _step(pool, d, t, slots)
        hits = ab._STAGEB_MEMO_STATS["hit"] - before["hit"]
    # valid_from moves only the draft's ring floors (the target has none).
    expect_hits = 1 if event == "valid_from" else 0
    assert hits == expect_hits
    with _flags(False), _recording():
        ref = _step(
            off_pool, _backend(off_pool, True), _backend(off_pool, False), slots
        )
    for a, b in zip(ref, on):
        _assert_same(a, b, where=event)


def test_same_floor_write_keeps_the_plan():
    """set_swa_valid_from on another slot bumps the floors' _version: the plan's
    own slots kept their floors, so it is reused (values re-read)."""
    pool, d, t = _fresh_pair()
    with _flags(True), _recording():
        _, hits, _ = _two_steps(
            pool,
            d,
            t,
            [4],
            between=lambda: pool.valid_from.__setitem__(
                torch.tensor([9]), torch.tensor([5])
            ),
        )
    assert hits == 2


def test_written_upload_is_not_reused():
    """A plan's layout upload written in place (never expected) is rebuilt."""
    pool, d, t = _fresh_pair()
    with _flags(True), _recording():
        _step(pool, d, t, [4])
        plan = next(iter(d._stageb_memo.values()))
        plan.buffers[0].add_(0)  # an in-place write: same values, new _version
        before = ab._STAGEB_MEMO_STATS["hit"]
        _step(pool, d, t, [4])
    assert ab._STAGEB_MEMO_STATS["hit"] - before == 1  # the target only


def test_kv_bound_past_the_tables_takes_the_full_build():
    """A forward whose length bound passes the tables' gathered bound falls back
    (the full build rebuilds, or raises with BOUNDED_SLOT_TABLES_CHECK)."""
    pool, d, t = _fresh_pair()
    with _flags(True), _recording():
        _step(pool, d, t, [4])
        tables = d._stageb_memo[next(iter(d._stageb_memo))].tables
        fb = _spec_batch(pool, [4], DRAFT_W, draft=True)
        fb.seq_lens_cpu = torch.tensor([tables.bound_tokens + 1])
        slot_metadata.prepare(d, torch.tensor([4]), kv_len_bound=_bound(pool, [4]))
        before = dict(ab._STAGEB_MEMO_STATS)
        d.init_forward_metadata(fb)
    assert ab._STAGEB_MEMO_STATS["hit"] == before["hit"]
    assert ab._STAGEB_MEMO_STATS["miss"] == before["miss"] + 1


def test_unwarmed_key_after_freeze_falls_back():
    pool, d, t = _fresh_pair()
    with _flags(True), _recording():
        _step(pool, d, t, [4])
        ab.freeze_compiled_rows()
        ab._COMPILED_ROWS_WARM.clear()  # as if the key had never been compiled
        with patch.object(ab, "_stageb_run", side_effect=AssertionError("served")):
            _step(pool, d, t, [4])
    assert ab._COMPILED_ROWS_STATE[1] == 2  # both took the traced build, logged


@pytest.mark.parametrize(
    "flag",
    [
        "SGLANG_TPU_SPEC_DEVICE_ROWS_CHECK",
        "SGLANG_TPU_DSV41_ROW_LAYOUT_CACHE_CHECK_EVERY",
    ],
)
def test_check_modes_bypass(flag):
    pool, d, t = _fresh_pair()
    value = 1 if flag.endswith("EVERY") else True
    with (
        _flags(True, **{flag: value}),
        _recording(),
        patch.object(ab, "_check_device_rows"),
        patch.object(ab, "_check_row_layout"),
    ):
        _step(pool, d, t, [4])
        _step(pool, d, t, [4])
    s = ab._STAGEB_MEMO_STATS
    assert s["hit"] == s["miss"] == 0 and s["bypass"] == 4


# --------------------------------------------------------------------------
# Mutation check: the differential catches a dropped guard
# --------------------------------------------------------------------------


def test_differential_catches_a_dropped_guard():
    """With the plan's guards disabled (always reusable), slot reuse onto new
    pages must make the differential fail."""
    events = [("admit", 3, 3000), ("advance", 3, 2), ("step", [3])]
    events += [("reuse", 3, 9000, False), ("advance", 3, 2), ("step", [3])]
    off = _replay(events, memo=False)
    with patch.object(ab, "_stageb_plan_stale", lambda plan, *a, **k: (None, plan)):
        broken = _replay(events, memo=True)
    with pytest.raises(AssertionError):
        _assert_runs_equal(off, broken)
    _assert_runs_equal(off, _replay(events, memo=True))


# --------------------------------------------------------------------------
# Check mode and engagement
# --------------------------------------------------------------------------


def test_check_every_rederives_hits():
    events = _events(5)
    off = _replay(events, memo=False, seed=5)
    on = _replay(events, memo=True, seed=5, SGLANG_TPU_DSV41_STAGEB_MEMO_CHECK_EVERY=1)
    _assert_runs_equal(off, on)


def test_check_every_raises_on_a_corrupted_plan():
    pool, d, t = _fresh_pair()
    with (
        _flags(True, SGLANG_TPU_DSV41_STAGEB_MEMO_CHECK_EVERY=1),
        _recording(),
    ):
        _step(pool, d, t, [4])
        key = next(iter(d._stageb_memo))
        d._stageb_memo[key] = d._stageb_memo[key]._replace(layout_str="ring=1;ratios=")
        with pytest.raises(AssertionError, match="Stage B memo hit differs"):
            _step(pool, d, t, [4])


def test_engagement_line(caplog):
    pool, d, t = _fresh_pair()
    with _flags(True), _recording(), caplog.at_level("INFO"):
        _step(pool, d, t, [4])
        _step(pool, d, t, [4])
    assert "[dsv41] site=stageb_memo used=False why=first hit=0 miss=1" in caplog.text
    assert "[dsv41] site=stageb_memo used=True why=hit hit=1 miss=2" in caplog.text


# --------------------------------------------------------------------------
# Host microbench (prints; no timing assert)
# --------------------------------------------------------------------------


class _CachedDirect:
    """direct_compile's stand-in for timing: its key and cache lookup, then the
    first call's outputs again (on TPU the op body is a launch, not host work)."""

    def __init__(self, fn, *, specialization_key, **_):
        self.fn, self.key, self.cache = fn, specialization_key, {}

    def __call__(self, *args, **kwargs):
        key = self.key(*args, **kwargs)
        out = self.cache.get(key)
        if out is None:
            out = self.cache[key] = self.fn(*args, **kwargs)
        return out


def test_microbench_host_us(capsys):
    """c4 shape: bs 1, draft block 5 rows, verify 6 rows, ~160k context (the
    request window caps the test table at 32k columns of pages: the plan does
    not depend on the context length), the real compiled_op wrapper over a
    direct_compile stand-in, env switches read from os.environ as served.
    Off and on interleaved per block of 25 steps.

    The compiled-op patches are active only around init_forward_metadata: a
    compiled_op wrapper keeps the direct-compile stand-in it first builds, so the
    worker-row ops in _spec_batch must not run under them (they would keep the
    stand-in for the rest of the session and break later census tests)."""
    from sglang.srt.compilation import compiled_op as co
    from sglang.srt.environ import envs as core_envs

    steps = int(os.environ.get("STAGEB_BENCH_STEPS", "200"))
    graph = SimpleNamespace(graph=SimpleNamespace(tpu_compile_tracer="direct"))
    env = {k: ("1" if v else "0") for k, v in C4_FLAGS.items()}
    times = {(k, m): [] for k in ("draft", "verify") for m in (False, True)}
    pools = {m: Pool(0) for m in (False, True)}
    pairs = {m: (_backend(pools[m], True), _backend(pools[m], False)) for m in pools}
    for p in pools.values():
        p.admit(3, MAX_CONTEXT // 2 - 2000)

    @contextlib.contextmanager
    def direct():
        with (
            patch.object(co, "is_tpu", lambda: True),
            patch.object(co, "get_exec", lambda: graph),
            patch.object(co, "direct_compile", _CachedDirect),
            patch.object(co, "current_warmup_queue", lambda: None),
            core_envs.SGLANG_ENABLE_TORCH_COMPILE.override(True),
        ):
            yield

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, env))
        stack.enter_context(patch.object(ab, "_compiled_rows_device", lambda fb: True))
        # A row op of its own (built under direct()), dropped afterwards.
        stack.enter_context(patch.object(ab, "_ROW_FIELDS_OP", None))
        for block in range(steps // 25):
            for memo in (False, True):
                os.environ["SGLANG_TPU_DSV41_STAGEB_MEMO"] = "1" if memo else "0"
                pool, (d, t) = pools[memo], pairs[memo]
                for _ in range(25):
                    pool.advance(3, 4)
                    host = torch.tensor([3])
                    bound = _bound(pool, [3])
                    for be, kind, width in (
                        (d, "draft", DRAFT_W),
                        (t, "verify", VERIFY_W),
                    ):
                        slot_metadata.prepare(
                            be, host, reuse=be is t, kv_len_bound=bound
                        )
                        fb = _spec_batch(pool, [3], width, draft=be is d)
                        with direct():
                            t0 = time.perf_counter_ns()
                            be.init_forward_metadata(fb)
                            dt = time.perf_counter_ns() - t0
                        if block:
                            times[(kind, memo)].append(dt)
    with capsys.disabled():
        total = {False: 0.0, True: 0.0}
        for kind in ("draft", "verify"):
            off, on = (statistics.median(times[(kind, m)]) / 1e3 for m in (False, True))
            total[False] += off
            total[True] += on
            print(
                f"\n[stageb_memo bench] {kind}: off {off:.1f} us, on {on:.1f} us, "
                f"saved {off - on:.1f} us ({(off - on) / off:.1%})"
            )
        print(
            f"[stageb_memo bench] per cycle: off {total[False]:.1f} us, on "
            f"{total[True]:.1f} us, saved {total[False] - total[True]:.1f} us; "
            f"stats {ab._STAGEB_MEMO_STATS}"
        )
    assert ab._STAGEB_MEMO_STATS["hit"] > 0


def test_differential_catches_a_dropped_floor_guard():
    """ABA on the same pages at the same gathered width (the slot tables object
    repeats): only the ring floor guard tells the draft plans apart."""
    events = [("admit", 3, 3000), ("advance", 3, 2), ("step", [3])]
    events += [("reuse", 3, 3004, True), ("advance", 3, 2), ("step", [3])]
    off = _replay(events, memo=False)
    real = ab._stageb_plan_stale

    def no_floor_guard(plan, fb, tables, swa, slots):
        if swa is not None:
            plan = plan._replace(swa_version=swa._version)
        return real(plan, fb, tables, swa, slots)

    with patch.object(ab, "_stageb_plan_stale", no_floor_guard):
        broken = _replay(events, memo=True)
    assert broken[2]["hit"] >= 1
    with pytest.raises(AssertionError):
        _assert_runs_equal(off, broken)
    _assert_runs_equal(off, _replay(events, memo=True))


@pytest.mark.parametrize("bound", ["missing", "ring_gate"])
def test_target_without_a_usable_bound_takes_the_full_build(bound):
    """The verify's ring gate: no host length bound, or one past the SWA table,
    is never served from the plan (the full build then takes the host path)."""
    pool, d, t = _fresh_pair()
    with _flags(True), _recording():
        _step(pool, d, t, [4])
        plan = t._stageb_memo[next(iter(t._stageb_memo))]
        assert plan.ring_gate_tokens is not None
        if bound == "ring_gate":
            # A plan with a ring gate below the bound (a narrower table).
            key = next(iter(t._stageb_memo))
            t._stageb_memo[key] = plan._replace(
                ring_gate_tokens=pool.seq[4], tables=plan.tables
            )
        host = torch.tensor([4])
        slot_metadata.prepare(t, host, kv_len_bound=_bound(pool, [4]))
        fb = _spec_batch(pool, [4], VERIFY_W, draft=False)
        if bound == "missing":
            fb.seq_lens_cpu = None
        before = dict(ab._STAGEB_MEMO_STATS)
        with patch.object(ab, "_stageb_run", side_effect=AssertionError("served")):
            try:
                t.init_forward_metadata(fb)
            except AssertionError:
                raise
            except Exception:
                pass  # the full build's own handling of a missing bound
    assert ab._STAGEB_MEMO_STATS["hit"] == before["hit"]


# --------------------------------------------------------------------------
# Review fixes: check mode preconditions, LIFT_PACKED_VIEWS in the key,
# no spec_info
# --------------------------------------------------------------------------


@pytest.mark.parametrize("why", ["unwarmed", "not_device"])
def test_check_every_falls_back_where_the_op_may_not_serve(why):
    """CHECK_EVERY takes the same preconditions as a hit: an unwarmed key after
    the freeze, or a forward the compiled op does not serve, falls back to the
    full build (no false mismatch) and matches the flag-off build."""
    pool, d, t = _fresh_pair()
    with _flags(True, SGLANG_TPU_DSV41_STAGEB_MEMO_CHECK_EVERY=1), _recording():
        _step(pool, d, t, [4])
        if why == "unwarmed":
            ab.freeze_compiled_rows()
            ab._COMPILED_ROWS_WARM.clear()
            on = _step(pool, d, t, [4])
        else:
            with patch.object(ab, "_compiled_rows_device", return_value=False):
                on = _step(pool, d, t, [4])
    s = ab._STAGEB_MEMO_STATS
    assert s["checked"] == 0 and s["hit"] == 0
    _reset()
    ref_pool = Pool(0)
    ref_pool.admit(4, 3000)
    ctx = (
        patch.object(ab, "_compiled_rows_device", return_value=False)
        if why == "not_device"
        else contextlib.nullcontext()
    )
    with _flags(False), _recording(), ctx:
        ref_d, ref_t = _backend(ref_pool, True), _backend(ref_pool, False)
        _step(ref_pool, ref_d, ref_t, [4])
        if why == "unwarmed":
            ab.freeze_compiled_rows()
            ab._COMPILED_ROWS_WARM.clear()
        ref = _step(ref_pool, ref_d, ref_t, [4])
    for a, b in zip(ref, on):
        _assert_same(a, b, where=why)


def test_check_hit_keeps_the_refreshed_plan_most_recent():
    """A check hit stores the plan it checked (floors _version refreshed after a
    write to another slot) and moves it to the LRU end."""
    pool, d, t = _fresh_pair()
    pool.admit(6, 2000)
    with _flags(True, SGLANG_TPU_DSV41_STAGEB_MEMO_CHECK_EVERY=1), _recording():
        _step(pool, d, t, [4])
        _step(pool, d, t, [6])  # a second plan, now the most recent
        pool.valid_from[torch.tensor([9])] = torch.tensor([5])
        _step(pool, d, t, [4])  # check hit on the first plan
    key = next(reversed(d._stageb_memo))
    assert key[4] == (4,)
    plan = d._stageb_memo[key]
    assert plan.swa_version == pool.valid_from._version
    assert ab._STAGEB_MEMO_STATS["hit"] == 2  # draft + target, both checked


def test_lift_packed_views_is_part_of_the_key():
    pool, d, t = _fresh_pair()
    with _flags(True), _recording():
        _step(pool, d, t, [4])
        with _env("SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS", False):
            before = dict(ab._STAGEB_MEMO_STATS)
            on = _step(pool, d, t, [4])
            assert ab._STAGEB_MEMO_STATS["hit"] == before["hit"]
            assert ab._STAGEB_MEMO_STATS["miss"] == before["miss"] + 2
    with _flags(False, SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS=False), _recording():
        ref = _step(pool, _backend(pool, True), _backend(pool, False), [4])
    for a, b in zip(ref, on):
        _assert_same(a, b, where="lift off")


def test_verify_without_spec_info_bypasses():
    """A TARGET_VERIFY batch with no spec_info never reaches the memo key: the
    memo bypasses (why=no_spec_info) and the outcome is the flag-off build's."""

    def run(memo):
        _reset()
        pool = Pool(0)
        pool.admit(4, 3000)
        d = _backend(pool, True)
        with _flags(memo), _recording():
            slot_metadata.prepare(d, torch.tensor([4]), kv_len_bound=_bound(pool, [4]))
            fb = _spec_batch(pool, [4], DRAFT_W, draft=True)
            fb.spec_info = None
            try:
                d.init_forward_metadata(fb)
                return d.forward_metadata, None
            except Exception as e:  # the full build's own handling
                return None, type(e)
            finally:
                run.stats = dict(ab._STAGEB_MEMO_STATS)

    off = run(False)
    with patch.object(ab, "_stageb_plan_stale", side_effect=AssertionError):
        on = run(True)
    assert run.stats["bypass"] == 1 and run.stats["hit"] == run.stats["miss"] == 0
    assert off[1] == on[1]
    if off[0] is not None:
        _assert_same(off[0], on[0])
    assert ab._stageb_key(
        FB(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
            req_pool_indices_cpu=torch.tensor([4]),
            encoder_swa_row_floor=None,
            spec_info=None,
        ),
        object(),
        False,
    ) == (None, None, "no_spec_info")


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
