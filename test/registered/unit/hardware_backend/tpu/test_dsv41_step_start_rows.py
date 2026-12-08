"""SGLANG_TPU_DSV41_STEP_START_ROWS: TpuBlockSpecWorker's step starts with one
compiled op (select_step_rows_packed) that returns the verify rows, the draft
block inputs and commit's draft ring rows, instead of select_verify_rows_packed,
build_draft_block_inputs and draft_ring_rows. Through the public entries
(TpuSpecWorker.step -> draft -> verify -> commit, and the idle step builder ->
_forward_idle_step) on CPU: flag off is inert; flag on gives the three ops'
values bitwise over randomized batches (pbs 1-8, widths, row guards on/off, the
SWA ring / re-select / target-slot paths, idle); the launch census goes 3 -> 1
per busy step and 2 -> 0 per steady cached idle step; every serving
specialization is one the startup warmup built; the engagement line.

Off TPU a compiled op runs its function eagerly. The serving ops are wrapped to
return fresh copies of every output leaf, as a TPU program does."""

import contextlib
import inspect
import random
import types
import unittest
from unittest import mock

import torch
from torch.utils._pytree import tree_leaves, tree_map

from sglang.srt.compilation.compiled_op import _specialization_key
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import base_spec_worker as base
from sglang_tpu.experimental.speculative import block_spec_worker as bsw
from sglang_tpu.experimental.speculative import spec_ops
from sglang_tpu.experimental.speculative.block_info import HostPaddedBlockDraftInput
from sglang_tpu.experimental.speculative.chain_spec_worker import TpuChainSpecWorker
from sglang_tpu.experimental.speculative.spec_ops import AcceptResult, finalize_accept
from sglang_tpu.experimental.speculative.spec_types import (
    BucketState,
    SpecState,
    TpuSpecVerifyInput,
    VerifyRows,
)
from sglang_tpu.models.deepseek_v41 import request_window

register_tpu_ci(est_time=20, suite="stage-a-test-tpu-unit", chips=1)

FLAG = tpu_envs.SGLANG_TPU_DSV41_STEP_START_ROWS
PACK = tpu_envs.SGLANG_TPU_DSV41_VERIFY_INPUT_PACK
GUARDS = tpu_envs.SGLANG_TPU_SPEC_ROW_GUARDS
RING_ROWS = tpu_envs.SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS
IDLE_CACHE = tpu_envs.SGLANG_TPU_SPEC_IDLE_INPUT_CACHE
BUCKETS = (1, 2, 4, 8)
MASK_ID = 7
HIDDEN = 4
STEP_OPS = (
    "select_verify_rows",
    "select_verify_rows_packed",
    "build_draft_block_inputs",
    "draft_ring_rows",
    "select_step_rows_packed",
)


def _key(op, *args, **kwargs):
    """The compiled-op wrapper's specialization key for this call."""
    bound = inspect.signature(op.__wrapped__).bind(*args, **kwargs)
    bound.apply_defaults()
    return op.__name__, _specialization_key(False, *bound.args, **bound.kwargs)


class _Ops:
    """The step-start ops as serving sees them on TPU: fresh output buffers, and
    a record of every launch's specialization."""

    def __init__(self):
        self.keys = []

    def wrap(self, op):
        def call(*args, **kwargs):
            self.keys.append(_key(op, *args, **kwargs))
            return tree_map(
                lambda t: t.clone() if isinstance(t, torch.Tensor) else t,
                op(*args, **kwargs),
            )

        return call

    def names(self):
        return [k[0] for k in self.keys]

    def patch(self):
        stack = contextlib.ExitStack()
        for module in (base, bsw):
            for name in STEP_OPS:
                if hasattr(module, name):
                    stack.enter_context(
                        mock.patch.object(
                            module, name, self.wrap(getattr(spec_ops, name))
                        )
                    )
        return stack


class _StopInit(Exception):
    pass


class _RingPool:
    def swa_ring_rows(self, *, slots, positions, ends=None):
        assert ends is None
        return request_window.ring_rows(slots.to(torch.int64), positions)


class _Unallocated:
    """A draft worker before the scheduler allocated its KV pool."""

    @property
    def swa_ring_pool(self):
        raise AttributeError("token_to_kv_pool")


def _concrete(cls=bsw.TpuBlockSpecWorker):
    """A concrete stand-in repeating the class's own (not inherited) opt-ins."""
    sub = type(
        f"_{cls.__name__}",
        (cls,),
        {
            "_supports_verify_input_pack": vars(cls).get(
                "_supports_verify_input_pack", False
            ),
            "_supports_step_start_rows": vars(cls).get(
                "_supports_step_start_rows", False
            ),
        },
    )
    sub.__abstractmethods__ = frozenset()
    return object.__new__(sub)


class _Capture:
    def __init__(self):
        self.draft_inputs = []
        self.verify_rows = []
        self.writes = []


def _worker(*, cap, width, swa, cls=bsw.TpuBlockSpecWorker):
    """A block worker shell with the env decisions as __init__ makes them.
    swa: "ring" (per-request draft ring), "map" (full_to_swa) or None."""
    w = _concrete(cls)
    cap_ = cap
    type(w).verify_window_rows = property(lambda s: cap_)
    w.device = torch.device("cpu")
    w.num_verify_rows = cap
    w._mask_token_id = MASK_ID
    w._draft_block_width = width
    w._step_host_rows = None
    w._new_step_host_rows = lambda **kw: None
    w._relay_pad = False
    w._packed_result_d2h = False
    w._compiled_tail_flag = False
    w._target_has_linear_attn = False
    w._sampled_drafts = False
    w._mixed_prompt = None
    w._idle_inputs = {}
    w._all_drafts = {
        pbs: torch.full((pbs,), cap - 1, dtype=torch.int32) for pbs in BUCKETS
    }
    w._sync_greedy_drafts = lambda t: t
    w._slot_kv_len_bound = lambda vi: 0
    w._draft_runner = types.SimpleNamespace(attn_backend=None)
    w._draft_block_spec_info = None
    w._spec_algorithm = None
    cap_rows = _Capture()
    w._cap = cap_rows
    # __init__ runs before the scheduler allocates the draft KV pool.
    w._block_draft_worker = _Unallocated()
    w._verify_input_pack = base._verify_input_pack_decision(w)
    w._step_start_rows = bsw._step_start_rows_decision(w)
    w._step_start_ring = False
    w._block_draft_worker = types.SimpleNamespace(
        swa_ring_pool=_RingPool() if swa == "ring" else None,
        full_to_swa=(
            torch.randperm(10**6, generator=torch.Generator().manual_seed(9))
            if swa == "map"
            else None
        ),
        draft_context=contextlib.nullcontext,
        write_draft_kv=lambda **kw: (
            cap_rows.writes.append({k: v.clone() for k, v in kw.items()}),
            torch.zeros(1),
        )[1],
    )
    w._target_worker = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(
            ngram_embedding_manager=types.SimpleNamespace(engram_hasher=None),
            attn_backend=None,
            max_running_requests=8,
        )
    )
    # init_cuda_graphs, after the pools exist.
    bsw.TpuBlockSpecWorker._init_step_start_ring(w)

    def verify(batch, bucket, rows, draft_result, vi, grammar_barrier=None):
        cap_rows.verify_rows.append(tree_map(torch.clone, rows))
        return _logits_and_accept(rows, bucket.state, bucket.live_mask, cap)

    w.verify = verify
    w._forward_idle_verify = lambda **kw: _logits_and_accept(
        kw["rows"], kw["state"], None, cap
    )[0]
    return w


def _logits_and_accept(rows, state, live, cap):
    pbs = state.seq_lens.shape[0]
    logits = types.SimpleNamespace(
        hidden_states=torch.zeros(rows.cache_locs.numel(), 4)
    )
    if live is None:
        return logits, None
    accept = finalize_accept(
        torch.zeros((pbs, cap - 1), dtype=torch.int64),
        live.to(torch.int64) * 2,
        torch.zeros(pbs, dtype=torch.int64),
        state.seq_lens,
        live,
    )
    return logits, accept


def _forward_draft_rows(capture):
    def forward(*, inputs, width, **kw):
        capture.draft_inputs.append(tree_map(torch.clone, inputs))
        pbs = inputs.seq_lens.shape[0]
        return types.SimpleNamespace(
            hidden_states=torch.zeros(pbs * width, HIDDEN),
            next_draft_tokens=torch.zeros((pbs, width - 1), dtype=torch.int64),
            next_draft_lattice=None,
        )

    return forward


@contextlib.contextmanager
def _serving(worker, ops):
    with (
        ops.patch(),
        mock.patch.object(bsw, "forward_draft_rows", _forward_draft_rows(worker._cap)),
        mock.patch.object(bsw.slot_metadata, "prepare", lambda *a, **k: None),
    ):
        yield


def _plan(rng, *, bs, pbs, cap, guards):
    """A planned decode batch: host window and committed base for bs live rows,
    device lengths one commit ahead, random bonus tokens."""
    committed = torch.tensor([rng.randrange(0, 5000) for _ in range(bs)])
    candidates = torch.tensor(
        [[rng.randrange(1, 10**6) for _ in range(2 * cap)] for _ in range(bs)],
        dtype=torch.int64,
    )
    slots = rng.sample(range(1, 64), bs)
    draft = HostPaddedBlockDraftInput(
        bonus_tokens=torch.zeros(bs, dtype=torch.int64),
        new_seq_lens=torch.zeros(bs, dtype=torch.int64),
    )
    draft.tpu_verify_cache_candidates = candidates
    draft.tpu_committed_lens = committed
    draft.tpu_req_pool_indices = torch.tensor(slots, dtype=torch.int64)
    draft.tpu_verify_window_rows = cap
    draft.tpu_host_seq_lens_is_committed = True
    batch = types.SimpleNamespace(
        spec_info=draft,
        req_pool_indices=torch.tensor(slots, dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor(slots, dtype=torch.int64),
        seq_lens_cpu=committed.clone(),
        device="cpu",
    )
    device_lens = torch.zeros(pbs, dtype=torch.int64)
    lead = torch.tensor([rng.randrange(0, cap + 1) for _ in range(bs)])
    device_lens[:bs] = committed + lead
    if guards and bs > 1:
        # A row outside its window writes nothing under the guards.
        device_lens[0] += 2 * cap
    bonus = torch.zeros(pbs, dtype=torch.int64)
    bonus[:bs] = torch.tensor([rng.randrange(1, 10**5) for _ in range(bs)])
    return batch, device_lens, bonus


def _busy_step(worker, batch, device_lens, bonus, *, pbs):
    """from_batch -> TpuSpecWorker.step (draft, verify stand-in, commit)."""
    verify_input = TpuSpecVerifyInput.from_batch(
        batch, worker.num_verify_rows, pbs, pack_window=worker._verify_input_pack
    )
    req = verify_input.req_pool_indices
    bucket = BucketState(
        key=req,
        state=SpecState(bonus_tokens=bonus, seq_lens=device_lens, req_pool_indices=req),
        live_mask=req != 0,
        temperatures=None,
        top_ks=None,
    )
    committed, _, accept = base.TpuSpecWorker.step(worker, batch, bucket, verify_input)
    assert isinstance(accept, AcceptResult)
    assert worker._step_start is None
    return committed


def _idle_steps(worker, pbs, steps):
    """The idle step builder (cached per bucket when SPEC_IDLE_INPUT_CACHE) and
    _forward_idle_step, steps times."""
    for _ in range(steps):
        inputs = base.TpuSpecWorker._idle_step_inputs(worker, pbs)
        state = SpecState(
            bonus_tokens=inputs.bonus_tokens,
            seq_lens=inputs.seq_lens,
            req_pool_indices=inputs.verify_input.req_pool_indices,
            draft_carry=None,
        )
        base.TpuSpecWorker._forward_idle_step(
            worker, batch=None, state=state, inputs=inputs
        )
        assert worker._step_start is None


def _assert_same(test, a, b, msg):
    la, lb = tree_leaves(a), tree_leaves(b)
    test.assertEqual(len(la), len(lb), msg)
    for i, (x, y) in enumerate(zip(la, lb)):
        if x is None or y is None:
            test.assertIs(x, y, (msg, i))
            continue
        test.assertEqual((x.dtype, x.shape), (y.dtype, y.shape), (msg, i))
        test.assertTrue(torch.equal(x, y), (msg, i))


@contextlib.contextmanager
def _flags(on, *, ring=True, guards=False, idle_cache=True):
    with (
        FLAG.override(on),
        PACK.override(True),
        GUARDS.override(guards),
        RING_ROWS.override(ring),
        IDLE_CACHE.override(idle_cache),
    ):
        yield


def _clear_logs():
    base._VERIFY_INPUT_PACK_LOGGED.clear()
    bsw._STEP_START_ROWS_LOGGED.clear()
    bsw._RING_ROWS_LOGGED.clear()


class StepStartRowsTest(CustomTestCase):
    def setUp(self):
        _clear_logs()

    def test_flag_off_is_inert(self):
        rng = random.Random(0)
        for swa in ("ring", "map", None):
            _clear_logs()
            with _flags(False), self.assertNoLogs(bsw.logger, "INFO"):
                worker = _worker(cap=4, width=4, swa=swa)
            self.assertFalse(worker._step_start_rows)
            self.assertFalse(worker._step_start_ring)
            batch, lens, bonus = _plan(rng, bs=2, pbs=4, cap=4, guards=False)
            busy, idle = _Ops(), _Ops()
            with _flags(False):
                with _serving(worker, busy):
                    _busy_step(worker, batch, lens, bonus, pbs=4)
                with _serving(worker, idle):
                    _idle_steps(worker, 4, 1)
            want = ["select_verify_rows_packed", "build_draft_block_inputs"]
            if swa == "ring":
                want.append("draft_ring_rows")
            elif swa == "map":
                want.append("select_verify_rows_packed")  # commit's SWA re-select
            self.assertEqual(busy.names(), want, swa)
            self.assertEqual(idle.names(), want, swa)
            self.assertIsNone(
                base.TpuSpecWorker._idle_step_inputs(worker, 4).step_start
            )

    def test_bitwise_through_step(self):
        """Verify rows, draft inputs and the draft KV write rows (ring, re-select
        and target slots) are the flag-off values, over randomized batches."""
        rng = random.Random(1)
        swas = ("ring", "ring-off", "map", None)
        for trial in range(64):
            pbs = BUCKETS[trial % 4]
            bs = rng.randrange(1, pbs + 1)
            cap = rng.choice((2, 4, 6))
            width = rng.randrange(1, cap + 1)
            guards = bool((trial // 4) % 2)
            swa = swas[(trial // 8) % 4]
            ring_flag = swa != "ring-off"
            pool = "ring" if swa in ("ring", "ring-off") else swa
            batch, lens, bonus = _plan(rng, bs=bs, pbs=pbs, cap=cap, guards=guards)
            got = {}
            for on in (False, True):
                with _flags(on, ring=ring_flag, guards=guards):
                    worker = _worker(cap=cap, width=width, swa=pool)
                    # PACKED_RESULT_D2H: commit's writer also packs the result.
                    worker._packed_result_d2h = trial % 3 == 0
                    ops = _Ops()
                    with _serving(worker, ops):
                        committed = _busy_step(worker, batch, lens, bonus, pbs=pbs)
                c = worker._cap
                got[on] = (c.verify_rows, c.draft_inputs, c.writes, committed.state)
                if on:
                    self.assertEqual(ops.names()[0], "select_step_rows_packed")
                    self.assertNotIn("build_draft_block_inputs", ops.names())
                    self.assertNotIn("draft_ring_rows", ops.names())
            msg = (trial, pbs, bs, cap, width, guards, swa)
            _assert_same(self, got[True], got[False], msg)
            self.assertEqual(len(got[True][2]), 1, msg)

    def test_op_bitwise_vs_three_ops_and_no_aliasing(self):
        gen = torch.Generator().manual_seed(2)
        consts = bsw._ring_constants()
        for pbs in BUCKETS:
            for cap in (2, 4, 6):
                for width in sorted({1, cap - 1 or 1, cap}):
                    cand = torch.randint(1, 10**6, (pbs, 2 * cap), generator=gen)
                    committed = torch.randint(0, 9000, (pbs,), generator=gen)
                    seq = committed + torch.randint(
                        -2, 2 * cap + 2, (pbs,), generator=gen
                    )
                    slots = torch.randint(0, 60, (pbs,), generator=gen)
                    live = slots != 0
                    bonus = torch.randint(0, 10**5, (pbs,), generator=gen)
                    packed = torch.cat([cand, committed[:, None]], dim=1)
                    for guards in (False, True):
                        with GUARDS.override(guards):
                            rows = spec_ops.select_verify_rows_packed(packed, seq, cap)
                            block = spec_ops.build_draft_block_inputs(
                                bonus, rows, seq, live, MASK_ID, width
                            )
                            ring = spec_ops.draft_ring_rows(rows, slots, *consts)
                            out = spec_ops.select_step_rows_packed(
                                packed,
                                seq,
                                cap,
                                bonus,
                                live,
                                MASK_ID,
                                width,
                                slots,
                                consts,
                            )
                            plain = spec_ops.select_step_rows_packed(
                                packed, seq, cap, bonus, live, MASK_ID, width
                            )
                        msg = (pbs, cap, width, guards)
                        _assert_same(self, out.rows, rows, msg)
                        _assert_same(self, out.draft_inputs, block, msg)
                        _assert_same(self, out.ring_rows, ring, msg)
                        self.assertIsNone(plain.ring_rows)
                        _assert_same(self, plain.rows, rows, msg)
                        _assert_same(self, plain.draft_inputs, block, msg)
                        # Target and ring locations stay distinct leaves; no leaf
                        # repeats another group's buffer, even eagerly.
                        groups = (out.rows, out.draft_inputs, out.ring_rows)
                        ptrs = [
                            {t.untyped_storage().data_ptr() for t in g} for g in groups
                        ]
                        for i in range(3):
                            for j in range(i + 1, 3):
                                self.assertFalse(ptrs[i] & ptrs[j], (msg, i, j))

    def test_idle_bitwise_and_census(self):
        """The idle step builder: same rows, draft inputs and write rows as flag
        off; with the idle input cache a steady idle step launches none of the
        step-start ops (2 before: draft inputs + ring rows), without it 1 (3)."""
        for swa in ("ring", "map", None):
            for pbs in BUCKETS:
                for idle_cache in (True, False):
                    got, census = {}, {}
                    for on in (False, True):
                        with _flags(on, idle_cache=idle_cache):
                            worker = _worker(cap=4, width=4, swa=swa)
                            first, steady = _Ops(), _Ops()
                            with _serving(worker, first):
                                _idle_steps(worker, pbs, 1)
                            with _serving(worker, steady):
                                _idle_steps(worker, pbs, 3)
                        c = worker._cap
                        got[on] = (c.draft_inputs, c.writes)
                        census[on] = (first.names(), steady.names())
                    msg = (swa, pbs, idle_cache)
                    _assert_same(self, got[True], got[False], msg)
                    off_first, off_steady = census[False]
                    on_first, on_steady = census[True]
                    tail = {"ring": ["draft_ring_rows"], "map": [], None: []}[swa]
                    reselect = ["select_verify_rows_packed"] if swa == "map" else []
                    self.assertEqual(
                        on_first, ["select_step_rows_packed"] + reselect, msg
                    )
                    per_step_off = ["build_draft_block_inputs"] + tail + reselect
                    self.assertEqual(
                        off_first, ["select_verify_rows_packed"] + per_step_off, msg
                    )
                    if idle_cache:
                        self.assertEqual(off_steady, per_step_off * 3, msg)
                        self.assertEqual(on_steady, reselect * 3, msg)
                    else:
                        self.assertEqual(off_steady, off_first * 3, msg)
                        self.assertEqual(
                            on_steady, (["select_step_rows_packed"] + reselect) * 3, msg
                        )

    def test_busy_launch_census(self):
        """Busy step with device ring rows: 3 step-start launches -> 1."""
        rng = random.Random(3)
        for pbs in BUCKETS:
            batch, lens, bonus = _plan(rng, bs=pbs, pbs=pbs, cap=4, guards=False)
            names = {}
            for on in (False, True):
                with _flags(on):
                    worker = _worker(cap=4, width=4, swa="ring")
                    ops = _Ops()
                    with _serving(worker, ops):
                        _busy_step(worker, batch, lens, bonus, pbs=pbs)
                names[on] = ops.names()
            self.assertEqual(
                names[False],
                [
                    "select_verify_rows_packed",
                    "build_draft_block_inputs",
                    "draft_ring_rows",
                ],
            )
            self.assertEqual(names[True], ["select_step_rows_packed"])

    def _warm(self, worker):
        """_warmup_logical_bs_ops' compiled-op specializations."""
        warmed = set()

        @contextlib.contextmanager
        def eager_warmup():
            yield lambda t: None

        def warmup(op, *args, **kwargs):
            warmed.add(_key(op, *args, **kwargs))

        worker._relay_pad = True  # skips pad_state_rows (not under test)
        worker.verify_widths = lambda: (6, 3)
        worker._b_bucketer = lambda: types.SimpleNamespace(buckets=BUCKETS, max_val=8)
        worker._warmup_accept = lambda pbs, width: types.SimpleNamespace(
            next_seq_lens=torch.zeros(pbs, dtype=torch.int64)
        )
        with (
            mock.patch.object(base, "eager_warmup", eager_warmup),
            mock.patch.object(base, "warmup_compiled_op", warmup),
            mock.patch.object(bsw, "warmup_compiled_op", warmup),
        ):
            base.TpuSpecWorker._warmup_logical_bs_ops(worker)
        worker._relay_pad = False
        return warmed

    def test_warmup_census_no_new_specialization_after_freeze(self):
        rng = random.Random(5)
        for swa, ring_flag in (("ring", True), ("ring", False), ("map", True)):
            for on in (False, True):
                with _flags(on, ring=ring_flag):
                    worker = _worker(cap=6, width=3, swa=swa)
                    frozen = self._warm(worker)
                    step_keys = {k for k in frozen if k[0] == "select_step_rows_packed"}
                    self.assertEqual(
                        len(step_keys), len(BUCKETS) * 2 if on else 0, (swa, on)
                    )
                    serving = []
                    for pbs in BUCKETS:
                        for width in (6, 3):
                            worker.num_verify_rows = width
                            for bs in sorted({1, pbs}):
                                batch, lens, bonus = _plan(
                                    rng, bs=bs, pbs=pbs, cap=6, guards=False
                                )
                                ops = _Ops()
                                with _serving(worker, ops):
                                    _busy_step(worker, batch, lens, bonus, pbs=pbs)
                                serving += ops.keys
                            worker._idle_inputs.clear()
                            ops = _Ops()
                            with _serving(worker, ops):
                                _idle_steps(worker, pbs, 2)
                            serving += ops.keys
                    # Only ops the warmup grid covers are checked here; the draft
                    # inputs and ring rows ops keep their own warmups (off path).
                    checked = {
                        k
                        for k in serving
                        if k[0]
                        in ("select_verify_rows_packed", "select_step_rows_packed")
                    }
                    self.assertTrue(checked, (swa, on))
                    self.assertEqual(checked - frozen, set(), (swa, ring_flag, on))
                    if on:
                        self.assertEqual(
                            {k for k in checked if k[0] == "select_step_rows_packed"},
                            step_keys,
                        )

    def test_engagement_line_and_fallbacks(self):
        with _flags(True), self.assertLogs(bsw.logger, "INFO") as logs:
            worker = _worker(cap=4, width=4, swa="ring")
            _worker(cap=4, width=4, swa="ring")
        self.assertTrue(worker._step_start_rows and worker._step_start_ring)
        lines = [r for r in logs.output if "site=step_start_rows" in r]
        self.assertEqual(len(lines), 1)
        self.assertIn(
            "[dsv41] site=step_start_rows used=True why=block_worker ring_rows=True",
            lines[0],
        )
        _clear_logs()
        with _flags(True, ring=False), self.assertLogs(bsw.logger, "INFO") as logs:
            worker = _worker(cap=4, width=4, swa="ring")
        self.assertTrue(worker._step_start_rows)
        self.assertFalse(worker._step_start_ring)
        self.assertIn(
            "site=step_start_rows used=True why=block_worker ring_rows=False",
            "".join(logs.output),
        )
        # Needs the packed verify input.
        _clear_logs()
        with (
            FLAG.override(True),
            PACK.override(False),
            self.assertLogs(bsw.logger, "INFO") as logs,
        ):
            worker = _worker(cap=4, width=4, swa="ring")
        self.assertFalse(worker._step_start_rows)
        self.assertIn(
            "site=step_start_rows used=False why=verify_input_pack_off",
            "".join(logs.output),
        )
        # A subclass that does not declare the opt-in in its own body.
        _clear_logs()
        sub = type("_Sub", (bsw.TpuBlockSpecWorker,), {})
        sub.__abstractmethods__ = frozenset()
        w = object.__new__(sub)
        w._verify_input_pack = True
        with FLAG.override(True), self.assertLogs(bsw.logger, "INFO") as logs:
            self.assertFalse(bsw._step_start_rows_decision(w))
        self.assertIn(
            "site=step_start_rows used=False why=unsupported_worker=_Sub",
            "".join(logs.output),
        )
        self.assertTrue(vars(bsw.TpuBlockSpecWorker)["_supports_step_start_rows"])
        self.assertNotIn("_supports_step_start_rows", vars(TpuChainSpecWorker))
        self.assertFalse(base.TpuSpecWorker._step_start_rows)

    def test_ring_decided_after_pool_allocation_before_warmup(self):
        """The ring part is decided in init_cuda_graphs, before the base warmups
        (which warm its form), not in __init__ where the pool does not exist."""
        with _flags(True):
            worker = _worker(cap=4, width=4, swa="ring")
            self.assertTrue(worker._step_start_ring)
            worker._step_start_ring = False
            seen = []

            def base_init(self):
                seen.append(self._step_start_ring)
                raise _StopInit

            with (
                mock.patch.object(base.TpuSpecWorker, "init_cuda_graphs", base_init),
                contextlib.suppress(_StopInit),
            ):
                bsw.TpuBlockSpecWorker.init_cuda_graphs(worker)
        self.assertEqual(seen, [True])

    def test_stale_or_foreign_rows_take_the_separate_ops(self):
        """draft() and commit() take the step-start outputs only for the rows
        they were built with; other rows run the separate ops."""
        rng = random.Random(6)
        batch, lens, bonus = _plan(rng, bs=2, pbs=2, cap=4, guards=False)
        with _flags(True):
            worker = _worker(cap=4, width=4, swa="ring")
            vi = TpuSpecVerifyInput.from_batch(batch, 4, 2, pack_window=True)
            req = vi.req_pool_indices
            start = worker._select_step_start_rows(
                vi.verify_window_packed,
                lens,
                bonus_tokens=bonus,
                live_mask=req != 0,
                req_pool_indices=req,
            )
            worker._step_start = start
            other = VerifyRows(*(t.clone() for t in start.rows))
            ops = _Ops()
            with _serving(worker, ops):
                worker._forward_draft_block(
                    state=SpecState(bonus, lens, req),
                    live_mask=req != 0,
                    rows=other,
                    verify_input=vi,
                )
            self.assertEqual(ops.names(), ["build_draft_block_inputs"])
            # commit() likewise: foreign rows take draft_ring_rows.
            state = SpecState(bonus, lens, req)
            logits, accept = _logits_and_accept(other, state, req != 0, 4)
            ops = _Ops()
            with _serving(worker, ops):
                bsw.TpuBlockSpecWorker.commit(
                    worker, None, state, other, vi, logits, accept
                )
            self.assertEqual(ops.names(), ["draft_ring_rows"])
            worker._step_start = None
            # A step that raises leaves no stash behind.

            def boom(*a, **k):
                raise _StopInit

            worker.verify = boom
            with _serving(worker, _Ops()), self.assertRaises(_StopInit):
                _busy_step(worker, batch, lens, bonus, pbs=2)
            self.assertIsNone(worker._step_start)


if __name__ == "__main__":
    unittest.main()
