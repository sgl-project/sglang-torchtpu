"""SGLANG_TPU_DSV41_VERIFY_INPUT_PACK: TpuSpecVerifyInput.from_batch uploads the
verify window and the committed base as one [pbs, 2 * cap + 1] tensor, split
inside select_verify_rows_packed. Through the public entries (from_batch ->
TpuSpecWorker.step, the idle step builder, TpuBlockSpecWorker.commit's SWA
re-select) on CPU: flag off is inert; flag on gives select_verify_rows' rows
bitwise over randomized batches (row guards on/off, SWA paths); one H2D fewer
per busy step; every serving specialization is one the worker's startup warmup
already built (one per bucket x width); unsupported workers fall back, logged.

Off TPU a compiled op runs its function eagerly. The serving ops are wrapped to
return fresh copies of every output leaf, as a TPU program does."""

import contextlib
import inspect
import random
import types
import unittest
from unittest import mock

import torch
from torch.utils._pytree import tree_map

from sglang.srt.compilation.compiled_op import _specialization_key
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import base_spec_worker as base
from sglang_tpu.experimental.speculative import block_spec_worker as bsw
from sglang_tpu.experimental.speculative import spec_ops
from sglang_tpu.experimental.speculative.block_info import HostPaddedBlockDraftInput
from sglang_tpu.experimental.speculative.chain_spec_worker import TpuChainSpecWorker
from sglang_tpu.experimental.speculative.spec_ops import finalize_accept
from sglang_tpu.experimental.speculative.spec_types import (
    BucketState,
    SpecState,
    TpuSpecVerifyInput,
)

register_tpu_ci(est_time=15, suite="stage-a-test-tpu-unit", chips=1)

FLAG = tpu_envs.SGLANG_TPU_DSV41_VERIFY_INPUT_PACK
GUARDS = tpu_envs.SGLANG_TPU_SPEC_ROW_GUARDS
RING_ROWS = tpu_envs.SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS
BUCKETS = (1, 2, 4, 8)


class _Stop(Exception):
    pass


def _concrete(cls, opt_in=None):
    """A concrete stand-in for a worker class. The pack opt-in is not inherited,
    so the stand-in repeats the class's own declaration unless told otherwise."""
    if opt_in is None:
        opt_in = vars(cls).get("_supports_verify_input_pack", False)
    sub = type(f"_{cls.__name__}", (cls,), {"_supports_verify_input_pack": opt_in})
    sub.__abstractmethods__ = frozenset()
    return object.__new__(sub)


def _key(op, *args, **kwargs):
    """The compiled-op wrapper's specialization key for this call."""
    bound = inspect.signature(op.__wrapped__).bind(*args, **kwargs)
    bound.apply_defaults()
    return op.__name__, _specialization_key(False, *bound.args, **bound.kwargs)


class _Ops:
    """The two select ops as serving sees them on TPU: fresh output buffers, and
    a record of every specialization."""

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

    def patch(self, module):
        stack = contextlib.ExitStack()
        for name in ("select_verify_rows", "select_verify_rows_packed"):
            stack.enter_context(
                mock.patch.object(module, name, self.wrap(getattr(spec_ops, name)))
            )
        return stack


class _Uploads:
    """Every host -> device copy (Tensor.to(device, non_blocking=True))."""

    def __init__(self):
        self.shapes = []
        self.tensors = []

    def __enter__(self):
        real = torch.Tensor.to
        shapes, tensors = self.shapes, self.tensors

        def to(t, *args, **kwargs):
            if kwargs.get("non_blocking"):
                shapes.append(tuple(t.shape))
                tensors.append(t.clone())
            return real(t, *args, **kwargs)

        self._patch = mock.patch.object(torch.Tensor, "to", to)
        self._patch.__enter__()
        return self

    def __exit__(self, *exc):
        return self._patch.__exit__(*exc)


def _plan(rng, *, bs, pbs, cap, slots=None):
    """A planned decode batch as prepare_for_decode leaves it: host window and
    committed base for bs live rows, device lengths one commit ahead."""
    committed = torch.tensor([rng.randrange(0, 5000) for _ in range(bs)])
    candidates = torch.tensor(
        [[rng.randrange(1, 10**6) for _ in range(2 * cap)] for _ in range(bs)],
        dtype=torch.int64,
    )
    slots = slots or rng.sample(range(1, 64), bs)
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
    return batch, device_lens


def _worker(cls=bsw.TpuBlockSpecWorker, *, cap, opt_in=None):
    """A worker shell: the env decision as __init__ makes it, window = cap."""
    w = _concrete(cls, opt_in)
    type(w).verify_window_rows = cap
    w.device = torch.device("cpu")
    w.num_verify_rows = cap
    w._verify_input_pack = base._verify_input_pack_decision(w)
    w._step_host_rows = None
    w._new_step_host_rows = lambda **kw: None
    return w


def _step_rows(worker, batch, device_lens, *, pbs):
    """from_batch -> step up to the draft; the verify rows it hands the draft."""
    captured = []
    worker.draft = lambda b, bucket, rows, vi: (captured.append(rows), _raise())
    verify_input = TpuSpecVerifyInput.from_batch(
        batch,
        worker.num_verify_rows,
        pbs,
        pack_window=worker._verify_input_pack,
    )
    req = torch.zeros(pbs, dtype=torch.int64)
    req[: batch.req_pool_indices.shape[0]] = batch.req_pool_indices
    bucket = BucketState(
        key=req,
        state=SpecState(
            bonus_tokens=torch.zeros(pbs, dtype=torch.int64),
            seq_lens=device_lens,
            req_pool_indices=req,
        ),
        live_mask=req != 0,
        temperatures=None,
        top_ks=None,
    )
    with contextlib.suppress(_Stop):
        base.TpuSpecWorker.step(worker, batch, bucket, verify_input)
    (rows,) = captured
    return verify_input, rows


def _raise():
    raise _Stop


class _Ring:
    """A host draft SWA ring table of the given dtype."""

    def __init__(self, dtype=torch.int64):
        self.dtype = dtype

    def swa_ring_rows(self, *, slots, positions):
        return (slots.to(torch.int64) * 1000 + positions % 256).to(self.dtype)


def _swa_commit(worker, vi, rows, device_lens, *, pbs, cap, ring, full_to_swa):
    """TpuBlockSpecWorker.commit with the SWA re-select (no device ring rows):
    the draft KV write it issues, the select specializations and its uploads."""
    captured = []
    worker._relay_pad = False
    worker._block_draft_worker = types.SimpleNamespace(
        swa_ring_pool=ring,
        full_to_swa=full_to_swa,
        draft_context=contextlib.nullcontext,
        write_draft_kv=lambda **kw: (captured.append(kw), torch.zeros(1))[1],
    )
    worker._target_worker = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(
            ngram_embedding_manager=types.SimpleNamespace(engram_hasher=None),
            max_running_requests=8,
        )
    )
    state = SpecState(
        bonus_tokens=torch.zeros(pbs, dtype=torch.int64),
        seq_lens=device_lens,
        req_pool_indices=torch.zeros(pbs, dtype=torch.int64),
    )
    accept = finalize_accept(
        torch.zeros((pbs, cap - 1), dtype=torch.int64),
        torch.ones(pbs, dtype=torch.int64),
        torch.zeros(pbs, dtype=torch.int64),
        device_lens,
        device_lens != 0,
    )
    logits = types.SimpleNamespace(hidden_states=torch.zeros(pbs * cap, 4))
    ops = _Ops()
    with RING_ROWS.override(False), ops.patch(bsw), _Uploads() as up:
        bsw.TpuBlockSpecWorker.commit(worker, None, state, rows, vi, logits, accept)
    (write,) = captured
    return write, ops.keys, up


def _rows_equal(test, a, b, msg):
    for name in a._fields:
        x, y = getattr(a, name), getattr(b, name)
        test.assertEqual((x.dtype, x.shape), (y.dtype, y.shape), (msg, name))
        test.assertTrue(torch.equal(x, y), (msg, name))


@contextlib.contextmanager
def _flags(pack, guards=False):
    with FLAG.override(pack), GUARDS.override(guards):
        yield


class VerifyInputPackTest(CustomTestCase):
    def setUp(self):
        base._VERIFY_INPUT_PACK_LOGGED.clear()

    def test_flag_off_is_inert(self):
        rng = random.Random(0)
        batch, _ = _plan(rng, bs=2, pbs=4, cap=6)
        with FLAG.override(False), self.assertNoLogs(base.logger, "INFO"):
            worker = _worker(cap=6)
            self.assertFalse(worker._verify_input_pack)
            with _Uploads() as up:
                plan = TpuSpecVerifyInput.from_batch(batch, 6, 4)
        self.assertIsNone(plan.verify_window_packed)
        self.assertEqual(plan.verify_cache_candidates.shape, (4, 12))
        self.assertEqual(
            plan.committed_lens.tolist(), batch.seq_lens_cpu.tolist() + [0, 0]
        )
        self.assertEqual(up.shapes, [(4, 12), (4,), (4,)])
        # The default keyword is the flag-off form.
        off = TpuSpecVerifyInput.from_batch(batch, 6, 4, pack_window=False)
        for name in ("verify_cache_candidates", "committed_lens", "req_pool_indices"):
            self.assertTrue(torch.equal(getattr(off, name), getattr(plan, name)))
        idle = TpuSpecVerifyInput.idle(verify_window_rows=6, padded_bs=4, device="cpu")
        self.assertIsNone(idle.verify_window_packed)
        self.assertEqual(idle.verify_cache_candidates.shape, (4, 12))

    def test_packed_rows_bitwise_through_step(self):
        rng = random.Random(1)
        for trial in range(48):
            pbs = BUCKETS[trial % 4]
            bs = rng.randrange(1, pbs + 1)
            cap = rng.choice((2, 4, 6))
            guards = bool(trial % 2)
            batch, device_lens = _plan(rng, bs=bs, pbs=pbs, cap=cap)
            if guards and bs > 1:
                # A row outside its window writes nothing under the guards.
                device_lens[0] += 2 * cap
            got = {}
            for pack in (False, True):
                with _flags(pack, guards):
                    worker = _worker(cap=cap)
                    ops = _Ops()
                    with ops.patch(base):
                        vi, got[pack] = _step_rows(worker, batch, device_lens, pbs=pbs)
                    self.assertEqual(
                        [k[0] for k in ops.keys],
                        ["select_verify_rows_packed" if pack else "select_verify_rows"],
                    )
                    # Host copies are the plan's, either way.
                    self.assertIs(
                        vi.verify_cache_candidates_cpu,
                        batch.spec_info.tpu_verify_cache_candidates,
                    )
                    self.assertIs(
                        vi.committed_lens_cpu, batch.spec_info.tpu_committed_lens
                    )
                    if pack:
                        self.assertIsNone(vi.verify_cache_candidates)
                        self.assertIsNone(vi.committed_lens)
                        self.assertEqual(
                            vi.verify_window_packed.shape, (pbs, 2 * cap + 1)
                        )
            _rows_equal(self, got[True], got[False], (trial, pbs, bs, cap, guards))

    def test_packed_op_with_live_mask_and_guards(self):
        gen = torch.Generator().manual_seed(2)
        for pbs in BUCKETS:
            for cap in (2, 6):
                cand = torch.randint(0, 10**6, (pbs, 2 * cap), generator=gen)
                committed = torch.randint(0, 9000, (pbs,), generator=gen)
                seq = committed + torch.randint(-2, 2 * cap + 2, (pbs,), generator=gen)
                live = torch.rand(pbs, generator=gen) > 0.3
                packed = torch.cat([cand, committed[:, None]], dim=1)
                for guards in (False, True):
                    with GUARDS.override(guards):
                        for kwargs in ({}, {"live_mask": live}, {"num_rows": cap - 1}):
                            want = spec_ops.select_verify_rows(
                                cand, committed, seq, **kwargs
                            )
                            got = spec_ops.select_verify_rows_packed(
                                packed, seq, **kwargs
                            )
                            _rows_equal(self, got, want, (pbs, cap, guards, kwargs))

    def test_idle_step_rows_equal(self):
        for pbs in BUCKETS:
            got = {}
            for pack in (False, True):
                with FLAG.override(pack):
                    worker = _worker(cap=4)
                    with _Uploads() as up:
                        inputs = base.TpuSpecWorker._build_idle_step_inputs(worker, pbs)
                    got[pack] = (inputs.rows, up.shapes)
            _rows_equal(self, got[True][0], got[False][0], pbs)
            # Idle: one zero window upload instead of two.
            self.assertEqual(got[False][1][:3], [(pbs, 8), (pbs,), (pbs,)])
            self.assertEqual(got[True][1][:2], [(pbs,), (pbs, 9)])
            self.assertEqual(len(got[False][1]) - len(got[True][1]), 1)

    def test_swa_reselect_equal(self):
        """commit's SWA re-select (no device ring rows): the full_to_swa map and
        the host ring window give the same draft write rows packed or not."""
        rng = random.Random(3)
        full_to_swa = torch.randperm(10**6, generator=torch.Generator().manual_seed(3))
        for trial in range(16):
            pbs = BUCKETS[trial % 4]
            bs = rng.randrange(1, pbs + 1)
            cap = 4
            batch, device_lens = _plan(rng, bs=bs, pbs=pbs, cap=cap)
            ring = trial % 2 == 1
            got = {}
            for pack in (False, True):
                with _flags(pack):
                    worker = _worker(cap=cap)
                    with _Ops().patch(base):
                        vi, rows = _step_rows(worker, batch, device_lens, pbs=pbs)
                    write, keys, up = _swa_commit(
                        worker,
                        vi,
                        rows,
                        device_lens,
                        pbs=pbs,
                        cap=cap,
                        ring=_Ring() if ring else None,
                        full_to_swa=None if ring else full_to_swa,
                    )
                want_op = "select_verify_rows_packed" if pack else "select_verify_rows"
                self.assertEqual([k[0] for k in keys], [want_op])
                # The re-select uploads once either way.
                self.assertEqual(
                    up.shapes, [(pbs, 2 * cap + 1) if pack else (pbs, 2 * cap)]
                )
                got[pack] = write
            for key in ("positions", "cache_loc", "cache_loc_2d", "commit_lens"):
                self.assertTrue(
                    torch.equal(got[True][key], got[False][key]), (trial, key)
                )

    def test_swa_int32_table_packs_as_int64(self):
        """An int32 full_to_swa / ring table: the window is cast to int64 on the
        host before packing, so the re-select neither crashes nor meets a new
        dtype; its slots are the int64 table's (and the flag-off values)."""
        rng = random.Random(7)
        table64 = torch.randperm(10**6, generator=torch.Generator().manual_seed(7))
        for trial in range(8):
            pbs = BUCKETS[trial % 4]
            bs = rng.randrange(1, pbs + 1)
            cap = 4
            batch, device_lens = _plan(rng, bs=bs, pbs=pbs, cap=cap)
            ring = trial % 2 == 1
            got = {}
            for pack, dtype in (
                (True, torch.int32),
                (True, torch.int64),
                (False, torch.int32),
            ):
                with _flags(pack):
                    worker = _worker(cap=cap)
                    with _Ops().patch(base):
                        vi, rows = _step_rows(worker, batch, device_lens, pbs=pbs)
                    write, keys, up = _swa_commit(
                        worker,
                        vi,
                        rows,
                        device_lens,
                        pbs=pbs,
                        cap=cap,
                        ring=_Ring(dtype) if ring else None,
                        full_to_swa=None if ring else table64.to(dtype),
                    )
                if pack:
                    self.assertEqual(up.shapes, [(pbs, 2 * cap + 1)])
                    self.assertEqual(up.tensors[0].dtype, torch.int64)
                got[(pack, dtype)] = (write, keys)
            w32, k32 = got[(True, torch.int32)]
            w64, k64 = got[(True, torch.int64)]
            # Same specialization as the int64 table (the warmed one).
            self.assertEqual(k32, k64)
            for key in ("positions", "cache_loc", "cache_loc_2d"):
                self.assertEqual(w32[key].dtype, w64[key].dtype, key)
                self.assertTrue(torch.equal(w32[key], w64[key]), (trial, key))
                off = got[(False, torch.int32)][0][key]
                self.assertTrue(torch.equal(w32[key], off.to(torch.int64)), key)

    def test_idle_step_swa_reselect_is_all_padding(self):
        """On an idle step (bs = 0) the SWA re-select packs a 0-row window with
        0 lengths: one all-zero [pbs, 2W + 1] upload, never a padded_bs-row
        window against 0 lengths; the rows equal the flag-off idle rows."""
        for ring in (False, True):
            for pbs in BUCKETS:
                cap = 4
                got = {}
                for pack in (False, True):
                    with _flags(pack):
                        worker = _worker(cap=cap)
                        with _Ops().patch(base):
                            inputs = base.TpuSpecWorker._build_idle_step_inputs(
                                worker, pbs
                            )
                        vi = inputs.verify_input
                        self.assertEqual(vi.seq_lens_cpu.shape, (0,))
                        worker._block_draft_worker = types.SimpleNamespace(
                            swa_ring_pool=_Ring() if ring else None,
                            full_to_swa=None if ring else torch.arange(100),
                        )
                        swa = worker._draft_swa_candidates(vi)
                        self.assertEqual(tuple(swa.shape), (0, 2 * cap))
                        write, keys, up = _swa_commit(
                            worker,
                            vi,
                            inputs.rows,
                            inputs.seq_lens,
                            pbs=pbs,
                            cap=cap,
                            ring=_Ring() if ring else None,
                            full_to_swa=None if ring else torch.arange(100),
                        )
                    if pack:
                        self.assertEqual(up.shapes, [(pbs, 2 * cap + 1)])
                        self.assertFalse(up.tensors[0].any())
                    got[pack] = write
                for key in ("positions", "cache_loc", "cache_loc_2d", "commit_lens"):
                    self.assertTrue(
                        torch.equal(got[True][key], got[False][key]), (ring, pbs, key)
                    )

    def test_h2d_census_one_fewer_upload_per_busy_step(self):
        rng = random.Random(4)
        for pbs in BUCKETS:
            for bs in sorted({1, pbs}):
                batch, device_lens = _plan(rng, bs=bs, pbs=pbs, cap=6)
                shapes = {}
                for pack in (False, True):
                    with FLAG.override(pack):
                        worker = _worker(cap=6)
                        with _Uploads() as up, _Ops().patch(base):
                            _step_rows(worker, batch, device_lens, pbs=pbs)
                        shapes[pack] = up.shapes
                pool_rows = [(pbs,)] if bs != pbs else []
                self.assertEqual(shapes[False], [(pbs, 12), (pbs,)] + pool_rows)
                self.assertEqual(shapes[True], [(pbs, 13)] + pool_rows)

    def _warm(self, worker, *, pack):
        """_warmup_logical_bs_ops' H2D shapes and select specializations."""
        warmed_ops, warmed_h2d = set(), set()

        @contextlib.contextmanager
        def eager_warmup():
            yield lambda t: warmed_h2d.add((tuple(t.shape), t.dtype))

        def warmup(op, *args, **kwargs):
            warmed_ops.add(_key(op, *args, **kwargs))

        worker._relay_pad = True  # skips pad_state_rows (not under test)
        worker.verify_widths = lambda: (6, 3)
        worker._b_bucketer = lambda: types.SimpleNamespace(buckets=BUCKETS, max_val=8)
        worker._target_worker = types.SimpleNamespace(
            model_runner=types.SimpleNamespace(max_running_requests=8)
        )
        worker._warmup_accept = lambda pbs, width: types.SimpleNamespace(
            next_seq_lens=torch.zeros(pbs, dtype=torch.int64)
        )
        with (
            FLAG.override(pack),
            mock.patch.object(base, "eager_warmup", eager_warmup),
            mock.patch.object(base, "warmup_compiled_op", warmup),
        ):
            base.TpuSpecWorker._warmup_logical_bs_ops(worker)
        return warmed_ops, warmed_h2d

    def test_warm_shape_census(self):
        rng = random.Random(5)
        for pack in (False, True):
            with FLAG.override(pack):
                worker = _worker(cap=6)
            warmed_ops, warmed_h2d = self._warm(worker, pack=pack)
            name = "select_verify_rows_packed" if pack else "select_verify_rows"
            # One specialization per bucket x width, of the op serving takes.
            self.assertEqual({k[0] for k in warmed_ops}, {name})
            self.assertEqual(len(warmed_ops), len(BUCKETS) * 2)
            frozen = set(warmed_ops)
            serving = []
            for pbs in BUCKETS:
                for width in (6, 3):
                    for bs in sorted({1, pbs}):
                        batch, device_lens = _plan(rng, bs=bs, pbs=pbs, cap=6)
                        with FLAG.override(pack):
                            worker.num_verify_rows = width
                            ops = _Ops()
                            with _Uploads() as up, ops.patch(base):
                                _step_rows(worker, batch, device_lens, pbs=pbs)
                            serving += ops.keys
                            for shape in up.shapes:
                                self.assertIn((shape, torch.int64), warmed_h2d, shape)
                            vi, rows = _step_rows(worker, batch, device_lens, pbs=pbs)
                            _, keys, up = _swa_commit(
                                worker,
                                vi,
                                rows,
                                device_lens,
                                pbs=pbs,
                                cap=width,
                                ring=None,
                                # int32 packs as int64; flag off uploads the
                                # table's dtype, so give it today's int64.
                                full_to_swa=torch.arange(
                                    10**6, dtype=torch.int32 if pack else torch.int64
                                ),
                            )
                            serving += keys
                            for t in up.tensors:
                                self.assertIn((tuple(t.shape), t.dtype), warmed_h2d)
                            worker._relay_pad = True
                    with FLAG.override(pack):
                        worker._verify_input_pack = pack
                        ops = _Ops()
                        with _Uploads() as up, ops.patch(base):
                            base.TpuSpecWorker._build_idle_step_inputs(worker, pbs)
                        serving += ops.keys
                        for shape in up.shapes:
                            self.assertIn((shape, torch.int64), warmed_h2d, shape)
            self.assertEqual(set(serving) - frozen, set(), pack)
            self.assertEqual(set(serving), frozen, pack)
            packed = {((p, 13), torch.int64) for p in BUCKETS}
            unpacked = {((p, 12), torch.int64) for p in BUCKETS}
            # Only the window shape serving uploads is warmed.
            self.assertTrue((packed if pack else unpacked) <= warmed_h2d)
            self.assertFalse((unpacked if pack else packed) & warmed_h2d)

    def test_fallbacks(self):
        # An unsupported worker keeps the two uploads, logged once.
        with FLAG.override(True), self.assertLogs(base.logger, "INFO") as logs:
            first = _worker(TpuChainSpecWorker, cap=4)
            second = _worker(TpuChainSpecWorker, cap=4)
        self.assertFalse(first._verify_input_pack or second._verify_input_pack)
        lines = [r for r in logs.output if "site=verify_input_pack" in r]
        self.assertEqual(len(lines), 1)
        self.assertIn(
            "[dsv41] site=verify_input_pack used=False "
            "why=unsupported_worker=_TpuChainSpecWorker",
            lines[0],
        )
        # Page-addressed drafts have no token-slot window: nothing to pack or upload.
        rng = random.Random(6)
        batch, _ = _plan(rng, bs=2, pbs=2, cap=4)
        with (
            mock.patch.object(
                HostPaddedBlockDraftInput, "needs_verify_cache_locs", False
            ),
            _Uploads() as up,
        ):
            plan = TpuSpecVerifyInput.from_batch(batch, 4, 2, pack_window=True)
        self.assertEqual(up.shapes, [])
        self.assertIsNone(plan.verify_window_packed)
        self.assertIsNone(plan.verify_cache_candidates)
        self.assertIsNone(plan.committed_lens)
        self.assertIsNone(plan.committed_lens_cpu)

    def test_subclass_does_not_inherit_the_opt_in(self):
        # A subclass that does not declare the opt-in in its own body.
        sub = type("_Sub", (bsw.TpuBlockSpecWorker,), {})
        sub.__abstractmethods__ = frozenset()
        with FLAG.override(True), self.assertLogs(base.logger, "INFO") as logs:
            used = base._verify_input_pack_decision(object.__new__(sub))
        self.assertFalse(used)
        self.assertIn(
            "site=verify_input_pack used=False why=unsupported_worker=_Sub",
            "".join(logs.output),
        )
        # The real class declares it in its own body.
        self.assertTrue(vars(bsw.TpuBlockSpecWorker)["_supports_verify_input_pack"])
        self.assertNotIn("_supports_verify_input_pack", vars(TpuChainSpecWorker))

    def test_packed_upload_guards(self):
        from sglang_tpu.experimental.speculative.spec_utils import (
            padded_h2d_with_column,
        )

        rows = torch.arange(6, dtype=torch.int32).reshape(2, 3)
        col = torch.tensor([7, 8], dtype=torch.int64)
        out = padded_h2d_with_column(rows, col, 4, "cpu")
        self.assertEqual(out.dtype, torch.int64)
        self.assertEqual(out.tolist(), [[0, 1, 2, 7], [3, 4, 5, 8], [0] * 4, [0] * 4])
        with self.assertRaises(AssertionError):
            padded_h2d_with_column(rows, col, 1, "cpu")
        with self.assertRaises(AssertionError):
            padded_h2d_with_column(rows.float(), col, 4, "cpu")

    def test_engagement_line(self):
        with FLAG.override(True), self.assertLogs(base.logger, "INFO") as logs:
            worker = _worker(cap=4)
            _worker(cap=4)
        self.assertTrue(worker._verify_input_pack)
        lines = [r for r in logs.output if "site=verify_input_pack" in r]
        self.assertEqual(len(lines), 1)
        self.assertIn(
            "[dsv41] site=verify_input_pack used=True why=block_worker", lines[0]
        )


if __name__ == "__main__":
    unittest.main()
