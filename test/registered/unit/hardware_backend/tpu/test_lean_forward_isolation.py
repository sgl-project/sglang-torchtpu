"""SGLANG_TPU_LEAN_FORWARD_ISOLATION: the lean Scheduler._forward_isolation leaves the
batch and the overlap record buffer exactly as the upstream context manager does."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-test-cpu")

import dataclasses
import random
import unittest
from types import SimpleNamespace

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.plugins.hook_registry import _wrap_fn
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import lean_forward_isolation as lfi

TARGET = "sglang.srt.managers.scheduler.Scheduler._forward_isolation"
UPSTREAM = Scheduler._forward_isolation
NAMES = [f.name for f in dataclasses.fields(ScheduleBatch)]


class _Algo:
    def __init__(self, spec):
        self.spec = spec

    def is_none(self):
        return not self.spec


_ALGO = {True: _Algo(True), False: _Algo(False)}


class _Boom(Exception):
    pass


_SENTINEL = _Boom("worker failure")


class _SamplingInfo:
    def __init__(self, tag):
        self.tag = tag

    def copy_for_forward(self):
        return _SamplingInfo(self.tag + "/fwd")


class _Release:
    def __init__(self):
        self.deferred = []

    def defer(self, entry):
        self.deferred.append(entry)


def _batch(spec, seed, objs=None):
    b = object.__new__(ScheduleBatch)
    for i, name in enumerate(NAMES):
        object.__setattr__(b, name, objs[i] if objs is not None else object())
    b.spec_algorithm = _ALGO[spec]
    b.sampling_info = _SamplingInfo(f"s{seed}")
    return b


def _scheduler(uocr):
    s = object.__new__(Scheduler)
    s.batch_record_ct = 0
    s.batch_record_buf = [None, None]
    s.uocr_runtime = SimpleNamespace(overlap_release=_Release()) if uocr else None
    return s


_INSTALLED = {}


def setUpModule():
    """Install the hook on Scheduler as the plugin does (AROUND wrapper)."""
    with tpu_envs.SGLANG_TPU_LEAN_FORWARD_ISOLATION.override(True):
        ((target, hook, kind),) = lfi.hook_specs()
    assert target == TARGET
    _INSTALLED["wrapper"] = _wrap_fn(UPSTREAM, hook, kind)
    Scheduler._forward_isolation = _INSTALLED["wrapper"]


def tearDownModule():
    Scheduler._forward_isolation = UPSTREAM


def _isolation_fn(lean):
    """Upstream, or Scheduler._forward_isolation as installed by the plugin."""
    return Scheduler.__dict__["_forward_isolation"] if lean else UPSTREAM


def _plan(seed, rounds=3):
    """Shared objects: the batch's field values and, per forward, the rebinds
    (8 new objects, one field rebound to its current object, a worker sampling_info)."""
    rng = random.Random(seed)
    objs = [object() for _ in NAMES]
    plan = []
    for _ in range(rounds):
        picks = rng.sample(
            [n for n in NAMES if n not in ("sampling_info", "spec_algorithm")], 9
        )
        plan.append(
            [(n, object()) for n in picks[:8]]
            + [(picks[8], None)]  # None: rebind to the object it holds now
            + [("sampling_info", _SamplingInfo("worker"))]
        )
    return objs, plan


def _run(lean, spec, overlap, uocr, seed, raise_inside, shared):
    objs, plan = shared
    batch = _batch(spec, seed, objs)
    si0 = batch.sampling_info
    sched = _scheduler(uocr)
    iso = _isolation_fn(lean)
    trace = []
    raised = []
    for ops in plan:
        try:
            with iso(sched, batch, overlap=overlap):
                fwd_si = batch.sampling_info
                for name, value in ops:
                    setattr(
                        batch, name, getattr(batch, name) if value is None else value
                    )
                if raise_inside:
                    raise _SENTINEL
        except _Boom as e:
            raised.append(e)
        rec = [
            None if e is None else (type(e), e[0], tuple(e[1]), tuple(e[2:]))
            for e in sched.batch_record_buf
        ]
        trace.append(
            (
                tuple(getattr(batch, n) for n in NAMES),
                fwd_si.tag,
                rec,
                sched.batch_record_ct,
            )
        )
    assert raised == ([_SENTINEL] * len(plan) if raise_inside else []), raised
    deferred = list(sched.uocr_runtime.overlap_release.deferred) if uocr else []
    return batch, si0, trace, deferred


class TestLeanForwardIsolation(unittest.TestCase):
    def test_off_by_default_and_registered_when_on(self):
        self.assertEqual(lfi.hook_specs(), [])
        with tpu_envs.SGLANG_TPU_LEAN_FORWARD_ISOLATION.override(True):
            ((target, _, kind),) = lfi.hook_specs()
        self.assertEqual(target, TARGET)
        self.assertEqual(kind.name, "AROUND")

    def test_not_in_plugin_hook_list_by_default(self):
        import sglang_tpu.hooks as hooks_pkg

        targets = [t for t, _, _ in hooks_pkg.HOOKS]
        self.assertNotIn(TARGET, targets)

    def test_matches_upstream_every_mode(self):
        for spec in (True, False):
            for overlap in (True, False):
                for uocr in (True, False):
                    for raise_inside in (False, True):
                        for seed in range(4):
                            self._check(spec, overlap, uocr, seed, raise_inside)

    def _check(self, spec, overlap, uocr, seed, raise_inside):
        msg = (spec, overlap, uocr, seed, raise_inside)
        shared = _plan(seed)
        ba, si_a, ta, da = _run(False, spec, overlap, uocr, seed, raise_inside, shared)
        bb, si_b, tb, db = _run(True, spec, overlap, uocr, seed, raise_inside, shared)
        if spec:
            # Upstream semantics, checked directly: all fields back to the originals.
            for n, x, orig in zip(NAMES, ta[-1][0], shared[0]):
                if n not in ("sampling_info", "spec_algorithm"):
                    self.assertIs(x, orig, (n,) + msg)
        self.assertEqual(len(ta), len(tb))
        for (fa, tag_a, rec_a, ct_a), (fb, tag_b, rec_b, ct_b) in zip(ta, tb):
            self.assertEqual(tag_a, tag_b, msg)
            self.assertEqual(ct_a, ct_b, msg)
            # Field by field, the same object (sampling_info differs per run:
            # each run makes its own _SamplingInfo, compared by tag).
            for n, x, y in zip(NAMES, fa, fb):
                if n == "sampling_info":
                    self.assertEqual(x.tag, y.tag, (n,) + msg)
                else:
                    self.assertIs(x, y, (n,) + msg)
            for ea, eb in zip(rec_a, rec_b):
                self.assertEqual(ea is None, eb is None, msg)
                if ea is None:
                    continue
                self.assertIs(ea[0], list, msg)
                self.assertIs(eb[0], list, msg)
                self.assertIs(ea[1], ba, msg)
                self.assertIs(eb[1], bb, msg)
                self.assertEqual(ea[3], eb[3], msg)
                ea, eb = ea[1:], eb[1:]
                self.assertEqual(len(ea[1]), len(eb[1]), msg)
                for n, x, y in zip(NAMES, ea[1], eb[1]):
                    if n == "sampling_info":
                        self.assertEqual(x.tag, y.tag, (n,) + msg)
                    else:
                        self.assertIs(x, y, (n,) + msg)
        self.assertEqual(len(da), len(db), msg)
        for ea, eb in zip(da, db):
            self.assertIsInstance(eb, list, msg)
            self.assertEqual(len(ea), len(eb), msg)
        self.assertEqual(ta[-1][0][NAMES.index("sampling_info")].tag, f"s{seed}", msg)

    def test_record_slot_holds_post_swap_values(self):
        """The overlap record is [batch, every field after the sampling_info swap],
        as record_batch_in_overlap builds it."""
        for lean in (False, True):
            batch = _batch(True, 0)
            sched = _scheduler(True)
            iso = _isolation_fn(lean)
            with iso(sched, batch, overlap=True):
                expect = [getattr(batch, n) for n in NAMES]
                rec_batch, rec = sched.batch_record_buf[sched.batch_record_ct]
                self.assertIs(rec_batch, batch)
                self.assertEqual(len(rec), len(NAMES))
                for n, got, want in zip(NAMES, rec, expect):
                    self.assertIs(got, want, (lean, n))
                self.assertIsInstance(rec, list)  # extend() target downstream

    def test_retired_entry_deferred_once_per_wrap(self):
        for lean in (False, True):
            batch = _batch(True, 1)
            sched = _scheduler(True)
            iso = _isolation_fn(lean)
            entries = []
            for _ in range(4):
                with iso(sched, batch, overlap=True):
                    entries.append(sched.batch_record_buf[sched.batch_record_ct])
            deferred = sched.uocr_runtime.overlap_release.deferred
            self.assertEqual(len(deferred), 2, lean)
            self.assertIs(deferred[0], entries[0], lean)
            self.assertIs(deferred[1], entries[1], lean)

    def _sub_scheduler(self, method):
        Sub = type("Sub", (Scheduler,), {"record_batch_in_overlap": method})
        sched = object.__new__(Sub)
        sched.batch_record_ct = 0
        sched.batch_record_buf = [None, None]
        sched.uocr_runtime = None
        return sched

    def test_overridden_record_method_is_called_no_latch(self):
        """A subclass, hook-wrapped or instance record_batch_in_overlap is called,
        not bypassed; a later plain Scheduler still takes the inline record."""
        calls = []

        def override(self, batch):
            calls.append(batch)

        wrapped = lambda self, batch: calls.append(batch)  # noqa: E731
        wrapped.__wrapped__ = Scheduler.record_batch_in_overlap
        iso = _isolation_fn(True)
        for method in (override, wrapped):
            calls.clear()
            sched = self._sub_scheduler(method)
            batch = _batch(True, 2)
            with iso(sched, batch, overlap=True):
                pass
            self.assertEqual(calls, [batch])
            self.assertEqual(sched.batch_record_buf, [None, None])
        # Instance attribute override.
        calls.clear()
        sched = _scheduler(False)
        sched.record_batch_in_overlap = lambda batch: calls.append(batch)
        batch = _batch(True, 4)
        with iso(sched, batch, overlap=True):
            pass
        self.assertEqual(calls, [batch])
        self.assertEqual(sched.batch_record_buf, [None, None])
        # A plain scheduler afterwards: inline record, slot 1 filled.
        sched = _scheduler(False)
        batch = _batch(True, 5)
        with iso(sched, batch, overlap=True):
            pass
        self.assertIs(sched.batch_record_buf[1][0], batch)

    def test_outer_record_entry_extendable_and_retained(self):
        """The scheduler extends the outer slot entry with extra_keep_alive_refs;
        the refs survive to the retirement defer."""
        for lean in (False, True):
            batch = _batch(True, 6)
            sched = _scheduler(True)
            iso = _isolation_fn(lean)
            keep = object()
            with iso(sched, batch, overlap=True):
                sched.batch_record_buf[sched.batch_record_ct].extend([keep])
            for _ in range(2):
                with iso(sched, batch, overlap=True):
                    pass
            (retired,) = sched.uocr_runtime.overlap_release.deferred
            self.assertIs(retired[0], batch, lean)
            self.assertIs(retired[-1], keep, lean)

    def test_sampling_info_none_and_release_none(self):
        for lean in (False, True):
            batch = _batch(True, 7)
            batch.sampling_info = None
            sched = _scheduler(True)
            sched.uocr_runtime.overlap_release = None
            iso = _isolation_fn(lean)
            for _ in range(3):
                with iso(sched, batch, overlap=True):
                    self.assertIsNone(batch.sampling_info)
            self.assertIsNone(batch.sampling_info)

    def test_deleted_field_is_restored(self):
        for lean in (False, True):
            batch = _batch(True, 8)
            reqs = batch.reqs
            with _isolation_fn(lean)(_scheduler(False), batch, overlap=False):
                del batch.reqs
            self.assertIs(batch.reqs, reqs, lean)

    def _no_lean_calls(self, fn):
        hits = []
        orig = lfi._lean
        lfi._lean = lambda *a: hits.append(a) or orig(*a)
        try:
            fn()
        finally:
            lfi._lean = orig
        return hits

    def test_upstream_source_change_falls_back(self):
        """A changed upstream (pinned digest mismatch) runs the hooked callable."""
        saved_pin, saved_checked = dict(lfi.PINNED_SOURCE), dict(lfi._CHECKED)
        try:
            lfi.PINNED_SOURCE["_forward_isolation"] = "0" * 64
            lfi._CHECKED.clear()
            batch = _batch(True, 9)
            reqs = batch.reqs

            def body():
                with _isolation_fn(True)(_scheduler(False), batch, overlap=True):
                    batch.reqs = object()

            self.assertEqual(self._no_lean_calls(body), [])
            self.assertIs(batch.reqs, reqs)  # upstream restored it
        finally:
            lfi.PINNED_SOURCE.update(saved_pin)
            lfi._CHECKED.clear()
            lfi._CHECKED.update(saved_checked)

    def test_unsupported_wrapper_shapes_fall_back(self):
        """An extra decorator under @contextmanager, or a functools.wraps generator
        wrapper over the upstream generator, runs the hooked callable unchanged."""
        import functools
        from contextlib import contextmanager

        gen = UPSTREAM.__wrapped__

        def deco(f):
            @functools.wraps(f)
            def inner(*a, **k):
                return f(*a, **k)

            return inner

        @functools.wraps(gen)
        def gen_wrapper(*a, **k):
            yield from gen(*a, **k)

        shapes = (contextmanager(deco(gen)), contextmanager(gen_wrapper))
        for shape in shapes:
            hook = lfi.lean_forward_isolation
            batch = _batch(True, 10)
            reqs = batch.reqs
            sched = _scheduler(False)

            def body(shape=shape):
                with hook(shape, sched, batch, overlap=False):
                    batch.reqs = object()

            self.assertEqual(self._no_lean_calls(body), [], shape)
            self.assertIs(batch.reqs, reqs)

    def test_other_schedulers_bound_recorder_is_called(self):
        calls = []
        other = _scheduler(False)
        sched = _scheduler(False)
        sched.record_batch_in_overlap = other.record_batch_in_overlap
        batch = _batch(True, 11)
        with _isolation_fn(True)(sched, batch, overlap=True):
            pass
        self.assertEqual(sched.batch_record_buf, [None, None])
        self.assertIs(other.batch_record_buf[1][0], batch)

    def test_pinned_digests_match_this_tree(self):
        self.assertTrue(lfi._iso_supported(UPSTREAM))
        self.assertEqual(
            lfi.source_digest(UPSTREAM.__wrapped__),
            lfi.PINNED_SOURCE["_forward_isolation"],
        )
        self.assertEqual(
            lfi.source_digest(Scheduler.record_batch_in_overlap),
            lfi.PINNED_SOURCE["record_batch_in_overlap"],
        )

    def test_restores_only_changed_fields(self):
        """Exit setattrs exactly the rebound fields (the saving), nothing else."""
        batch = _batch(True, 3)
        set_names = []

        class Spy(ScheduleBatch):
            pass

        spy = object.__new__(Spy)
        for n in NAMES:
            object.__setattr__(spy, n, getattr(batch, n))
        orig_setattr = object.__setattr__

        def spy_setattr(self, name, value):
            set_names.append(name)
            orig_setattr(self, name, value)

        Spy.__setattr__ = spy_setattr
        sched = _scheduler(False)
        with _isolation_fn(True)(sched, spy, overlap=False):
            set_names.clear()
            spy.seq_lens = object()
            spy.input_ids = spy.input_ids  # same object
            set_names.clear()
        self.assertEqual(sorted(set_names), ["sampling_info", "seq_lens"])


if __name__ == "__main__":
    unittest.main()
