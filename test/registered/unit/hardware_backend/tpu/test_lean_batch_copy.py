"""SGLANG_TPU_LEAN_BATCH_COPY: the lean ScheduleBatch.copy equals the upstream copy
field by field (values, identities, __dict__ order), recursively."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import dataclasses
import random
import unittest

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import lean_batch_copy as lbc

UPSTREAM = ScheduleBatch.copy
NAMES = [f.name for f in dataclasses.fields(ScheduleBatch)]


def setUpModule():
    with tpu_envs.SGLANG_TPU_LEAN_BATCH_COPY.override(True):
        ((target, hook, kind),) = lbc.hook_specs()
    assert target == "sglang.srt.managers.schedule_batch.ScheduleBatch.copy"
    assert kind is HookType.AROUND
    ScheduleBatch.copy = _wrap_fn(UPSTREAM, hook, kind)


def tearDownModule():
    ScheduleBatch.copy = UPSTREAM


def _batch(rng, depth=0):
    b = object.__new__(ScheduleBatch)
    for n in NAMES:
        object.__setattr__(b, n, object() if rng.random() < 0.8 else None)
    b.reqs = [object() for _ in range(rng.randrange(0, 4))]
    if "mixed_verify_batch" in NAMES:
        b.mixed_verify_batch = (
            _batch(rng, depth + 1) if depth == 0 and rng.random() < 0.5 else None
        )
    return b


def _same(test, x, y, msg):
    test.assertIs(type(x), type(y), msg)
    test.assertEqual(list(x.__dict__), list(y.__dict__), msg)  # field order
    for n in NAMES:
        a, b = getattr(x, n), getattr(y, n)
        if n == "reqs":
            test.assertEqual(a, b, msg)
            test.assertIsNot(a, b, msg)
        elif n == "mixed_verify_batch" and a is not None:
            _same(test, a, b, msg + ("mvb",))
        else:
            test.assertIs(a, b, (n,) + msg)


class TestLeanBatchCopy(unittest.TestCase):
    def test_off_by_default(self):
        self.assertEqual(lbc.hook_specs(), [])

    def test_same_as_upstream_random_batches(self):
        rng = random.Random(5)
        for i in range(200):
            src = _batch(rng)
            ref = UPSTREAM(src)
            got = ScheduleBatch.copy(src)
            _same(self, ref, got, (i,))
            self.assertIsNot(got.reqs, src.reqs)

    def test_real_init_defaults_match(self):
        """A copy of a batch built by __init__ equals upstream (defaults included)."""
        src = ScheduleBatch(reqs=[object()], forward_mode=object())
        _same(self, UPSTREAM(src), ScheduleBatch.copy(src), ())

    def test_subclass_and_pin_mismatch_use_upstream(self):
        class Sub(ScheduleBatch):
            pass

        rng = random.Random(1)
        src = _batch(rng)
        src.__class__ = Sub
        got = ScheduleBatch.copy(src)
        self.assertIs(type(got), ScheduleBatch)  # upstream builds ScheduleBatch
        saved_pin, saved = lbc.PINNED_SOURCE, dict(lbc._state)
        try:
            lbc.PINNED_SOURCE = "0" * 64
            lbc._state.clear()
            src2 = _batch(rng)
            self.assertIsNone(lbc._plan(ScheduleBatch, UPSTREAM))
            _same(self, UPSTREAM(src2), ScheduleBatch.copy(src2), ())
        finally:
            lbc.PINNED_SOURCE = saved_pin
            lbc._state.clear()
            lbc._state.update(saved)

    def test_pinned_digest_matches_tree(self):
        lbc._state.clear()
        self.assertIsNotNone(lbc._plan(ScheduleBatch, UPSTREAM))

    def test_lean_path_skips_init(self):
        """Engagement: with the plan cached, a copy succeeds while __init__ raises
        (the lean path never calls it); the upstream copy would raise."""
        src = ScheduleBatch(reqs=[object()], forward_mode=object())
        lbc._state.clear()
        self.assertIsNotNone(lbc._plan(ScheduleBatch, UPSTREAM))
        real = ScheduleBatch.__dict__["__init__"]

        def boom(self, *a, **k):
            raise AssertionError("ScheduleBatch.__init__ called")

        ScheduleBatch.__init__ = boom
        try:
            got = ScheduleBatch.copy(src)
            self.assertIs(type(got), ScheduleBatch)
            with self.assertRaises(AssertionError):
                UPSTREAM(src)
        finally:
            ScheduleBatch.__init__ = real
            lbc._state.clear()

    def test_constructor_drift_falls_back(self):
        """A custom __init__ or an init=False field disables the lean copy."""
        orig_init = ScheduleBatch.__dict__["__init__"]

        def custom(self, *a, **k):
            orig_init(self, *a, **k)

        try:
            lbc._state.clear()
            ScheduleBatch.__init__ = custom
            self.assertIsNone(lbc._plan(ScheduleBatch, UPSTREAM))
        finally:
            ScheduleBatch.__init__ = orig_init
            lbc._state.clear()
        f = dataclasses.fields(ScheduleBatch)[-1]
        saved = f.init
        try:
            f.init = False
            self.assertIsNone(lbc._plan(ScheduleBatch, UPSTREAM))
        finally:
            f.init = saved
            lbc._state.clear()
        self.assertIsNotNone(lbc._plan(ScheduleBatch, UPSTREAM))

    def test_registered_before_other_copy_hooks(self):
        """With the env on, the plugin registers it before every other
        ScheduleBatch.copy hook, so it wraps the bare upstream copy and their
        AFTER callbacks run on its result."""
        import importlib

        import sglang_tpu.hooks as hooks_pkg

        target = "sglang.srt.managers.schedule_batch.ScheduleBatch.copy"
        try:
            with tpu_envs.SGLANG_TPU_LEAN_BATCH_COPY.override(True):
                importlib.reload(hooks_pkg)
                order = [h for t, h, _ in hooks_pkg.HOOKS if t == target]
        finally:
            importlib.reload(hooks_pkg)
        self.assertGreaterEqual(len(order), 1)
        self.assertIs(order[0], lbc.lean_batch_copy)


if __name__ == "__main__":
    unittest.main()
