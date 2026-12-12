# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_DEFER_DROP: the pool tensors a handback
swaps out stay alive until the next handback on the same pool.

- Every test_kv_handback case runs again with the flag on, with and without the
  lean loop: same swap, rebind and copy decisions, same pool contents;
- a swapped-out tensor outlives its handback and dies at the next handback on
  its pool (any executable's), never on another pool's; at most one step of
  tensors is kept per pool; copy_ fallbacks keep nothing."""

import gc
import os
import sys
import weakref
from contextlib import ExitStack

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.compilation import kv_handback
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_kv_handback as base  # noqa: E402  (sibling module)
import test_kv_handback_lean as lean  # noqa: E402  (sibling module)


class _DeferDropCase(base.TestKVHandback):
    LEAN = False

    def setUp(self):
        super().setUp()
        stack = ExitStack()
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_DEFER_DROP.override(True)
        )
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN.override(self.LEAN)
        )
        self.addCleanup(stack.close)
        self.addCleanup(kv_handback.release_deferred)
        kv_handback.release_deferred()

    def _steps(self, pool, handback, count, value=1.0):
        for step in range(count):
            handback(pool.get_state(), [torch.full((4,), value + step)])

    def test_defer_drop_is_engaged(self):
        handback = base.KVHandback(base._Pool([torch.zeros(4)]))
        self.assertTrue(handback.defer_drop)
        self.assertEqual(handback.lean, self.LEAN)

    def test_swapped_out_tensor_dies_at_the_next_handback(self):
        pool = base._Pool([torch.zeros(4)])
        handback = base.KVHandback(pool)
        old = weakref.ref(pool.buffers[0])
        handback(pool.get_state(), [torch.ones(4)])
        gc.collect()
        self.assertIsNotNone(old(), "dropped inside the handback")
        self.assertEqual(handback.swapped, 1)
        self.assertEqual(pool.buffers[0].tolist(), [1.0] * 4)
        installed = weakref.ref(pool.buffers[0])
        handback(pool.get_state(), [torch.full((4,), 2.0)])
        gc.collect()
        self.assertIsNone(old())
        self.assertIsNotNone(installed(), "kept until the handback after")
        self.assertEqual(handback.released, 1)
        self.assertEqual(handback.fast_checks, 1)  # deferral leaves the guard as is
        self.assertEqual(pool.buffers[0].tolist(), [2.0] * 4)

    def test_at_most_one_step_is_kept(self):
        pool = base._Pool([torch.zeros(4) for _ in range(3)])
        handback = base.KVHandback(pool)
        refs = []
        for step in range(6):
            refs.append([weakref.ref(t) for t in pool.buffers])
            handback(
                pool.get_state(), [torch.full((4,), float(step)) for _ in range(3)]
            )
        gc.collect()
        alive = [sum(ref() is not None for ref in step) for step in refs]
        # The last call's swapped-out tensors are kept; every older one is gone.
        self.assertEqual(alive, [0, 0, 0, 0, 0, 3])
        self.assertEqual(handback.swapped, 18)
        self.assertEqual(handback.released, 15)

    def test_copy_fallback_keeps_nothing(self):
        pool = base._Pool([torch.zeros(4)])
        handback = base.KVHandback(pool)
        holder = pool.buffers[0]
        handback(pool.get_state(), [torch.ones(4)])
        self.assertEqual(handback.copied, 1)
        self.assertIs(pool.buffers[0], holder)
        self.assertEqual(kv_handback.release_deferred(pool), 0)

    def test_another_handback_on_the_pool_releases(self):
        pool = base._Pool([torch.zeros(4)])
        a, b = base.KVHandback(pool), base.KVHandback(pool)
        old = weakref.ref(pool.buffers[0])
        a(pool.get_state(), [torch.ones(4)])
        b(pool.get_state(), [torch.full((4,), 2.0)])
        gc.collect()
        self.assertIsNone(old())
        self.assertEqual(b.released, 1)
        self.assertEqual(pool.buffers[0].tolist(), [2.0] * 4)

    def test_pools_are_independent(self):
        first, second = base._Pool([torch.zeros(4)]), base._Pool([torch.zeros(4)])
        old = weakref.ref(first.buffers[0])
        base.KVHandback(first)(first.get_state(), [torch.ones(4)])
        other = base.KVHandback(second)
        self._steps(second, other, 3)
        gc.collect()
        self.assertIsNotNone(old(), "another pool's handback dropped it")
        self.assertEqual(kv_handback.release_deferred(first), 1)
        gc.collect()
        self.assertIsNone(old())

    def test_release_deferred_drops_every_pool(self):
        pools = [base._Pool([torch.zeros(4), torch.zeros(4)]) for _ in range(2)]
        for pool in pools:
            base.KVHandback(pool)(pool.get_state(), [torch.ones(4), torch.ones(4)])
        self.assertEqual(kv_handback.release_deferred(), 4)
        self.assertEqual(kv_handback.release_deferred(), 0)

    def test_values_match_the_copy_reference(self):
        torch.manual_seed(0)
        pool = base._Pool([torch.randn(8) for _ in range(4)])
        reference = [t.clone() for t in pool.buffers]
        handback = base.KVHandback(pool)
        for step in range(5):
            outputs = base._fresh_outputs(pool.get_state(), step)
            base._copy_reference(reference, outputs)
            handback(pool.get_state(), outputs)
            del outputs
            for got, want in zip(pool.buffers, reference):
                self.assertTrue(torch.equal(got, want))
            del got  # an outside holder would (rightly) force a copy_
        self.assertEqual(handback.copied, 0)


class TestKVHandbackDeferDrop(_DeferDropCase):
    LEAN = False


class TestKVHandbackDeferDropLean(_DeferDropCase):
    LEAN = True
    # The lean loop keeps dead weak references (no callbacks).
    test_entries_die_with_their_tensors = (
        lean.TestKVHandbackLean.test_entries_die_with_their_tensors
    )


class TestKVHandbackDeferDropOff(base.CustomTestCase):
    def test_off_by_default_drops_inside_the_handback(self):
        pool = base._Pool([torch.zeros(4)])
        handback = base.KVHandback(pool)
        self.assertFalse(handback.defer_drop)
        old = weakref.ref(pool.buffers[0])
        handback(pool.get_state(), [torch.ones(4)])
        gc.collect()
        self.assertIsNone(old())
        self.assertEqual(kv_handback.release_deferred(pool), 0)


del _DeferDropCase  # only its subclasses run

if __name__ == "__main__":
    import unittest

    unittest.main()
