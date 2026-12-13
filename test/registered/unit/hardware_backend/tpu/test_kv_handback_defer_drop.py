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


class _HoldCase(base.TestKVHandback):
    """SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_RELEASE_AT_BATCH_START on top of
    DEFER_DROP: every test_kv_handback case (same decisions and contents), and
    the swapped-out tensors live until release_held(), bounded per pool."""

    LEAN = False

    def setUp(self):
        super().setUp()
        stack = ExitStack()
        for flag, value in (
            (tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_DEFER_DROP, True),
            (
                tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_RELEASE_AT_BATCH_START,
                True,
            ),
            (tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN, self.LEAN),
        ):
            stack.enter_context(flag.override(value))
        self.addCleanup(stack.close)
        self.addCleanup(kv_handback.release_deferred)
        kv_handback.release_deferred()
        # Its first call logs.
        kv_handback._HELD_RELEASES[:] = [0, 0, 0]

    def test_held_until_release_held_across_handbacks_and_executables(self):
        pool = base._Pool([torch.zeros(4) for _ in range(2)])
        draft, commit = base.KVHandback(pool), base.KVHandback(pool)
        self.assertTrue(draft.hold and commit.hold)
        refs = []
        for step, handback in enumerate((draft, commit, draft)):
            refs.extend(weakref.ref(t) for t in pool.buffers)
            handback(
                pool.get_state(), [torch.full((4,), float(step)) for _ in range(2)]
            )
        gc.collect()
        self.assertTrue(all(r() is not None for r in refs), "dropped in a handback")
        self.assertEqual((draft.released, commit.released), (0, 0))
        installed = [weakref.ref(t) for t in pool.buffers]
        with self.assertLogs(kv_handback.logger, "INFO") as logs:
            self.assertEqual(kv_handback.release_held(), 6)
        self.assertIn("KV handback batch-start release calls=", "".join(logs.output))
        gc.collect()
        self.assertTrue(all(r() is None for r in refs))
        self.assertTrue(all(r() is not None for r in installed))
        self.assertEqual(pool.buffers[0].tolist(), [2.0] * 4)
        self.assertEqual(kv_handback.release_held(), 0)

    def test_without_release_held_at_most_the_bound_is_kept(self):
        """Nothing calls release_held (another worker, prefill-only phases): a
        handback past _MAX_HELD_HANDBACKS releases the held ones itself."""
        bound = kv_handback._MAX_HELD_HANDBACKS
        pool = base._Pool([torch.zeros(4)])
        handback = base.KVHandback(pool)
        refs = []
        for step in range(3 * bound):
            refs.append(weakref.ref(pool.buffers[0]))
            handback(pool.get_state(), [torch.full((4,), float(step))])
            gc.collect()
            self.assertLessEqual(sum(r() is not None for r in refs), bound)
        self.assertEqual(handback.late_releases, 2)
        self.assertEqual(handback.released, 2 * bound)
        self.assertEqual(pool.buffers[0].tolist(), [3.0 * bound - 1] * 4)

    def test_copy_fallback_keeps_the_held_tensors(self):
        pool = base._Pool([torch.zeros(4)])
        handback = base.KVHandback(pool)
        old = weakref.ref(pool.buffers[0])
        handback(pool.get_state(), [torch.ones(4)])
        holder = pool.buffers[0]  # an outside holder forces copy_
        handback(pool.get_state(), [torch.full((4,), 2.0)])
        self.assertEqual(handback.copied, 1)
        self.assertIs(pool.buffers[0], holder)
        gc.collect()
        self.assertIsNotNone(old(), "a copy_ call dropped the held tensors")
        self.assertEqual(kv_handback.release_held(), 1)

    def test_values_match_the_copy_reference(self):
        torch.manual_seed(0)
        pool = base._Pool([torch.randn(8) for _ in range(4)])
        reference = [t.clone() for t in pool.buffers]
        handback = base.KVHandback(pool)
        for step in range(7):
            outputs = base._fresh_outputs(pool.get_state(), step)
            base._copy_reference(reference, outputs)
            handback(pool.get_state(), outputs)
            del outputs
            for got, want in zip(pool.buffers, reference):
                self.assertTrue(torch.equal(got, want))
            del got
            if step % 2:
                kv_handback.release_held()
        self.assertEqual(handback.copied, 0)


class TestKVHandbackHold(_HoldCase):
    LEAN = False


class TestKVHandbackHoldLean(_HoldCase):
    LEAN = True
    test_entries_die_with_their_tensors = (
        lean.TestKVHandbackLean.test_entries_die_with_their_tensors
    )


class TestKVHandbackHoldNeedsDeferDrop(base.CustomTestCase):
    def test_off_without_defer_drop(self):
        with tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_RELEASE_AT_BATCH_START.override(
            True
        ):
            handback = base.KVHandback(base._Pool([torch.zeros(4)]))
        self.assertFalse(handback.hold)
        self.assertFalse(handback.defer_drop)

    def test_spec_worker_releases_before_its_batch(self):
        """TpuSpecWorker.forward_batch_generation drops the held tensors before
        the batch's forward runs, only when both flags are on."""
        import types
        from unittest import mock

        from sglang_tpu.experimental.speculative import base_spec_worker as bsw

        pool = base._Pool([torch.zeros(4)])
        for flags, want_alive in (((True, True), False), ((False, True), True)):
            kv_handback.release_deferred()
            with ExitStack() as stack:
                for flag, value in zip(
                    (
                        tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_RELEASE_AT_BATCH_START,
                        tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_DEFER_DROP,
                    ),
                    flags,
                ):
                    stack.enter_context(flag.override(value))
                handback = base.KVHandback(pool)
                old = weakref.ref(pool.buffers[0])
                handback(pool.get_state(), [torch.ones(4)])
                shell = type("_Shell", (bsw.TpuSpecWorker,), {})
                shell.__abstractmethods__ = frozenset()
                worker = object.__new__(shell)
                worker._kv_release_at_batch_start = bool(flags[0] and flags[1])
                seen = []

                def forward_decode(batch, **kw):
                    gc.collect()
                    seen.append(old() is not None)
                    return types.SimpleNamespace(
                        next_draft_input=mock.Mock(spec=bsw.HostPaddedDraftInput),
                        new_seq_lens=None,
                    )

                worker._check_supported = lambda **kw: None
                worker._forward_decode = forward_decode
                batch = types.SimpleNamespace(
                    mixed_verify=None,
                    forward_mode=types.SimpleNamespace(
                        is_extend=lambda: False, is_idle=lambda: False
                    ),
                    is_extend_in_batch=False,
                    reqs=[],
                )
                bsw.TpuSpecWorker.forward_batch_generation(worker, batch)
            self.assertEqual(seen, [want_alive], flags)


del _DeferDropCase  # only its subclasses run
del _HoldCase

if __name__ == "__main__":
    import unittest

    unittest.main()
