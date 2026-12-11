# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN: the leaner KV handback loop and the
DSV4.1 pool's cached state slots.

- Every test_kv_handback case runs again with the lean loop (same swap,
  rebind and copy decisions, same pool contents). The one difference: an
  installed output that dies leaves a dead weak reference (no callback), which
  only fails the identity check;
- DSV41TPUTokenToKVPool's get_state/set_state with the cached slots equal the
  uncached ones, and the cache follows the SWA owner (request window)."""

import gc
import os
import sys
import unittest
from contextlib import ExitStack

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_kv_handback as base  # noqa: E402  (sibling module)


class TestKVHandbackLean(base.TestKVHandback):
    def setUp(self):
        super().setUp()
        stack = ExitStack()
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN.override(True)
        )
        self.addCleanup(stack.close)

    def test_lean_is_engaged(self):
        handback = base.KVHandback(base._Pool([torch.zeros(4)]))
        self.assertTrue(handback.lean)

    def test_entries_die_with_their_tensors(self):
        pool = base._Pool([torch.zeros(4)])
        handback = base.KVHandback(pool)
        handback(pool.get_state(), [torch.ones(4)])
        self.assertIn(0, handback._installed)
        pool.buffers = [torch.zeros(4)]  # replaced from outside; old one dies
        gc.collect()
        # A dead weak reference: it keeps nothing alive and fails the identity
        # check, so the next call runs the full check for the slot.
        self.assertIsNone(handback._installed[0]())
        handback(pool.get_state(), [torch.full((4,), 2.0)])
        self.assertEqual(handback.fast_checks, 0)
        self.assertEqual(pool.buffers[0].tolist(), [2.0] * 4)


class TestDsv41PoolSlotCache(unittest.TestCase):
    def _pool(self):
        from types import SimpleNamespace as N

        from sglang_tpu.models.deepseek_v41.memory_pool import (
            DSV41TPUTokenToKVPool as P,
        )

        class Fake:
            pass

        t = lambda: torch.zeros(2)  # noqa: E731
        f = Fake()
        f.request_window = None
        # The state is the pools' base roots (#2342): k_pages / scale_pages.
        f.swa_kv_pool = N(k_pages=[t() for _ in range(3)])
        f.kv_pools = {4: N(k_pages=[t()], scale_pages=[t()]), 128: None}
        f.index_pools = {4: N(k_pages=[t()])}
        f.compress_state_pools = [N(kv_score_buffer=N(kv_score=t())), None]
        f.indexer_compress_state_pools = []
        for name in (
            "_swa_storage",
            "_state_slots",
            "_state_slots_for_swap",
            "get_state",
            "set_state",
        ):
            setattr(f, name, getattr(P, name).__get__(f))
        return f

    def test_cached_slots_equal_uncached_and_follow_the_swa_owner(self):
        from types import SimpleNamespace as N

        flag = tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN
        pool = self._pool()
        with flag.override(False):
            plain = pool.get_state()
        with flag.override(True):
            cached = pool.get_state()
            self.assertEqual([id(t) for t in cached], [id(t) for t in plain])
            fresh = [torch.full((2,), float(i)) for i in range(len(cached))]
            pool.set_state(fresh)
            self.assertEqual([id(t) for t in pool.get_state()], [id(t) for t in fresh])
            # Encoder replay swaps the SWA storage: the slots follow it.
            window = N(k_pages=[torch.ones(2) for _ in range(3)])
            pool.request_window = N(state=window)
            state = pool.get_state()
            self.assertIs(state[0], window.k_pages[0])
        with flag.override(False):
            self.assertEqual([id(t) for t in pool.get_state()], [id(t) for t in state])

    def test_slots_rebuilt_only_when_the_swa_owner_changes(self):
        from types import SimpleNamespace as N
        from unittest import mock

        from sglang_tpu.models.deepseek_v41.memory_pool import (
            DSV41TPUTokenToKVPool as P,
        )

        pool = self._pool()
        builds = []

        def counted():
            builds.append(pool._swa_storage())
            return P._state_slots(pool)

        window = N(k_pages=[torch.ones(2) for _ in range(3)])
        with (
            tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN.override(True),
            mock.patch.object(pool, "_state_slots", counted),
        ):
            for _ in range(3):
                pool.set_state(pool.get_state())
            self.assertEqual(len(builds), 1)
            pool.request_window = N(state=window)
            pool.set_state(pool.get_state())
            pool.request_window = None
            state = pool.get_state()
        self.assertEqual(len(builds), 3)
        self.assertIs(builds[1], window)
        self.assertIs(state[0], pool.swa_kv_pool.k_pages[0])
        with self.assertRaises(ValueError):
            with tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN.override(True):
                pool.set_state(state[:-1])


class TestDsv41PostSwapPrecompile(unittest.TestCase):
    def test_a_failing_hook_does_not_fail_the_handback(self):
        pool = base._Pool([torch.zeros(4)])

        def boom():
            raise RuntimeError("hook failed")

        pool.after_first_kv_swap = boom
        handback = base.KVHandback(pool)
        handback(pool.get_state(), [torch.ones(4)])
        self.assertEqual((handback.swapped, handback.calls), (1, 1))
        self.assertEqual(pool.buffers[0].tolist(), [1.0] * 4)

    def test_post_swap_precompile_launches_each_bucket(self):
        """after_first_kv_swap recompiles the slot clear per bucket and launches
        each bucket's clear before the next (one program per bucket under
        DEFER_AND_FUSE); the construction-time precompile does not submit."""
        from types import SimpleNamespace as N
        from unittest import mock

        from sglang_tpu import fused_eager
        from sglang_tpu.models.deepseek_v41.memory_pool import (
            DSV41TPUTokenToKVPool as P,
        )

        class Fake:
            pass

        pool = Fake()
        ring = N(kv_score_buffer=N(kv_score=torch.zeros(2)))
        events = []
        pool._ring_pools = lambda: [ring]
        pool._max_clear_slots = lambda: 8
        pool._clear_ring_rows = lambda pools, slots: events.append(
            ("clear", list(slots))
        )
        pool.precompile_request_slot_clear = P.precompile_request_slot_clear.__get__(
            pool
        )

        def submit(tensors):
            events.append(
                ("submit", [t is ring.kv_score_buffer.kv_score for t in tensors])
            )

        with mock.patch.object(fused_eager, "submit", submit):
            P.after_first_kv_swap(pool)
            # Each bucket's clear is launched before the next bucket's.
            self.assertEqual(
                events,
                [
                    e
                    for b in (1, 2, 4, 8)
                    for e in (("clear", [0] * b), ("submit", [True]))
                ],
            )
            events.clear()
            pool.precompile_request_slot_clear()
            self.assertEqual(events, [("clear", [0] * b) for b in (1, 2, 4, 8)])
        pool._ring_pools = lambda: None
        P.after_first_kv_swap(pool)  # no rings: a no-op


if __name__ == "__main__":
    unittest.main()
