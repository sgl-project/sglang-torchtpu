# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN: the leaner KV handback loop.

- Every test_kv_handback case runs again with the lean loop (same swap,
  rebind and copy decisions, same pool contents). The one difference: an
  installed output that dies leaves a dead weak reference (no callback), which
  only fails the identity check.
- A failing ``after_first_kv_swap`` hook does not fail the handback."""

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


if __name__ == "__main__":
    unittest.main()
