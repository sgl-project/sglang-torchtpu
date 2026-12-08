# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the KV handback by pool reference swap (kv_handback.py).

The swap path must leave the pool with exactly the values the rebind path
leaves, and must never take a tensor whose identity something outside the pool
can observe: an extra reference, a view of it, a pool slot that is itself a
view, or a replacement of another form. Outputs are fresh tensors each step,
as a TPU executable's donated outputs are.
"""

import random
import unittest

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation import kv_handback
from sglang_tpu.compilation.kv_handback import KVHandback
from sglang_tpu.compilation.tensor_rebind import rebind_tensor

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)


class _Pool:
    """Pool-like owner with the opted-in contract (DSV41TPUTokenToKVPool's):
    get_state builds a fresh list, set_state only stores the tensors."""

    supports_kv_swap = True

    def __init__(self, tensors):
        self.buffers = list(tensors)
        self.set_calls = 0

    def get_state(self):
        return list(self.buffers)

    def set_state(self, state):
        self.set_calls += 1
        self.buffers = list(state)


def _fresh_outputs(state, step):
    # A new tensor per output, as an executable returns; values depend on step.
    return [t.detach().clone() * 0.5 + step for t in state]


def _rebind_reference(state, outputs):
    for tensor, update in zip(state, outputs):
        rebind_tensor(tensor, update)


class TestKVHandback(CustomTestCase):
    def test_own_refs_constant_matches_a_pool_only_tensor(self):
        seen = []
        original = kv_handback._unheld

        def probe(tensor, update):
            # Same call shape as _unheld (one parameter, one getrefcount arg).
            seen.append(__import__("sys").getrefcount(tensor))
            return False

        pool = _Pool([torch.zeros(4)])
        handback = KVHandback(pool)
        try:
            kv_handback._unheld = probe
            handback(pool.get_state(), [torch.ones(4)])
        finally:
            kv_handback._unheld = original
        self.assertEqual(seen, [kv_handback._OWN_REFS])
        self.assertEqual(handback.rebound, 1)

    def test_fast_path_refcount_constant(self):
        seen = []
        original = kv_handback._unheld_installed

        def probe(tensor, update):
            # Same call shape as _unheld_installed.
            seen.append(__import__("sys").getrefcount(tensor))
            return False

        pool = _Pool([torch.zeros(4)])
        handback = KVHandback(pool)
        handback(pool.get_state(), [torch.ones(4)])  # full check, installs
        try:
            kv_handback._unheld_installed = probe
            handback(pool.get_state(), [torch.ones(4)])
        finally:
            kv_handback._unheld_installed = original
        self.assertEqual(seen, [kv_handback._OWN_REFS])

    def test_installed_outputs_take_the_fast_check(self):
        pool = _Pool([torch.zeros(4) for _ in range(3)])
        handback = KVHandback(pool)
        for step in range(5):
            outputs = [torch.full((4,), float(step)) for _ in range(3)]
            ids = [id(t) for t in outputs]
            handback(pool.get_state(), outputs)
            del outputs  # a held output would (rightly) block next call's swap
            self.assertEqual([id(t) for t in pool.buffers], ids)
        self.assertEqual(handback.swapped, 15)
        self.assertEqual(handback.fast_checks, 12)  # all but the first call

    def test_fast_check_falls_back_on_holders_and_views(self):
        pool = _Pool([torch.zeros(8), torch.zeros(8)])
        handback = KVHandback(pool)
        handback(pool.get_state(), [torch.ones(8), torch.ones(8)])
        holder = pool.buffers[0]  # an outside reference to an installed output
        view = pool.buffers[1][2:4]  # a view: only the storage count sees it
        handback(pool.get_state(), [torch.full((8,), 2.0), torch.full((8,), 2.0)])
        self.assertEqual(handback.swapped, 2)
        self.assertEqual(handback.rebound + handback.copied, 2)
        self.assertIs(pool.buffers[0], holder)
        self.assertTrue(torch.equal(holder, torch.full((8,), 2.0)))
        self.assertTrue(torch.equal(view, torch.full((2,), 2.0)))
        # The fallback forgot the slots: the next call runs the full check.
        del holder, view
        handback(pool.get_state(), [torch.full((8,), 3.0), torch.full((8,), 3.0)])
        self.assertEqual(handback.swapped, 4)

    def test_another_handbacks_rebind_invalidates_the_fast_check(self):
        # Artifact A installs; artifact B falls back (.data rebind:
        # same tensor, new storage); a view then exists while no outside Python
        # holder does. A must not trust its old storage object.
        pool = _Pool([torch.zeros(8)])
        a, b = KVHandback(pool), KVHandback(pool)
        a(pool.get_state(), [torch.ones(8)])
        holder = pool.buffers[0]
        b(pool.get_state(), [torch.full((8,), 2.0)])  # rebinds: holder held
        with torch.inference_mode():
            view = pool.buffers[0][2:4]
        del holder
        a(pool.get_state(), [torch.full((8,), 3.0)])
        self.assertTrue(torch.equal(view, torch.full((2,), 3.0)))

    def test_a_new_executables_outputs_get_the_full_check_once(self):
        # Handback B's outputs never passed the full check for the
        # slot, so B must not take the fast path on a tensor A installed.
        pool = _Pool([torch.zeros(8)])
        a, b = KVHandback(pool), KVHandback(pool)
        a(pool.get_state(), [torch.ones(8)])
        b(pool.get_state(), [torch.full((8,), 2.0)])
        self.assertEqual(b.fast_checks, 0)
        a(pool.get_state(), [torch.full((8,), 3.0)])
        self.assertEqual(a.fast_checks, 1)
        b(pool.get_state(), [torch.full((8,), 4.0)])
        self.assertEqual(b.fast_checks, 1)
        self.assertEqual(a.swapped + b.swapped, 4)

    def test_no_storage_is_kept_alive(self):
        pool = _Pool([torch.zeros(8)])
        handback = KVHandback(pool)
        handback(pool.get_state(), [torch.ones(8)])
        storage = pool.buffers[0].untyped_storage()
        # The tensor and this test's storage object only: the cache keeps none.
        self.assertEqual(torch._C._storage_Use_Count(storage._cdata), 2)

    def test_entries_die_with_their_tensors(self):
        pool = _Pool([torch.zeros(4)])
        handback = KVHandback(pool)
        handback(pool.get_state(), [torch.ones(4)])
        self.assertIn(0, handback._installed)
        pool.buffers = [torch.zeros(4)]  # replaced from outside; old one dies
        import gc

        gc.collect()
        self.assertNotIn(0, handback._installed)

    def test_pool_only_tensors_are_swapped(self):
        pool = _Pool([torch.zeros(8) for _ in range(5)])
        handback = KVHandback(pool)
        outputs = [torch.full((8,), float(i)) for i in range(5)]
        handback(pool.get_state(), outputs)
        self.assertEqual(handback.swapped, 5)
        self.assertEqual(pool.set_calls, 1)
        for got, want in zip(pool.buffers, outputs):
            self.assertIs(got, want)

    def test_held_tensor_is_rebound_and_the_holder_sees_the_update(self):
        pool = _Pool([torch.zeros(8) for _ in range(3)])
        holder = pool.buffers[1]
        handback = KVHandback(pool)
        outputs = [torch.full((8,), 7.0) for _ in range(3)]
        handback(pool.get_state(), outputs)
        self.assertEqual((handback.swapped, handback.rebound), (2, 1))
        self.assertIs(pool.buffers[1], holder)
        self.assertTrue(torch.equal(holder, outputs[1]))

    def test_viewed_tensor_is_not_swapped(self):
        pool = _Pool([torch.zeros(8)])
        view = pool.buffers[0][2:4]
        handback = KVHandback(pool)
        handback(pool.get_state(), [torch.ones(8)])
        self.assertEqual(handback.swapped, 0)
        # rebind_tensor copies when a view shares the storage: the view sees it.
        self.assertTrue(torch.equal(view, torch.ones(2)))

    def test_view_slot_and_form_changes_fall_back(self):
        base = torch.zeros(4, 8)
        pool = _Pool([base[0], torch.zeros(8), torch.zeros(8)])
        del base
        handback = KVHandback(pool)
        outputs = [
            torch.ones(8),
            torch.ones(8, dtype=torch.float64),  # dtype changed
            torch.ones(8),
        ]
        with torch.inference_mode():
            outputs[2] = torch.ones(8)  # inference flag changed
        state = pool.get_state()
        slot0 = state[0]
        handback(state, outputs)
        del state
        self.assertEqual(handback.swapped, 0)
        self.assertIs(pool.buffers[0], slot0)
        self.assertTrue(torch.equal(pool.buffers[0], torch.ones(8)))

    def test_unaudited_pools_are_not_supported(self):
        class Aliasing(_Pool):
            supports_kv_swap = False

            def get_state(self):  # returns its own list: one ref fewer
                return self.buffers

        self.assertFalse(KVHandback.supported(Aliasing([torch.zeros(2)])))
        self.assertFalse(KVHandback.supported(object()))
        self.assertFalse(KVHandback.supported(None))
        self.assertTrue(KVHandback.supported(_Pool([torch.zeros(2)])))

    def test_replacement_form_must_match(self):
        pool = _Pool([torch.zeros(8), torch.zeros(4, 2), torch.zeros(8)])
        handback = KVHandback(pool)
        big = torch.ones(16)
        outputs = [
            big[:8],  # a view: would turn the slot into a view
            torch.ones(2, 4).t(),  # same shape, other strides
            torch.ones(8),
        ]
        slots = [id(t) for t in pool.buffers]  # ids: a reference would block the swap
        handback(pool.get_state(), outputs)
        # Only the same-form output swaps; the others keep their slot tensor and
        # take the caller's path (rebind_tensor here), with the same values.
        self.assertEqual(handback.swapped, 1)
        self.assertEqual(id(pool.buffers[0]), slots[0])
        self.assertEqual(id(pool.buffers[1]), slots[1])
        self.assertIs(pool.buffers[2], outputs[2])
        for got, want in zip(pool.buffers, outputs):
            self.assertTrue(torch.equal(got, want))

    def test_inference_mode_view_slot_falls_back(self):
        with torch.inference_mode():
            raw = torch.zeros(10)
            slot = raw[2:]  # _base is None under inference mode
            del raw
            pool = _Pool([slot])
            del slot
            handback = KVHandback(pool)
            handback(pool.get_state(), [torch.ones(8)])
        self.assertEqual(handback.swapped, 0)
        self.assertTrue(torch.equal(pool.buffers[0], torch.ones(8)))

    def test_uninspectable_storage_counts_as_shared(self):
        original = kv_handback._storage_unshared

        def opaque(tensor):
            try:
                raise RuntimeError("no storage")
            except RuntimeError:
                return False

        pool = _Pool([torch.zeros(4)])
        handback = KVHandback(pool)
        try:
            kv_handback._storage_unshared = opaque
            handback(pool.get_state(), [torch.ones(4)])
        finally:
            kv_handback._storage_unshared = original
        self.assertEqual(handback.swapped, 0)

    def test_rebind_off_falls_back_to_copy(self):
        pool = _Pool([torch.zeros(4), torch.zeros(4)])
        holder = pool.buffers[0]
        storage = holder.untyped_storage().data_ptr()
        handback = KVHandback(pool, rebind=False)
        handback(pool.get_state(), [torch.ones(4), torch.ones(4)])
        self.assertEqual((handback.swapped, handback.copied), (1, 1))
        # copy_ keeps the holder's own storage (no .data swap).
        self.assertEqual(holder.untyped_storage().data_ptr(), storage)
        self.assertTrue(torch.equal(holder, torch.ones(4)))

    def test_after_first_swap_hook_runs_once_per_pool(self):
        """A pool's after_first_kv_swap runs once, after the first call that
        swaps (e.g. DSV4.1 recompiles its slot clear on executable outputs during
        warmup), and not on calls that only rebind."""
        pool = _Pool([torch.zeros(4)])
        calls = []
        pool.after_first_kv_swap = lambda: calls.append(1)
        held = pool.buffers[0]  # an outside holder: the first call rebinds
        handback = KVHandback(pool)
        handback(pool.get_state(), [torch.ones(4)])
        self.assertEqual((handback.swapped, calls), (0, []))
        del held
        for step in range(3):
            handback(pool.get_state(), [torch.full((4,), float(step))])
        self.assertEqual(calls, [1])
        # A second handback on the same pool (another executable) does not rerun it.
        KVHandback(pool)(pool.get_state(), [torch.ones(4)])
        self.assertEqual(calls, [1])

    def test_length_mismatch_raises(self):
        pool = _Pool([torch.zeros(2)])
        with self.assertRaises(ValueError):
            KVHandback(pool)(pool.get_state(), [])

    def test_randomized_differential_against_rebind(self):
        """Random holders, views and view slots over many steps: the swap path
        leaves pool values and every holder's values equal to the rebind path."""
        rng = random.Random(1234)
        for trial in range(40):
            n = rng.randint(1, 9)
            shapes = [(rng.randint(1, 6), 4) for _ in range(n)]
            init = [torch.randn(s) for s in shapes]
            view_slots = {i for i in range(n) if rng.random() < 0.2}

            def build():
                tensors, keep = [], []
                for i, t in enumerate(init):
                    if i in view_slots:
                        base = torch.cat([t.clone(), t.clone()])
                        keep.append(base)
                        tensors.append(base[: t.shape[0]])
                    else:
                        tensors.append(t.clone())
                return _Pool(tensors), keep

            swap_pool, swap_keep = build()
            ref_pool, ref_keep = build()
            handback = KVHandback(swap_pool)
            swap_holders, ref_holders = {}, {}
            for step in range(rng.randint(1, 12)):
                # Random external holders: plain references and views.
                for i in range(n):
                    r = rng.random()
                    if r < 0.15:
                        swap_holders[(i, step)] = swap_pool.buffers[i]
                        ref_holders[(i, step)] = ref_pool.buffers[i]
                    elif r < 0.25:
                        swap_holders[(i, step)] = swap_pool.buffers[i][:1]
                        ref_holders[(i, step)] = ref_pool.buffers[i][:1]
                    elif r < 0.35 and swap_holders:
                        key = rng.choice(sorted(swap_holders))
                        del swap_holders[key], ref_holders[key]
                state = swap_pool.get_state()
                outputs = _fresh_outputs(state, step)
                handback(state, outputs)
                del state
                ref_state = ref_pool.get_state()
                _rebind_reference(ref_state, _fresh_outputs(ref_state, step))
                del ref_state
                for a, b in zip(swap_pool.buffers, ref_pool.buffers):
                    self.assertTrue(torch.equal(a, b), f"trial {trial} step {step}")
                for key in swap_holders:
                    self.assertTrue(
                        torch.equal(swap_holders[key], ref_holders[key]),
                        f"trial {trial} step {step} holder {key}",
                    )
            del swap_keep, ref_keep


if __name__ == "__main__":
    unittest.main()
