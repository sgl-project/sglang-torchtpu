# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for P/D radix prefix alignment, chunk priority skip,
state-slot stamping, and async HiCache write-back hazard guards."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.managers.schedule_policy import (
    WAITING_QUEUE_PREFIX_MATCH_MAX,
    CacheAwarePolicy,
    SchedulePolicy,
)
from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.kv_free_fence import KVFreeFence

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _MockEvent:
    def __init__(self, ready: bool = False):
        self.ready = ready
        self.sync_calls = 0

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        self.sync_calls += 1
        self.ready = True


class TestRadixKeyZeroCopyAligned(CustomTestCase):
    def test_zero_copy_page_aligned_matches_copy_path(self):
        tokens = list(range(25))
        key = RadixKey(tokens, extra_key="sess-1", cache_salt="salt")
        aligned_copy = key.page_aligned(8, zero_copy=False)
        aligned_view = key.page_aligned(8, zero_copy=True)
        self.assertEqual(len(aligned_view), 24)
        self.assertEqual(len(aligned_copy), 24)
        self.assertIs(aligned_view.token_ids, tokens)
        self.assertEqual(aligned_view.child_key_at(0, 8), aligned_copy.child_key_at(0, 8))
        self.assertEqual(
            aligned_view.child_key_at(16, 8), aligned_copy.child_key_at(16, 8)
        )

        # Already aligned returns self with zero allocation.
        exact = RadixKey(list(range(16)))
        self.assertIs(exact.page_aligned(8, zero_copy=True), exact)

        # Shorter than one page returns empty view without slicing token_ids.
        short = RadixKey([1, 2, 3])
        short_view = short.page_aligned(8, zero_copy=True)
        self.assertEqual(len(short_view), 0)
        self.assertIs(short_view.token_ids, short.token_ids)


class TestSchedulePolicyFullChunkSkip(CustomTestCase):
    def test_can_skip_calc_priority_for_full_chunk_guards(self):
        policy = SchedulePolicy.__new__(SchedulePolicy)
        policy.policy = CacheAwarePolicy.LPM
        policy._bounded_active = False
        policy._chunk_sharer = None
        policy._bounded_lpm_enabled = True

        self.assertTrue(policy.can_skip_calc_priority_for_full_chunk(32))
        self.assertFalse(
            policy.can_skip_calc_priority_for_full_chunk(
                WAITING_QUEUE_PREFIX_MATCH_MAX + 1
            )
        )

        policy._bounded_active = True
        self.assertFalse(policy.can_skip_calc_priority_for_full_chunk(16))

        policy._bounded_active = False
        policy._chunk_sharer = object()
        self.assertFalse(policy.can_skip_calc_priority_for_full_chunk(1))
        self.assertTrue(policy.can_skip_calc_priority_for_full_chunk(0))


class TestKVFreeFenceStateSlotsAndDeferredWrites(CustomTestCase):
    def test_state_slot_stamping_and_sync_elision(self):
        syncs = []
        fence = KVFreeFence(lambda: syncs.append("sync"))
        slots = MambaSlotAllocator(size=8, device="cpu")
        fence.attach_state_slots(slots)

        # Without in-flight forwards, frees leave slots unstamped.
        s1 = slots.alloc(2)
        slots.free(s1)
        self.assertFalse(fence.state_slot_load_needs_sync([s1]))

        # Free under an in-flight forward stamps the slot until copy_done completes.
        fence.on_batch_formed()
        ev = _MockEvent(ready=False)
        fence.on_forward_launched(SimpleNamespace(copy_done=ev))
        s2 = slots.alloc(2)
        slots.free(s2)
        self.assertTrue(fence.state_slot_load_needs_sync([s2]))

        ev.ready = True
        self.assertFalse(fence.state_slot_load_needs_sync([s2]))

        # Attaching a second allocator disables stamping conservatively.
        slots2 = MambaSlotAllocator(size=8, device="cpu")
        fence.attach_state_slots(slots2)
        self.assertTrue(fence.state_slot_load_needs_sync([s1]))

    def test_deferred_write_hazard_sync_only_on_overlap(self):
        fence = KVFreeFence(lambda: None)
        fake_alloc = SimpleNamespace()
        ev_a = _MockEvent(ready=False)
        ev_b = _MockEvent(ready=False)

        fence.register_deferred_write(
            ev_a,
            dev_kv_pages_by_alloc={id(fake_alloc): frozenset({1, 2})},
            dev_mamba_slots=frozenset({10}),
            host_pages_by_pool={99: frozenset({100, 101})},
        )
        fence.register_deferred_write(
            ev_b,
            dev_kv_pages_by_alloc={id(fake_alloc): frozenset({3, 4})},
            dev_mamba_slots=frozenset({20}),
            host_pages_by_pool={99: frozenset({200})},
        )

        # Freeing unrelated page triggers no sync.
        fence.on_device_pages_freed(fake_alloc, torch.tensor([5], dtype=torch.int32))
        self.assertEqual(ev_a.sync_calls, 0)
        self.assertEqual(ev_b.sync_calls, 0)

        # Freeing page 2 synchronizes only ev_a, leaving ev_b pending.
        fence.on_device_pages_freed(fake_alloc, torch.tensor([2], dtype=torch.int32))
        self.assertEqual(ev_a.sync_calls, 1)
        self.assertEqual(ev_b.sync_calls, 0)

        # Host read on page 200 synchronizes ev_b.
        fence.wait_pending_host_writes(99, [200])
        self.assertEqual(ev_b.sync_calls, 1)
        self.assertEqual(len(fence._pending_writes), 0)


if __name__ == "__main__":
    unittest.main()
