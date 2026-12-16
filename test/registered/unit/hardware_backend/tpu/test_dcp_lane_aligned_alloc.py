"""CPU unit tests for opt-in DCP lane-aligned KV page allocation and OOM retry gating."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs


class TestDcpLaneAlignedAlloc(CustomTestCase):
    def _make_allocator(self, num_pages: int, page_size: int = 128):
        from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator

        alloc = TpuPagedTokenToKVPoolAllocator.__new__(TpuPagedTokenToKVPoolAllocator)
        alloc.page_size = page_size
        alloc.num_pages = num_pages
        alloc.device = torch.device("cpu")
        alloc.debug_mode = False
        alloc.kv_free_fence = None
        alloc.clear()
        return alloc

    def test_default_off_disables_lane_alignment_and_retry_flag(self):
        with tpu_envs.SGLANG_TPU_K3_MK_DCP_LANE_ALIGNED.override(0):
            alloc = self._make_allocator(num_pages=16)
        self.assertEqual(alloc._dcp_lane_mod(), 0)
        self.assertFalse(alloc.requires_lane_aligned_evict_retry)

    def test_lane_aligned_pages_match_target_lanes_modulo_mod(self):
        with tpu_envs.SGLANG_TPU_K3_MK_DCP_LANE_ALIGNED.override(8):
            alloc = self._make_allocator(num_pages=32)
        self.assertEqual(alloc._dcp_lane_mod(), 8)
        self.assertTrue(alloc.requires_lane_aligned_evict_retry)

        target = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1]
        picked = alloc._take_lane_aligned_pages(target)
        self.assertIsNotNone(picked)
        self.assertEqual((picked % 8).tolist(), target)

    def test_allocation_py_retry_loop_is_gated_by_allocator_capability(self):
        from sglang.srt.mem_cache import allocation as alloc_mod

        evict_calls = []

        def _make_tree(requires_retry: bool, succeed_on_call: int):
            calls = {"n": 0}
            evictable = {"v": 8192}

            def take_extend(**kw):
                calls["n"] += 1
                if calls["n"] >= succeed_on_call:
                    return torch.arange(128, dtype=torch.int32)
                return None

            allocator = SimpleNamespace(
                requires_lane_aligned_evict_retry=requires_retry,
                available_size=lambda: 0,
            )
            tree = SimpleNamespace(
                token_to_kv_pool_allocator=allocator,
                evictable_size=lambda: evictable["v"],
                pretty_print=lambda: None,
            )
            storage = SimpleNamespace(take_extend=take_extend)
            return tree, storage, calls, evictable

        # Default (requires_retry=False): must NOT call evict_from_tree_cache, raises OOM.
        tree, storage, calls, evictable = _make_tree(False, succeed_on_call=2)
        evict_calls.clear()

        def fake_evict(tc, num):
            evict_calls.append(num)
            evictable["v"] = max(0, evictable["v"] - 4096)

        with (
            patch.object(alloc_mod, "_storage", return_value=storage),
            patch.object(alloc_mod, "_room_in", return_value=MagicMock()),
            patch.object(alloc_mod, "evict_from_tree_cache", side_effect=fake_evict),
            patch.object(alloc_mod, "available_and_evictable_str", return_value=""),
            self.assertRaises(RuntimeError),
        ):
            alloc_mod.alloc_paged_token_slots_extend(
                tree_cache=tree,
                prefix_lens=torch.tensor([0]),
                prefix_lens_cpu=torch.tensor([0]),
                seq_lens=torch.tensor([128]),
                seq_lens_cpu=torch.tensor([128]),
                last_loc=torch.tensor([-1]),
                extend_num_tokens=128,
                req_pool_indices=torch.tensor([0]),
            )
        self.assertEqual(evict_calls, [])
        self.assertEqual(calls["n"], 1)

        # Opt-in (requires_retry=True): retries eviction and succeeds on 2nd attempt.
        tree2, storage2, calls2, evictable2 = _make_tree(True, succeed_on_call=2)
        evict_calls.clear()

        def fake_evict2(tc, num):
            evict_calls.append(num)
            evictable2["v"] = max(0, evictable2["v"] - 4096)

        with (
            patch.object(alloc_mod, "_storage", return_value=storage2),
            patch.object(alloc_mod, "_room_in", return_value=MagicMock()),
            patch.object(alloc_mod, "evict_from_tree_cache", side_effect=fake_evict2),
        ):
            out = alloc_mod.alloc_paged_token_slots_extend(
                tree_cache=tree2,
                prefix_lens=torch.tensor([0]),
                prefix_lens_cpu=torch.tensor([0]),
                seq_lens=torch.tensor([128]),
                seq_lens_cpu=torch.tensor([128]),
                last_loc=torch.tensor([-1]),
                extend_num_tokens=128,
                req_pool_indices=torch.tensor([0]),
            )
        self.assertEqual(len(evict_calls), 1)
        self.assertEqual(calls2["n"], 2)
        self.assertEqual(out.numel(), 128)


if __name__ == "__main__":
    unittest.main()
