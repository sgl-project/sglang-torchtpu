"""HiCache builds the TPU allocator with sorted free pages and contiguous allocation.

HiCache load-back copies whole KV pages by DMA, merging only consecutive pages,
like P/D transfers. Single-host HiCache must get need_sort=True (and with it
the TPU two-ended contiguous allocator); without HiCache or P/D it stays off.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_SIZE = 4
NUM_PAGES = 16


class TestTpuHiCacheNeedSort(CustomTestCase):
    def _build_allocator(self, *, disaggregation_mode, enable_hierarchical_cache):
        """Run the TPU dense arm of _build_token_to_kv_pool_allocator."""
        platform = SimpleNamespace(
            is_tpu=lambda: True,
            get_paged_allocator_cls=lambda: TpuPagedTokenToKVPoolAllocator,
        )
        configurator = SimpleNamespace(
            is_hybrid_swa=False, kv_cache_dtype=torch.bfloat16, device="cpu"
        )
        with (
            patch.object(kcc, "current_platform", platform),
            patch.object(
                kcc,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode=disaggregation_mode),
            ),
            patch.object(
                kcc,
                "get_memory",
                return_value=SimpleNamespace(
                    enable_hierarchical_cache=enable_hierarchical_cache,
                    enable_hisparse=False,
                ),
            ),
            patch.object(
                kcc, "get_parallel", return_value=SimpleNamespace(attn_dcp_size=1)
            ),
            patch.object(
                kcc, "get_schedule", return_value=SimpleNamespace(page_size=PAGE_SIZE)
            ),
        ):
            return kcc.KVCacheConfigurator._build_token_to_kv_pool_allocator(
                configurator,
                sizes=SimpleNamespace(max_total_num_tokens=NUM_PAGES * PAGE_SIZE),
                token_to_kv_pool=None,
                is_compressed_kv_model=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=None,
            )

    def test_hicache_enables_sorted_free_pages_and_contiguous_alloc(self):
        for mode, hicache, expected in (
            ("null", True, True),
            ("null", False, False),
            ("decode", False, True),
            ("prefill", True, True),
        ):
            with self.subTest(disaggregation_mode=mode, hicache=hicache):
                allocator = self._build_allocator(
                    disaggregation_mode=mode, enable_hierarchical_cache=hicache
                )
                self.assertIsInstance(allocator, TpuPagedTokenToKVPoolAllocator)
                self.assertEqual(allocator.need_sort, expected)
                self.assertEqual(allocator._contiguous_alloc, expected)


if __name__ == "__main__":
    unittest.main()
