"""Unit tests for HostPageTableMirror and RPA page_indices metadata."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.speculative.spec_utils import (
    _assign_req_to_token_pool_torch,
    allocate_and_assign_decode_cache,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_pallas_rpa_base import BaseTpuPallasRpaAttnBackend
from sglang_tpu.host_metadata_cache import HostMetadataCache
from sglang_tpu.host_page_table import get_or_create_page_table_mirror

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _expected_table(
    req_to_token: torch.Tensor, pages: int, stride: int
) -> torch.Tensor:
    cols = torch.arange(0, pages * stride, stride, dtype=torch.long)
    return (req_to_token[:, cols] // stride).to(torch.int32)


def _make_backend(pool, stride: int = 128) -> BaseTpuPallasRpaAttnBackend:
    backend = object.__new__(BaseTpuPallasRpaAttnBackend)
    backend.req_to_token_pool = pool
    backend._host_metadata_cache = HostMetadataCache()
    backend._page_stride = stride
    backend._host_page_cols = None
    return backend


class TestHostPageTableMirror(CustomTestCase):
    def _make_pool(self, size: int = 8, max_ctx: int = 512) -> ReqToTokenPool:
        return ReqToTokenPool(
            size=size,
            max_context_len=max_ctx,
            device="cpu",
            enable_memory_saver=False,
        )

    def test_incremental_writes_and_bypass_rebuild(self):
        pool = self._make_pool()
        r2t = pool.req_to_token
        stride, pages = 128, 4
        mirror = get_or_create_page_table_mirror(pool, r2t, pages, stride)

        # Slice write covering multiple pages (prefill / P/D prealloc).
        pool.write((1, slice(0, 384)), torch.arange(1024, 1408, dtype=torch.int32))
        self.assertEqual(mirror.synced_r2t_version, r2t._version)
        self.assertTrue(torch.equal(mirror.table, _expected_table(r2t, pages, stride)))
        ver_after_slice = mirror.page_version

        # Non-page-aligned write must keep version synced without bumping page_version.
        pool.write((1, slice(1, 5)), torch.tensor([1, 2, 3, 4], dtype=torch.int32))
        self.assertEqual(mirror.synced_r2t_version, r2t._version)
        self.assertEqual(mirror.page_version, ver_after_slice)

        # Scalar-column write (both aligned and unaligned) and 1D scatter write.
        pool.write((2, 128), 2560)
        pool.write((2, 129), 2561)
        pool.write(
            (torch.tensor([3, 4]), torch.tensor([0, 256])),
            torch.tensor([3840, 5120], dtype=torch.int32),
        )
        self.assertEqual(mirror.synced_r2t_version, r2t._version)
        self.assertTrue(torch.equal(mirror.table, _expected_table(r2t, pages, stride)))

        # Direct mutation bypassing pool.write() must trigger an exact rebuild.
        r2t[5, 256] = 7680
        self.assertNotEqual(mirror.synced_r2t_version, r2t._version)
        mirror.ensure_synced(r2t)
        self.assertEqual(mirror.synced_r2t_version, r2t._version)
        self.assertTrue(torch.equal(mirror.table, _expected_table(r2t, pages, stride)))

    def test_shared_cache_reuse_across_backends_and_non_page_writes(self):
        pool = self._make_pool()
        r2t = pool.req_to_token
        target_b = _make_backend(pool, stride=128)
        draft_b = _make_backend(pool, stride=128)
        rows = torch.tensor([1, 2, 0, 0], dtype=torch.int64)
        device = torch.device("cpu")

        pool.write((1, slice(0, 256)), torch.arange(128, 384, dtype=torch.int32))
        kw = dict(
            req_to_token=r2t,
            req_pool_indices=rows,
            bs=4,
            pages_per_seq=4,
            device=device,
        )
        cpu1, dev1 = target_b._get_page_indices_metadata(**kw)
        # Draft backend reuses target backend's cached page_indices.
        cpu2, dev2 = draft_b._get_page_indices_metadata(**kw)
        self.assertIs(cpu1, cpu2)
        self.assertIs(dev1, dev2)

        # Writing inside an existing page preserves page_version and cache hit.
        pool.write((1, slice(130, 134)), torch.arange(500, 504, dtype=torch.int32))
        cpu3, dev3 = target_b._get_page_indices_metadata(**kw)
        self.assertIs(cpu1, cpu3)
        self.assertIs(dev1, dev3)

        # Crossing a page boundary invalidates the cache and updates page_indices.
        pool.write((2, slice(0, 128)), torch.arange(640, 768, dtype=torch.int32))
        cpu4, _ = target_b._get_page_indices_metadata(**kw)
        self.assertIsNot(cpu1, cpu4)
        expected = _expected_table(r2t, 4, 128).index_select(0, rows).reshape(-1)
        self.assertTrue(torch.equal(cpu4, expected))

    def test_allocate_and_assign_decode_cache_keeps_mirror_synced(self):
        pool = self._make_pool()
        pool.host_resident = True
        r2t_ref = pool.req_to_token.clone()
        mirror = get_or_create_page_table_mirror(pool, pool.req_to_token, 4, 128)

        rows = torch.tensor([1, 3, 5, 7], dtype=torch.int64)
        cur = torch.tensor([120, 0, 256, 128], dtype=torch.int32)
        nxt = torch.tensor([256, 0, 384, 128], dtype=torch.int32)
        locs = torch.arange(1024, 1024 + 264, dtype=torch.int32)

        _assign_req_to_token_pool_torch(rows, r2t_ref, cur, nxt, locs, 4)

        tree_cache = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(page_size=1)
        )
        with patch(
            "sglang.srt.speculative.spec_utils.alloc_token_slots",
            return_value=locs,
        ):
            allocate_and_assign_decode_cache(
                tree_cache=tree_cache,
                req_to_token_pool=pool,
                req_pool_indices=rows,
                cur_kv_lens_cpu=cur,
                nxt_kv_lens_cpu=nxt,
                num_needed_tokens=264,
                batch_size=4,
                device=torch.device("cpu"),
            )
        self.assertTrue(torch.equal(pool.req_to_token, r2t_ref))
        self.assertEqual(mirror.synced_r2t_version, pool.req_to_token._version)
        self.assertTrue(torch.equal(mirror.table, _expected_table(r2t_ref, 4, 128)))


if __name__ == "__main__":
    unittest.main()
