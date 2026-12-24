# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for TPU HiCache load-back DMA coalescing, FIFO ordering, and
KVFreeFence pre-eviction."""

from __future__ import annotations

import pkgutil
import random
import sys
import threading
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.pool_host import base as host_base
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
from sglang_tpu.disaggregation.decode_dram_offload.host_page_metadata import (
    HostPageMetadata,
)
from sglang_tpu.hooks import hicache_dma_ordering
from sglang_tpu.kv_free_fence import KVFreeFence, deferred_dma_read
from sglang_tpu.kv_pool_host import (
    TpuDMAHostKVPool,
    TpuDMAUnifiedHostKVPool,
    _ContiguousFreePagePool,
)
from sglang_tpu.raiden_transfer import RaidenKVTransfer, _sort_page_pairs
from sglang_tpu.tpu_dma_hicache import NOOP_EVENT
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _count_coalesced_runs(src_pages: list[int], dst_pages: list[int]) -> int:
    """Count adjacent ``(src[i]+1, dst[i]+1)`` runs the DMA engine coalesces."""
    if not src_pages:
        return 0
    runs = 1
    for i in range(1, len(src_pages)):
        if src_pages[i] != src_pages[i - 1] + 1 or dst_pages[i] != dst_pages[i - 1] + 1:
            runs += 1
    return runs


def _count_page_runs(page_ids: list[int]) -> int:
    if not page_ids:
        return 0
    runs = 1
    for i in range(1, len(page_ids)):
        if page_ids[i] != page_ids[i - 1] + 1:
            runs += 1
    return runs


def _make_host_pool(page_num: int, page_size: int = 16) -> TpuDMAHostKVPool:
    pool = TpuDMAHostKVPool.__new__(TpuDMAHostKVPool)
    pool.page_size = page_size
    pool.page_num = page_num
    pool.lock = threading.RLock()
    pool.transfer = SimpleNamespace(
        backup=lambda d, h: NOOP_EVENT,
        load=lambda h, d: NOOP_EVENT,
    )
    pool.clear()
    return pool


def _make_device_allocator(
    num_pages: int = 32, page_size: int = 4
) -> TpuPagedTokenToKVPoolAllocator:
    alloc = TpuPagedTokenToKVPoolAllocator(
        size=num_pages * page_size,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=SimpleNamespace(),
        page_size=page_size,
        need_sort=True,
    )
    alloc.kv_free_fence = None
    return alloc


class _PollCopyDone:
    def __init__(self, *, done: bool = False) -> None:
        self.done = done
        self.sync_calls = 0

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.sync_calls += 1
        self.done = True


class _FakeFuture:
    def __init__(self) -> None:
        self.done = False
        self.awaits = 0

    def Ready(self) -> bool:
        return self.done

    def Await(self) -> None:
        self.awaits += 1
        self.done = True


class TestContiguousHostPagePool(CustomTestCase):
    def test_churn_coalesces_back_to_single_contiguous_run(self):
        page_size = 16
        page_num = 4096
        pool = _make_host_pool(page_num=page_num, page_size=page_size)
        rng = random.Random(2026)

        # Simulate LRU churn: allocate 200 multi-page blocks, free half in
        # shuffled order, reallocate, then free everything out of order.
        live: list[torch.Tensor] = []
        for _ in range(200):
            n_pages = rng.choice([4, 8, 12, 16, 24])
            tok = pool.alloc(n_pages * page_size)
            self.assertIsNotNone(tok)
            live.append(tok)

        rng.shuffle(live)
        evicted, kept = live[:100], live[100:]
        for tok in evicted:
            pool.free(tok)

        # Freeing out of order coalesces neighboring evicted blocks; freeing
        # the remaining half restores one single contiguous run.
        for tok in kept:
            pool.free(tok)

        self.assertEqual(len(pool.free_pages), page_num)
        self.assertEqual(pool.free_pages.num_runs(), 1)

        # Large host allocation (matching ~800k-token load-back scale: 2,521
        # pages) comes out as 1 contiguous run instead of O(N) fragmented pages.
        bulk = pool.alloc(2521 * page_size)
        self.assertIsNotNone(bulk)
        pages = (bulk[::page_size] // page_size).tolist()
        self.assertEqual(len(pages), 2521)
        self.assertEqual(_count_page_runs(pages), 1)
        self.assertEqual(pages, list(range(2521)))

    def test_fragmented_fallback_picks_longest_runs_deterministically(self):
        free_pool = _ContiguousFreePagePool(0)
        # Create disjoint free runs of lengths 3, 6, 4, 6.
        free_pool.push_pages(
            [0, 1, 2, 10, 11, 12, 13, 14, 15, 30, 31, 32, 33, 50, 51, 52, 53, 54, 55]
        )
        self.assertEqual(free_pool.num_runs(), 4)

        # Request 10 pages (> longest single run of 6): must take longest runs
        # first ([10..15] length 6, then prefix [50..53] length 4) emitted in
        # ascending page-ID order.
        picked = free_pool.pop_pages(10)
        self.assertEqual(picked, [10, 11, 12, 13, 14, 15, 50, 51, 52, 53])
        self.assertEqual(_count_page_runs(picked), 2)
        self.assertEqual(list(free_pool), [0, 1, 2, 30, 31, 32, 33, 54, 55])

    def test_small_allocs_best_fit_small_gaps_without_splitting_large_run(self):
        free_pool = _ContiguousFreePagePool(0)
        free_pool.push_pages(list(range(0, 100)) + [200, 201] + list(range(300, 400)))
        self.assertEqual(free_pool.num_runs(), 3)

        # A 2-page small allocation fills the exact 2-page gap [200, 202),
        # leaving both 100-page runs untouched.
        small = free_pool.pop_pages(2)
        self.assertEqual(small, [200, 201])
        self.assertEqual(free_pool.num_runs(), 2)

        large = free_pool.pop_pages(64)
        self.assertEqual(large, list(range(0, 64)))

    def test_alloc_free_edge_cases_and_metadata_discard(self):
        pool = _make_host_pool(page_num=8, page_size=4)
        self.assertEqual(pool.alloc(0).tolist(), [])
        self.assertEqual(pool.free(torch.empty(0, dtype=torch.int64)), 0)
        self.assertIsNone(pool.alloc(9 * 4))

        table = HostPageMetadata(pool)
        first = pool.alloc(4)
        second = pool.alloc(4)
        self.assertEqual(first.tolist(), [0, 1, 2, 3])
        self.assertEqual(second.tolist(), [4, 5, 6, 7])
        table.restore([0, 1], [b"a", b"b"])
        pool.free(first)
        self.assertEqual(table.export([0, 1]), [b"", b"b"])
        self.assertIn(0, pool.free_pages)
        self.assertNotIn(1, pool.free_pages)

    def test_unified_shared_host_state_swa_multi_group_contiguous_expansion(self):
        num_swa_groups = 5
        page_size = 4
        backing = SimpleNamespace(
            page_buffers=lambda: [
                torch.empty((16, page_size, 1, 2, 8), dtype=torch.bfloat16)
            ],
            store_dtype=torch.bfloat16,
        )
        unified_pool = SimpleNamespace(
            size=64 * page_size,
            layout=SimpleNamespace(num_swa_groups=num_swa_groups),
            kv_pool=backing,
            full=SimpleNamespace(num_layers=2),
            swa=SimpleNamespace(num_layers=10),
            swa_group_pages=torch.zeros((num_swa_groups - 1, 64), dtype=torch.int32),
        )
        with (
            patch.object(host_base, "ranks_per_host", return_value=1),
            patch.object(
                host_base, "available_host_memory_bytes", return_value=1 << 40
            ),
            patch(
                "sglang_tpu.kv_pool_host.unified_hicache_swa_share", return_value=0.5
            ),
            patch(
                "sglang_tpu.kv_pool_host.create_tpu_dma_kv_transfer",
                return_value=SimpleNamespace(
                    backup=lambda d, h: NOOP_EVENT,
                    load=lambda h, d: NOOP_EVENT,
                    destroy=lambda: None,
                ),
            ),
        ):
            full_host, swa_host = TpuDMAUnifiedHostKVPool.build_pair(
                unified_pool,
                io_backend="tpu-sync",
                host_to_device_ratio=2.0,
                host_size=0,
                page_size=page_size,
            )

        # Churn Full and SWA allocations, free everything out of order.
        f1 = full_host.alloc(8 * page_size)
        s1 = swa_host.alloc(4 * page_size)
        f2 = full_host.alloc(8 * page_size)
        s2 = swa_host.alloc(4 * page_size)
        full_host.free(f2)
        swa_host.free(s1)
        full_host.free(f1)
        swa_host.free(s2)

        domain = full_host.shared_allocation_domain
        self.assertEqual(domain.free_pages.num_runs(), 1)

        # Re-allocate 8 logical SWA pages (40 physical pages): expanded
        # physical page list must be 1 single contiguous DMA run.
        swa_tok = swa_host.alloc(8 * page_size)
        expanded = swa_host._expand_pages(swa_tok, domain.swa_group_pages)
        self.assertEqual(len(expanded), 8 * num_swa_groups)
        self.assertEqual(_count_page_runs(expanded), 1)


class TestRaidenPairedPageSort(CustomTestCase):
    def test_sort_page_pairs_preserves_mapping_and_minimizes_runs(self):
        cases = [
            ("empty", [], [], 0),
            ("single", [7], [3], 1),
            ("already_sorted_contiguous", [10, 11, 12, 13], [20, 21, 22, 23], 1),
            ("reversed_contiguous", [13, 12, 11, 10], [23, 22, 21, 20], 1),
            (
                "shuffled_two_runs",
                [12, 50, 10, 52, 11, 51, 13, 53],
                [22, 80, 20, 82, 21, 81, 23, 83],
                2,
            ),
        ]
        for name, src, dst, expected_runs in cases:
            with self.subTest(case=name):
                sorted_src, sorted_dst = _sort_page_pairs(src, dst)
                self.assertEqual(len(sorted_src), len(src))
                self.assertEqual(len(sorted_dst), len(dst))
                self.assertEqual(dict(zip(sorted_src, sorted_dst)), dict(zip(src, dst)))
                self.assertEqual(
                    _count_coalesced_runs(sorted_src, sorted_dst), expected_runs
                )

    def test_already_sorted_fast_path_returns_original_lists(self):
        src = [0, 1, 2, 3, 10, 11]
        dst = [5, 6, 7, 8, 20, 21]
        out_src, out_dst = _sort_page_pairs(src, dst)
        self.assertIs(out_src, src)
        self.assertIs(out_dst, dst)

    def test_raiden_transfer_backup_and_load_sort_pairs_and_preserve_data(self):
        host_buf = torch.zeros((32, 4), dtype=torch.int64)
        dev_buf = torch.arange(32 * 4, dtype=torch.int64).reshape(32, 4)
        recorded = []

        class _FakeMgr:
            def d2h(self, dev_pages, host_pages, counts):
                recorded.append(
                    ("d2h", list(dev_pages), list(host_pages), list(counts))
                )
                for dp, hp in zip(dev_pages, host_pages):
                    host_buf[hp] = dev_buf[dp]
                return _FakeFuture()

            def h2d(self, host_pages, dev_pages, counts):
                recorded.append(
                    ("h2d", list(host_pages), list(dev_pages), list(counts))
                )
                for hp, dp in zip(host_pages, dev_pages):
                    dev_buf[dp] = host_buf[hp]
                return _FakeFuture()

        xfer = RaidenKVTransfer.__new__(RaidenKVTransfer)
        xfer._mgr = _FakeMgr()

        # Out-of-order pairs whose sorted form is 1 contiguous run of 8 pages.
        dev_in = [15, 12, 10, 17, 11, 14, 16, 13]
        host_in = [5, 2, 0, 7, 1, 4, 6, 3]
        expected_dev = dev_buf[10:18].clone()

        xfer.backup(dev_in, host_in)
        self.assertEqual(recorded[-1][0], "d2h")
        self.assertEqual(recorded[-1][1], list(range(10, 18)))
        self.assertEqual(recorded[-1][2], list(range(0, 8)))
        self.assertEqual(recorded[-1][3], [1] * 8)
        self.assertTrue(torch.equal(host_buf[0:8], expected_dev))

        # Wipe target slots 20..27 and load back with shuffled inputs.
        dev_buf[20:28].zero_()
        host_load_in = [3, 0, 6, 2, 7, 1, 5, 4]
        dev_load_in = [23, 20, 26, 22, 27, 21, 25, 24]
        xfer.load(host_load_in, dev_load_in)
        self.assertEqual(recorded[-1][0], "h2d")
        self.assertEqual(recorded[-1][1], list(range(0, 8)))
        self.assertEqual(recorded[-1][2], list(range(20, 28)))
        self.assertEqual(recorded[-1][3], [1] * 8)
        self.assertTrue(torch.equal(dev_buf[20:28], expected_dev))


class TestKVFreeFencePreEvictAndD2HOrdering(CustomTestCase):
    def test_potential_held_pages_is_deterministic_across_ranks_with_skewed_polls(self):
        alloc0 = _make_device_allocator(num_pages=16, page_size=4)
        alloc1 = _make_device_allocator(num_pages=16, page_size=4)
        fence0 = KVFreeFence(synchronize_device=lambda: None)
        fence1 = KVFreeFence(synchronize_device=lambda: None)
        fence0.attach(alloc0)
        fence1.attach(alloc1)

        # Allocate identical pages on both ranks.
        tok0 = alloc0.alloc(24, return_host=True)
        tok1 = alloc1.alloc(24, return_host=True)
        old_horizon = fence0._time_counter()
        fence1._time_counter()

        # Both ranks form & launch batch 1; rank 0 hardware finishes faster.
        fence0.on_batch_formed()
        fence1.on_batch_formed()
        cd0 = _PollCopyDone(done=True)
        cd1 = _PollCopyDone(done=False)
        fence0.on_forward_launched(SimpleNamespace(copy_done=cd0))
        fence1.on_forward_launched(SimpleNamespace(copy_done=cd1))

        # Free 4 pages without old horizon (held), and 2 pages with old horizon (unheld).
        alloc0.free(tok0[:16])
        alloc1.free(tok1[:16])
        with fence0.freeing_values_written_before(old_horizon):
            alloc0.free(tok0[16:24])
        with fence1.freeing_values_written_before(old_horizon):
            alloc1.free(tok1[16:24])

        # Poll retires batch 1 on rank 0 only.
        fence0.retire_completed()
        fence1.retire_completed()
        self.assertEqual(alloc0.held_pages.num_pages, 0)
        self.assertEqual(alloc1.held_pages.num_pages, 4)

        # Deterministic logical upper bound MUST agree across both ranks!
        self.assertEqual(fence0.potential_held_pages(alloc0), 4)
        self.assertEqual(fence1.potential_held_pages(alloc1), 4)

    def test_ensure_free_pages_retires_completed_before_device_sync(self):
        sync_calls = 0

        def sync():
            nonlocal sync_calls
            sync_calls += 1

        alloc = _make_device_allocator(num_pages=8, page_size=4)
        fence = KVFreeFence(synchronize_device=sync)
        fence.attach(alloc)

        # Consume all 8 pages, form & launch forward, free 4 pages while in flight.
        tok = alloc.alloc(32, return_host=True)
        fence.on_batch_formed()
        cd = _PollCopyDone(done=True)
        fence.on_forward_launched(SimpleNamespace(copy_done=cd))
        alloc.free(tok[:16])
        self.assertEqual(alloc.held_pages.num_pages, 4)

        # Forward already finished on hardware: non-forward alloc reclaims via
        # retire_completed() with ZERO blocking device syncs.
        reused = alloc.alloc(16, return_host=True)
        self.assertIsNotNone(reused)
        self.assertEqual(sync_calls, 0)

        # Now repeat while forward is STILL running: MUST synchronize the
        # target forward event before handing out held pages so a DMA never
        # overwrites an in-flight forward, without issuing a full device sync.
        fence.on_batch_formed()
        cd2 = _PollCopyDone(done=False)
        fence.on_forward_launched(SimpleNamespace(copy_done=cd2))
        alloc.free(reused)
        self.assertEqual(alloc.held_pages.num_pages, 4)
        reused2 = alloc.alloc(16, return_host=True)
        self.assertIsNotNone(reused2)
        self.assertEqual(cd2.sync_calls, 1)
        self.assertEqual(fence.stats.event_syncs, 1)
        self.assertEqual(sync_calls, 0)

        # Preserve #3069's delayed-sampling unrecorded-event guard: even when
        # copy_done exposes query() and synchronize(), a pending
        # delay_sample_func must fall back to full device sync rather than
        # polling or waiting on an unrecorded event.
        fence.on_batch_formed()
        cd3 = _PollCopyDone(done=True)
        fence.on_forward_launched(
            SimpleNamespace(copy_done=cd3, delay_sample_func=lambda: None)
        )
        alloc.free(reused2)
        self.assertEqual(alloc.held_pages.num_pages, 4)
        reused3 = alloc.alloc(16, return_host=True)
        self.assertIsNotNone(reused3)
        self.assertEqual(cd3.sync_calls, 0)
        self.assertEqual(sync_calls, 1)

    def test_pre_evict_unheld_for_load_avoids_device_sync_and_skips_write_back(self):
        sync_calls = 0

        def sync():
            nonlocal sync_calls
            sync_calls += 1

        alloc = _make_device_allocator(num_pages=10, page_size=4)
        fence = KVFreeFence(synchronize_device=sync)
        fence.attach(alloc)

        # Allocate all 10 pages: 4 are "old cached radix leaves", 4 are freed
        # while a forward is running (held), 2 stay locked.
        old_cached = alloc.alloc(16, return_host=True)
        recent = alloc.alloc(16, return_host=True)
        _locked = alloc.alloc(8, return_host=True)
        old_horizon = fence._time_counter()

        fence.on_batch_formed()
        fence.on_forward_launched(SimpleNamespace(copy_done=_PollCopyDone(done=False)))
        alloc.free(recent)
        # Allocator reports 16 available tokens, all 16 held; 0 unheld.
        self.assertEqual(alloc.available_size(), 16)
        self.assertEqual(alloc.held_pages.num_pages, 4)

        evict_calls: list[EvictParams] = []
        old_freed = False

        class _FakeTreeCache:
            def evict(self, params: EvictParams) -> None:
                nonlocal old_freed
                evict_calls.append(params)
                if not old_freed and params.num_tokens > 0:
                    old_freed = True
                    with fence.freeing_values_written_before(old_horizon):
                        alloc.free(old_cached)

        tree_cache = _FakeTreeCache()
        ctrl = object.__new__(TpuDMAHybridCacheController)
        ctrl.kv_free_fence = fence
        ctrl.mem_pool_device_allocator = alloc
        ctrl.write_policy = "write_back"
        ctrl.attach_tree_cache(tree_cache)

        # write_back must NOT pre-evict (would trigger synchronous backup).
        ctrl._pre_evict_unheld_for_load(full_tokens=16, extra_pools=None)
        self.assertEqual(evict_calls, [])

        # write_through pre-evicts the 16-token shortfall into unheld free
        # pages so the subsequent DMA-target alloc completes with 0 syncs!
        ctrl.write_policy = "write_through"
        ctrl._pre_evict_unheld_for_load(full_tokens=16, extra_pools=None)
        self.assertEqual(len(evict_calls), 1)
        self.assertEqual(evict_calls[0].num_tokens, 16)

        dst = alloc.alloc(16, return_host=True)
        self.assertIsNotNone(dst)
        self.assertEqual(sync_calls, 0)

    def test_pre_evict_handles_swa_extra_pool_shortfall(self):
        full_alloc = _make_device_allocator(num_pages=8, page_size=4)
        swa_alloc = _make_device_allocator(num_pages=8, page_size=4)
        fence = KVFreeFence(synchronize_device=lambda: None)
        fence.attach(full_alloc)
        fence.attach(swa_alloc)

        # Hold 4 SWA pages (leaving 0 unheld SWA, 16 total available SWA).
        swa_tok = swa_alloc.alloc(32, return_host=True)
        fence.on_batch_formed()
        fence.on_forward_launched(SimpleNamespace(copy_done=_PollCopyDone(done=False)))
        swa_alloc.free(swa_tok[:16])

        evict_calls: list[EvictParams] = []

        class _TreeCache:
            def evict(self, params: EvictParams) -> None:
                evict_calls.append(params)

        tree_cache = _TreeCache()
        ctrl = object.__new__(TpuDMAHybridCacheController)
        ctrl.kv_free_fence = fence
        ctrl.mem_pool_device_allocator = SimpleNamespace(
            full_attn_allocator=full_alloc,
            swa_attn_allocator=swa_alloc,
        )
        ctrl.write_policy = "write_through"
        ctrl.attach_tree_cache(tree_cache)

        ctrl._pre_evict_unheld_for_load(
            full_tokens=0,
            extra_pools=[
                PoolTransfer(
                    name=PoolName.SWA,
                    host_indices=torch.arange(12, dtype=torch.int64),
                    device_indices=None,
                )
            ],
        )
        self.assertEqual(len(evict_calls), 1)
        self.assertEqual(evict_calls[0].num_tokens, 0)
        self.assertEqual(
            evict_calls[0].window_num_tokens, {BaseSWAKVPool.WINDOW_SUB_POOL: 12}
        )

    def test_fenced_d2h_deferred_behind_h2d_and_blocking_sync_flushes_cleanly(self):
        fifo: list[str] = []
        fence = KVFreeFence(synchronize_device=lambda: None)
        fence.on_batch_formed()
        cd = _PollCopyDone(done=True)
        fence.on_forward_launched(SimpleNamespace(copy_done=cd))

        # Queue a fenced D2H backup while forward is in flight.
        d2h_event = deferred_dma_read(
            fence, lambda: (fifo.append("d2h"), NOOP_EVENT)[1]
        )
        self.assertEqual(fifo, [])

        scheduler = SimpleNamespace(
            pp_kv_free_fence=fence,
            kv_free_fence=None,
            tree_cache=None,
        )
        # Pre-prefill fence poll retires forward but defers D2H callback.
        with patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(pp_async_batch_depth=2),
        ):
            hicache_dma_ordering.defer_d2h_before_pp_fence_poll(scheduler)
        fence.retire_completed()
        self.assertEqual(fifo, [])

        # Prefill build issues H2D first; hook's finally flushes D2H behind it.
        def fake_get_new_batch_prefill(_sched):
            fifo.append("h2d")
            return "plan"

        res = hicache_dma_ordering.flush_d2h_after_prefill_build(
            fake_get_new_batch_prefill, scheduler
        )
        self.assertEqual(res, "plan")
        self.assertEqual(fifo, ["h2d", "d2h"])
        self.assertTrue(d2h_event.query())

        # Blocking synchronize while deferral is active must flush immediately
        # without deadlocking or calling wait_for_in_flight unnecessarily.
        fence.set_defer_after_callbacks(True)
        ev2 = deferred_dma_read(
            fence, lambda: (fifo.append("d2h_blocking"), NOOP_EVENT)[1]
        )
        self.assertFalse(ev2.issued)
        ev2.synchronize()
        self.assertTrue(ev2.issued)
        self.assertEqual(fifo[-1], "d2h_blocking")
        fence.set_defer_after_callbacks(False)

    def test_unfenced_controller_defers_d2h_behind_h2d_and_flushes_on_sync(self):
        fifo: list[str] = []
        ctrl = object.__new__(TpuDMAHybridCacheController)
        ctrl.kv_free_fence = None
        ctrl.write_queue = [
            SimpleNamespace(
                node_ids=[1],
                device_indices=torch.arange(4),
                host_indices=torch.arange(4),
                pool_transfers=None,
            )
        ]
        ctrl.ack_write_queue = []
        ctrl._issue_pool_dmas = lambda op, load: [
            (fifo.append("h2d" if load else "d2h"), NOOP_EVENT)[1]
        ]
        ctrl._num_tokens_by_pool = lambda op: {}
        ctrl._transfer_num_bytes = lambda op: 0

        scheduler = SimpleNamespace(
            kv_free_fence=None,
            pp_kv_free_fence=None,
            tree_cache=SimpleNamespace(cache_controller=ctrl),
        )
        with patch(
            "sglang_tpu.tpu_dma_hybrid_cache_controller.CacheOperation.merge_ops",
            side_effect=lambda q: q[0],
        ):
            hicache_dma_ordering.defer_d2h_before_hicache_events(scheduler)
            ctrl.start_writing()
            self.assertEqual(fifo, [])

            def fake_prefill(_sched):
                fifo.append("h2d")
                return "plan"

            hicache_dma_ordering.flush_d2h_after_prefill_build(fake_prefill, scheduler)
            self.assertEqual(fifo, ["h2d", "d2h"])

            # Blocking synchronize on a deferred unfenced ack flushes immediately.
            ctrl.set_defer_writes(True)
            ctrl.write_queue = [
                SimpleNamespace(
                    node_ids=[2],
                    device_indices=torch.arange(4),
                    host_indices=torch.arange(4),
                    pool_transfers=None,
                )
            ]
            ctrl.start_writing()
            self.assertEqual(fifo, ["h2d", "d2h"])
            ctrl.ack_write_queue[-1].finish_event.synchronize()
            self.assertEqual(fifo, ["h2d", "d2h", "d2h"])
            ctrl.set_defer_writes(False)

    def test_wait_until_only_syncs_target_forward_not_newer_in_flight_forwards(self):
        device_syncs = 0

        def full_device_sync():
            nonlocal device_syncs
            device_syncs += 1

        alloc = _make_device_allocator(num_pages=8, page_size=4)
        fence = KVFreeFence(synchronize_device=full_device_sync)
        fence.attach(alloc)

        # Launch 6 in-flight forwards (mirrors PP1..PP6 wave queue depth).
        events = []
        tok_a = alloc.alloc(16, return_host=True)  # 4 pages
        tok_b = alloc.alloc(16, return_host=True)  # 4 pages

        fence.on_batch_formed()
        ev0 = _PollCopyDone(done=False)
        fence.on_forward_launched(SimpleNamespace(copy_done=ev0))
        events.append(ev0)
        # Queue a deferred D2H backup AND free 4 pages after forward 1.
        dma_issued = []
        dma_ev = deferred_dma_read(
            fence, lambda: (dma_issued.append("d2h_seq1"), NOOP_EVENT)[1]
        )
        alloc.free(tok_a)

        # Launch 5 newer forwards (seq 2..6) and free 4 more pages at seq 6.
        for _ in range(5):
            fence.on_batch_formed()
            ev = _PollCopyDone(done=False)
            fence.on_forward_launched(SimpleNamespace(copy_done=ev))
            events.append(ev)
        alloc.free(tok_b)
        self.assertEqual(alloc.held_pages.num_pages, 8)

        # Blocking on seq 1's deferred D2H MUST wait ONLY on ev0 (seq 1),
        # leaving seq 2..6 pipelined with ZERO full device syncs.
        dma_ev.synchronize()
        self.assertEqual(dma_issued, ["d2h_seq1"])
        self.assertEqual(ev0.sync_calls, 1)
        self.assertEqual([ev.sync_calls for ev in events[1:]], [0, 0, 0, 0, 0])
        self.assertEqual(device_syncs, 0)
        self.assertEqual(fence.stats.event_syncs, 1)
        # Seq 1's 4 held pages were released too, while seq 6's 4 remain held.
        self.assertEqual(alloc.held_pages.num_pages, 4)

        # Allocating 4 pages reuses seq 1's released pages without touching seq 2..6.
        reused = alloc.alloc(16, return_host=True)
        self.assertIsNotNone(reused)
        self.assertEqual([ev.sync_calls for ev in events[1:]], [0, 0, 0, 0, 0])
        self.assertEqual(device_syncs, 0)

    def test_pp0_write_ack_lead_holds_ready_until_wave_finishes_or_drains_idle(self):
        fence0 = KVFreeFence(synchronize_device=lambda: None)
        fence1 = KVFreeFence(synchronize_device=lambda: None)
        sched0 = SimpleNamespace(pp_kv_free_fence=fence0)
        sched1 = SimpleNamespace(pp_kv_free_fence=fence1)

        with patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(pp_async_batch_depth=1, pp_size=8, pp_rank=0),
        ):
            hicache_dma_ordering.defer_d2h_before_pp_fence_poll(sched0)
        with patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(pp_async_batch_depth=1, pp_size=8, pp_rank=1),
        ):
            hicache_dma_ordering.defer_d2h_before_pp_fence_poll(sched1)

        self.assertEqual(fence0.pp_write_ack_lead, 7)
        self.assertEqual(fence1.pp_write_ack_lead, 0)
        fence0.set_defer_after_callbacks(False)

        # Forward 1 finishes on PP0, backup issues and finishes immediately on PP0,
        # while newer forwards 2..8 are still running on the PP8 wave.
        ev1 = _PollCopyDone(done=True)
        fence0.on_batch_formed()
        fence0.on_forward_launched(SimpleNamespace(copy_done=ev1))
        fence0.retire_completed()
        dma_done = _PollCopyDone(done=True)
        ack1 = deferred_dma_read(fence0, lambda: dma_done)
        self.assertTrue(ack1.issued)

        wave_evs = []
        for _ in range(7):  # forwards 2..8
            fence0.on_batch_formed()
            ev = _PollCopyDone(done=False)
            fence0.on_forward_launched(SimpleNamespace(copy_done=ev))
            wave_evs.append(ev)

        # While forwards 2..7 complete (completed_seq <= 7 < 1 + 7 = 8) and
        # forward 8 is still running, PP0 holds ack1.query() == False so PP1..PP7
        # do not stall before finishing forward 1.
        for i in range(6):
            wave_evs[i].done = True
            fence0.retire_completed()
            self.assertFalse(ack1.query())

        # Launch forward 9 so wave stays busy, then complete forward 8
        # (completed_seq == 8 == 1 + 7): ack1 now reports ready!
        fence0.on_batch_formed()
        ev9 = _PollCopyDone(done=False)
        fence0.on_forward_launched(SimpleNamespace(copy_done=ev9))
        wave_evs[6].done = True
        fence0.retire_completed()
        self.assertTrue(ack1.query())

        # End-of-burst idle drain: forward 9 completes with no further launches;
        # a backup tagged at seq 9 reports ready immediately once idle.
        ack9 = deferred_dma_read(fence0, lambda: _PollCopyDone(done=True))
        self.assertFalse(ack9.query())
        ev9.done = True
        fence0.retire_completed()
        self.assertTrue(ack9.query())

    def test_hicache_dma_ordering_hook_targets_resolve(self):
        for target, _hook, _hook_type in hicache_dma_ordering.hook_specs():
            obj_path, attr_name = target.rsplit(".", 1)
            obj = pkgutil.resolve_name(obj_path)
            self.assertTrue(
                hasattr(obj, attr_name), f"Hook target {target!r} does not exist"
            )


class _FakeTreeNode:
    def __init__(self, node_id: int, write_horizon: float, parent=None) -> None:
        self.id = node_id
        self.write_horizon = write_horizon
        self.parent = parent
        self.children: dict[int, _FakeTreeNode] = {}
        if parent is not None:
            parent.children[node_id] = self


def _stamp_path(node: _FakeTreeNode, now: float) -> None:
    cur = node
    while cur is not None:
        cur.write_horizon = now
        cur = cur.parent


class TestWriteHorizonHygieneAndIterativePreEvict:
    @pytest.mark.parametrize(
        "pp_size,pp_async_depth,pp_rank,expected_window,expected_lead",
        [
            pytest.param(1, 1, 0, 3, 0, id="non_pp_depth1"),
            pytest.param(1, 2, 0, 4, 0, id="non_pp_depth2"),
            pytest.param(8, 1, 0, 9, 7, id="pp8_stage0_depth1"),
            pytest.param(8, 1, 7, 9, 0, id="pp8_stage7_depth1"),
            pytest.param(4, 2, 0, 6, 3, id="pp4_stage0_depth2"),
        ],
    )
    def test_pp_logical_flight_window_covers_pp_loop_size(
        self,
        pp_size: int,
        pp_async_depth: int,
        pp_rank: int,
        expected_window: int,
        expected_lead: int,
    ):
        fence = KVFreeFence(synchronize_device=lambda: None)
        sched = SimpleNamespace(pp_kv_free_fence=fence)
        with patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(
                pp_size=pp_size,
                pp_async_batch_depth=pp_async_depth,
                pp_rank=pp_rank,
            ),
        ):
            hicache_dma_ordering.defer_d2h_before_pp_fence_poll(sched)
        assert fence._logical_flight_window == expected_window
        assert fence.pp_write_ack_lead == expected_lead

    @pytest.mark.parametrize(
        "mode",
        [
            pytest.param("write_through", id="write_through_ack"),
            pytest.param("load_back", id="load_back_transfers"),
            pytest.param("loading_check", id="loading_check_single_receipt"),
            pytest.param("loading_check_list", id="loading_check_receipt_list"),
        ],
    )
    def test_read_only_and_dma_unlocks_preserve_write_horizon(self, mode: str):
        root = _FakeTreeNode(0, write_horizon=10.0)
        parent = _FakeTreeNode(1, write_horizon=20.0, parent=root)
        leaf = _FakeTreeNode(2, write_horizon=30.0, parent=parent)
        nodes = {0: root, 1: parent, 2: leaf}
        tree_core = SimpleNamespace(node_by_id=nodes.__getitem__)

        if mode == "write_through":
            cache = SimpleNamespace(
                buffer_pipeline=None,
                tree_core=tree_core,
                ongoing_write_through={99: (2, "lock_params", [2])},
            )

            def orig(_cache, ack_id):
                assert ack_id == 99
                _stamp_path(leaf, 999.0)

            hicache_dma_ordering.preserve_write_horizon_on_write_through_ack(
                orig, cache, 99
            )
        elif mode == "load_back":
            cache = SimpleNamespace(tree_core=tree_core)

            def orig(_cache, *, node_id):
                assert node_id == 2
                _stamp_path(leaf, 999.0)
                return True

            assert hicache_dma_ordering.preserve_write_horizon_on_load_back_transfers(
                orig, cache, node_id=2
            )
        else:
            receipt = (2, "lock", "host_lock")
            ongoing = {2: [receipt] if mode == "loading_check_list" else receipt}
            cache = SimpleNamespace(
                buffer_pipeline=None,
                tree_core=tree_core,
                ongoing_load_back=ongoing,
                cache_controller=SimpleNamespace(
                    ack_load_queue=[SimpleNamespace(node_ids=[2])]
                ),
            )

            def orig(_cache):
                _stamp_path(leaf, 999.0)

            hicache_dma_ordering.preserve_write_horizon_on_loading_check(orig, cache)

        assert root.write_horizon == 10.0
        assert parent.write_horizon == 20.0
        assert leaf.write_horizon == 30.0

    @pytest.mark.parametrize(
        "ancestor_horizon,done_horizon,is_aborted,topo,expected_ancestor,expected_new",
        [
            # Old ancestor + old done_horizon -> bounded by done_horizon (not NOW=999).
            pytest.param(
                20.0, 50.0, False, None, 50.0, None, id="old_ancestor_success"
            ),
            # Live ancestor newer than done_horizon -> preserves live horizon (800).
            pytest.param(
                800.0, 50.0, False, None, 800.0, None, id="live_ancestor_preserved"
            ),
            # Aborted transfer -> restores exact prior horizon (20), not done_horizon.
            pytest.param(
                20.0, 50.0, True, None, 20.0, None, id="aborted_restores_prior"
            ),
            # Newly created leaf -> receives done_horizon (50), not NOW=999.
            pytest.param(
                20.0,
                50.0,
                False,
                "new_leaf",
                50.0,
                50.0,
                id="new_leaf_uses_done_horizon",
            ),
            # Split of an OLD child (40) -> split parent gets max(50, 40) = 50.
            pytest.param(
                20.0, 50.0, False, "split_old", 50.0, 50.0, id="split_old_child"
            ),
            # Split of a LIVE child (850) -> split parent inherits 850 (NEVER lowers!).
            pytest.param(
                20.0, 50.0, False, "split_live", 50.0, 850.0, id="split_live_child_safe"
            ),
        ],
    )
    def test_prefill_transfer_release_bounds_write_horizon_safely(
        self,
        ancestor_horizon: float,
        done_horizon: float,
        is_aborted: bool,
        topo: str | None,
        expected_ancestor: float,
        expected_new: float | None,
    ):
        root = _FakeTreeNode(0, write_horizon=10.0)
        ancestor = _FakeTreeNode(1, write_horizon=ancestor_horizon, parent=root)
        nodes = {0: root, 1: ancestor}
        extra_child = None
        if topo == "split_old":
            extra_child = _FakeTreeNode(5, write_horizon=40.0, parent=ancestor)
            nodes[5] = extra_child
        elif topo == "split_live":
            extra_child = _FakeTreeNode(5, write_horizon=850.0, parent=ancestor)
            nodes[5] = extra_child

        tree_cache = SimpleNamespace(
            tree_core=SimpleNamespace(node_by_id=nodes.__getitem__)
        )
        req = SimpleNamespace(
            last_node=1,
            pending_bootstrap=False,
            finished_reason=FINISH_ABORT() if is_aborted else None,
            _tpu_prefill_done_horizon=done_horizon,
        )
        scheduler = SimpleNamespace(
            tree_cache=tree_cache,
            disagg_prefill_transfer_queue=[req],
        )
        created_node = None

        def orig(_sched):
            nonlocal created_node
            if topo == "new_leaf":
                created_node = _FakeTreeNode(9, write_horizon=999.0, parent=ancestor)
                nodes[9] = created_node
                req.last_node = 9
                _stamp_path(created_node, 999.0)
            elif topo in ("split_old", "split_live"):
                assert extra_child is not None
                del ancestor.children[extra_child.id]
                created_node = _FakeTreeNode(
                    9, write_horizon=extra_child.write_horizon, parent=ancestor
                )
                extra_child.parent = created_node
                created_node.children[extra_child.id] = extra_child
                nodes[9] = created_node
                req.last_node = 9
                _stamp_path(created_node, 999.0)
            else:
                _stamp_path(ancestor, 999.0)
            return [req]

        done = hicache_dma_ordering.preserve_write_horizon_on_prefill_transfer_release(
            orig, scheduler
        )
        assert done == [req]
        assert ancestor.write_horizon == expected_ancestor
        if expected_new is not None:
            assert created_node is not None
            assert created_node.write_horizon == expected_new

    def test_prefill_transfer_release_order_independent_for_shared_ancestor(self):
        root = _FakeTreeNode(0, write_horizon=10.0)
        shared = _FakeTreeNode(1, write_horizon=20.0, parent=root)
        nodes = {0: root, 1: shared}
        tree_cache = SimpleNamespace(
            tree_core=SimpleNamespace(node_by_id=nodes.__getitem__)
        )
        # req1 finished later (120) than req2 (80), released in order [req1, req2].
        req1 = SimpleNamespace(
            last_node=1,
            pending_bootstrap=False,
            finished_reason=None,
            _tpu_prefill_done_horizon=120.0,
        )
        req2 = SimpleNamespace(
            last_node=1,
            pending_bootstrap=False,
            finished_reason=None,
            _tpu_prefill_done_horizon=80.0,
        )
        scheduler = SimpleNamespace(
            tree_cache=tree_cache,
            disagg_prefill_transfer_queue=[req1, req2],
        )

        def orig(_sched):
            _stamp_path(shared, 999.0)
            return [req1, req2]

        hicache_dma_ordering.preserve_write_horizon_on_prefill_transfer_release(
            orig, scheduler
        )
        assert shared.write_horizon == 120.0

    def test_iterative_pre_evict_drains_mixed_held_and_unheld_with_zero_syncs(self):
        sync_calls = 0

        def sync():
            nonlocal sync_calls
            sync_calls += 1

        alloc = _make_device_allocator(num_pages=16, page_size=4)
        fence = KVFreeFence(synchronize_device=sync)
        fence.attach(alloc)

        # Allocate 16 pages: 4 old_a + 4 old_b (unheld), 4 held_evict, 4 initial held.
        old_a = alloc.alloc(16, return_host=True)
        old_b = alloc.alloc(16, return_host=True)
        held_evict = alloc.alloc(16, return_host=True)
        initial_held = alloc.alloc(16, return_host=True)
        old_horizon = fence._time_counter()

        fence.on_batch_formed()
        fence.on_forward_launched(SimpleNamespace(copy_done=_PollCopyDone(done=False)))
        alloc.free(initial_held)

        evict_calls: list[EvictParams] = []
        pass_idx = 0

        class _MixedTreeCache:
            def evict(self, params: EvictParams) -> None:
                nonlocal pass_idx
                evict_calls.append(params)
                pass_idx += 1
                if pass_idx == 1:
                    # Pass 1 frees 8 unheld + 8 held -> only +8 unheld progress.
                    with fence.freeing_values_written_before(old_horizon):
                        alloc.free(old_a[:8])
                    alloc.free(held_evict[:8])
                elif pass_idx == 2:
                    # Pass 2 frees the remaining 8 unheld -> reaches 16 unheld!
                    with fence.freeing_values_written_before(old_horizon):
                        alloc.free(old_b[:8])

        tree = _MixedTreeCache()
        ctrl = object.__new__(TpuDMAHybridCacheController)
        ctrl.kv_free_fence = fence
        ctrl.mem_pool_device_allocator = alloc
        ctrl.write_policy = "write_through"
        ctrl.attach_tree_cache(tree)

        ctrl._pre_evict_unheld_for_load(full_tokens=16, extra_pools=None)
        assert [c.num_tokens for c in evict_calls] == [16, 8]

        dst = alloc.alloc(16, return_host=True)
        assert dst is not None
        assert sync_calls == 0

    def test_iterative_pre_evict_stops_after_one_pass_when_all_victims_held(self):
        alloc = _make_device_allocator(num_pages=12, page_size=4)
        fence = KVFreeFence(synchronize_device=lambda: None)
        fence.attach(alloc)

        held_a = alloc.alloc(16, return_host=True)
        held_b = alloc.alloc(16, return_host=True)
        _locked = alloc.alloc(16, return_host=True)
        fence.on_batch_formed()
        fence.on_forward_launched(SimpleNamespace(copy_done=_PollCopyDone(done=False)))
        alloc.free(held_a)

        evict_calls: list[EvictParams] = []

        class _AllHeldTreeCache:
            def evict(self, params: EvictParams) -> None:
                evict_calls.append(params)
                # Frees pages without an old horizon -> held (0 unheld gain).
                if len(evict_calls) == 1:
                    alloc.free(held_b)

        tree = _AllHeldTreeCache()
        ctrl = object.__new__(TpuDMAHybridCacheController)
        ctrl.kv_free_fence = fence
        ctrl.mem_pool_device_allocator = alloc
        ctrl.write_policy = "write_through"
        ctrl.attach_tree_cache(tree)

        ctrl._pre_evict_unheld_for_load(full_tokens=16, extra_pools=None)
        assert len(evict_calls) == 1

    @pytest.mark.parametrize(
        "use_reclaim_fn",
        [
            pytest.param(True, id="with_reclaim_fn"),
            pytest.param(False, id="evict_fallback"),
        ],
    )
    def test_pre_evict_reclaims_held_draft_swa_sidecar_pages(
        self, use_reclaim_fn: bool
    ):
        sync_calls = 0

        def sync():
            nonlocal sync_calls
            sync_calls += 1

        full_alloc = _make_device_allocator(num_pages=8, page_size=4)
        swa_alloc = _make_device_allocator(num_pages=8, page_size=4)
        sc_alloc = _make_device_allocator(num_pages=8, page_size=4)
        fence = KVFreeFence(synchronize_device=sync)
        fence.attach(full_alloc)
        fence.attach(swa_alloc)
        fence.attach(sc_alloc)

        old_sc = sc_alloc.alloc(16, return_host=True)
        held_sc = sc_alloc.alloc(16, return_host=True)
        old_horizon = fence._time_counter()
        fence.on_batch_formed()
        fence.on_forward_launched(SimpleNamespace(copy_done=_PollCopyDone(done=False)))
        sc_alloc.free(held_sc)

        calls: list[object] = []

        def _free_old():
            with fence.freeing_values_written_before(old_horizon):
                sc_alloc.free(old_sc)

        class _Tree:
            def evict(self, params: EvictParams) -> None:
                calls.append(("evict", params))
                if len(calls) == 1:
                    _free_old()

        allocator = SimpleNamespace(
            full_attn_allocator=full_alloc,
            swa_attn_allocator=swa_alloc,
            draft_swa_sidecar=SimpleNamespace(allocator=sc_alloc),
        )
        if use_reclaim_fn:

            def _reclaim(_tree, need_pages: int) -> None:
                calls.append(("reclaim", need_pages))
                if len(calls) == 1:
                    _free_old()

            allocator._reclaim_draft_swa_sidecar = _reclaim

        tree = _Tree()
        ctrl = object.__new__(TpuDMAHybridCacheController)
        ctrl.kv_free_fence = fence
        ctrl.mem_pool_device_allocator = allocator
        ctrl.write_policy = "write_through"
        ctrl.attach_tree_cache(tree)

        ctrl._pre_evict_unheld_for_load(
            full_tokens=0,
            extra_pools=[
                PoolTransfer(
                    name=PoolName.SWA,
                    host_indices=torch.arange(16, dtype=torch.int64),
                    device_indices=None,
                )
            ],
        )
        assert len(calls) == 1
        if use_reclaim_fn:
            assert calls[0] == ("reclaim", 8)
        else:
            assert calls[0][1].window_num_tokens == {BaseSWAKVPool.WINDOW_SUB_POOL: 16}
        assert sc_alloc.alloc(16, return_host=True) is not None
        assert sync_calls == 0


class TestRaidenTransferParallelismDecoupling:
    @pytest.mark.parametrize(
        "raiden_par,read_par,expected_mgr_par,expected_read_par",
        [
            ("8", 1, 8, 1),
            ("8", 8, 8, 8),
            ("4", 2, 4, 2),
        ],
        ids=[
            "read_throttled_local_stays_8",
            "matched_parallelism_8",
            "independent_4_and_2",
        ],
    )
    def test_kv_cache_manager_keeps_raiden_parallelism_independent_of_start_read(
        self, raiden_par, read_par, expected_mgr_par, expected_read_par
    ):
        mgr_kwargs: list[dict] = []
        read_calls: list[dict] = []

        class _FakeNativeMgr:
            def start_read(
                self,
                req_id,
                uuid,
                remote_endpoint,
                remote_block_ids,
                local_block_ids,
                *,
                parallelism,
                destination,
            ):
                read_calls.append(
                    {
                        "req_id": req_id,
                        "parallelism": parallelism,
                        "destination": destination,
                    }
                )

        def _factory(_caches, **kwargs):
            mgr_kwargs.append(kwargs)
            return _FakeNativeMgr()

        native_module = ModuleType("tpu_sync.api.torch.kv_cache_manager")
        native_module.KVCacheManager = _factory
        buffer = SimpleNamespace(shape=(8, 4), nbytes=64)
        pool = SimpleNamespace(
            layer_num=1,
            start_layer=0,
            page_size=64,
            page_buffers=lambda: [buffer],
        )
        env = {
            "SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM": raiden_par,
            "SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM": "0",
        }

        with (
            patch.dict(sys.modules, {native_module.__name__: native_module}),
            patch.dict("os.environ", env, clear=False),
            patch(
                "sglang_tpu.raiden_transfer._transfer_parallelism",
                return_value=read_par,
            ),
        ):
            xfer = RaidenKVTransfer(pool, num_host_pages=8)
            xfer.start_read("r1", 1, "10.0.0.2:9000", [1, 2], [3, 4])

        assert len(mgr_kwargs) == 1
        assert mgr_kwargs[0]["parallelism"] == expected_mgr_par
        assert len(read_calls) == 1
        assert read_calls[0]["parallelism"] == expected_read_par
        assert read_calls[0]["destination"] == "host"


if __name__ == "__main__":
    unittest.main()
