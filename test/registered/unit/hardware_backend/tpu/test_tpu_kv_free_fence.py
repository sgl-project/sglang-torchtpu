"""KV pages freed under overlap stay out of non-forward allocations until the
forwards in flight at free time are processed, and KV backups wait for the
forwards writing their pages, also under pipeline parallelism."""

import ast
import functools
import subprocess
import sys
import textwrap
import unittest
import warnings
from array import array
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple
from unittest.mock import Mock, patch

import torch

import sglang
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.backend_extension import (
    SchedulerExtension,
)
from sglang.srt.mem_cache.allocation import (
    alloc_paged_token_slots_decode,
    alloc_paged_token_slots_extend,
    alloc_token_slots,
)
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import CustomSpecAlgo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of
from sglang_tpu.allocator_tpu import (
    TpuPagedTokenToKVPoolAllocator,
)
from sglang_tpu.kv_free_fence import (
    KVFreeFence,
    deferred_dma_read,
    get_kv_free_fence,
    install_kv_free_fence,
)
from sglang_tpu.scheduler_extension import TpuSchedulerExtension
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

register_cpu_ci(est_time=45, suite="base-a-test-cpu")

PAGE = 4

_install = functools.partial(
    install_kv_free_fence,
    spec_algorithm=SpeculativeAlgorithm.NONE,
    copies_draft_tail=False,
)


class _CopyDone:
    def __init__(self, log):
        self.log = log

    def synchronize(self):
        self.log.append("copy_done")


class TestKVFreeFence(CustomTestCase):
    def _setup(self, num_pages=4, need_sort=False):
        self.log = []
        self.allocator = TpuPagedTokenToKVPoolAllocator(
            size=num_pages * PAGE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=need_sort,
        )
        self.fence = _install(
            self.allocator, synchronize_device=lambda: self.log.append("device")
        )

    def _launch(self):
        result = SimpleNamespace(copy_done=_CopyDone(self.log))
        self.fence.on_batch_formed()
        self.fence.on_forward_launched(result)
        return result

    def _pages(self, locs):
        return set((locs[::PAGE] // PAGE).tolist())

    def _alloc_pages(self, num_pages):
        return self.allocator.alloc(num_pages * PAGE)

    def test_unscoped_allocation_never_gets_a_page_in_flight_forwards_write(self):
        """A page freed while forward N runs can be overwritten by forward N, so
        a host-to-device load into it must not be issued before N finishes."""
        for need_sort in (False, True):
            with self.subTest(need_sort=need_sort):
                self._setup(need_sort=need_sort)
                busy = self.allocator.alloc(2 * PAGE)
                spare = self.allocator.alloc(2 * PAGE)
                self._launch()
                self.allocator.free(busy)
                self.allocator.free(spare[:PAGE])

                # Free pages exist only on the held side, so the DMA waits.
                self.assertEqual(self.allocator.available_size(), 3 * PAGE)
                loaded = self._alloc_pages(3)
                self.assertEqual(self.log, ["device"])
                self.assertEqual(self.fence.stats.pages_held, 3)
                self.assertEqual(self.fence.stats.device_syncs, 1)
                self.assertEqual(
                    self._pages(loaded), self._pages(busy) | self._pages(spare[:PAGE])
                )

    def test_unscoped_allocation_uses_free_pages_without_waiting(self):
        self._setup()
        busy = self.allocator.alloc(2 * PAGE)
        self._launch()
        self.allocator.free(busy)

        loaded = self._alloc_pages(2)
        self.assertEqual(self.log, [])
        self.assertTrue(self._pages(loaded).isdisjoint(self._pages(busy)))
        self.assertIsNone(self._alloc_pages(3))
        self.assertEqual(self.log, [])

    def test_forward_allocations_borrow_held_pages_without_waiting(self):
        """Device compute runs in launch order, so a later forward's write to a
        held page lands after the in-flight forward's write."""
        self._setup()
        busy = self.allocator.alloc(4 * PAGE)
        self._launch()
        self.allocator.free(busy)

        tree_cache = SimpleNamespace(
            token_to_kv_pool_allocator=self.allocator,
            # No request rows: these allocations take token slots only.
            req_to_token_pool=None,
            supports_prefix_sharing=lambda: False,
        )
        alloc_token_slots(tree_cache, num_tokens=PAGE)
        alloc_paged_token_slots_extend(
            tree_cache,
            prefix_lens=torch.tensor([0]),
            prefix_lens_cpu=torch.tensor([0]),
            seq_lens=torch.tensor([PAGE + 1]),
            seq_lens_cpu=torch.tensor([PAGE + 1]),
            last_loc=torch.tensor([-1]),
            extend_num_tokens=PAGE + 1,
        )
        alloc_paged_token_slots_decode(
            tree_cache,
            seq_lens=torch.tensor([1]),
            seq_lens_cpu=torch.tensor([1]),
            last_loc=torch.tensor([-1]),
        )
        self.assertEqual(self.log, [])
        self.assertEqual(self.allocator.available_size(), 0)
        self.assertEqual(self.fence.stats.pages_borrowed, 4)

    def test_pages_release_once_every_forward_in_flight_at_free_is_processed(self):
        self._setup()
        early, late = self.allocator.alloc(2 * PAGE).split(PAGE)
        first = self._launch()
        self.allocator.free(early)
        second = self._launch()
        self.allocator.free(late)

        self.fence.on_forward_done(first)
        self.assertEqual(self.log, ["copy_done"])
        self.assertEqual(self.allocator.held_pages.num_pages, 1)
        self.fence.on_forward_done(second)
        self.assertEqual(self.allocator.held_pages.num_pages, 0)
        self.assertEqual(len(self.allocator.free_pages), 4)

        # With nothing in flight, frees go straight to the free list.
        self.allocator.free(self.allocator.alloc(PAGE))
        self.assertEqual(self.allocator.held_pages.num_pages, 0)

    def test_unqueued_result_is_ignored_and_a_skipped_result_asserts(self):
        """Loops without overlap process results they never queued; a queued
        result processed out of order would hold its pages forever."""
        self._setup()
        busy = self.allocator.alloc(PAGE)
        first = self._launch()
        second = self._launch()
        self.allocator.free(busy)

        self.fence.on_forward_done(SimpleNamespace(copy_done=None))
        self.assertEqual(self.allocator.held_pages.num_pages, 1)
        with self.assertRaises(AssertionError):
            self.fence.on_forward_done(second)
        self.fence.on_forward_done(first)
        self.fence.on_forward_done(second)
        self.assertEqual(self.allocator.held_pages.num_pages, 0)

    def test_frees_after_a_device_sync_are_not_held(self):
        """A device sync finishes every launched forward, so frees made before
        their results are processed have nothing left to wait for."""
        self._setup()
        early, late = self.allocator.alloc(2 * PAGE).split(PAGE)
        self._launch()
        self.allocator.free(early)
        self.fence.wait_for_in_flight()
        self.allocator.free(late)
        self.assertEqual(self.allocator.held_pages.num_pages, 0)

        # A forward launched after the sync is running again.
        self._launch()
        self.allocator.free(self.allocator.alloc(PAGE))
        self.assertEqual(self.allocator.held_pages.num_pages, 1)

    def test_frees_before_a_formed_batch_launches_wait_for_it(self):
        """With overlap off for a batch, the previous result is processed after
        the batch formed but before it launches; a request it finishes is
        still in the batch, which writes the request's freed pages."""
        self._setup()
        busy = self.allocator.alloc(2 * PAGE)
        prev = self._launch()
        self.fence.on_batch_formed()
        self.allocator.free(busy[:PAGE])
        self.fence.on_forward_done(prev)
        # A sync before launch does not cover the formed batch's writes.
        self.assertIsNone(self._alloc_pages(3))
        self.assertEqual(self.log, ["copy_done", "device"])
        self.assertEqual(self.allocator.held_pages.num_pages, 1)

        nxt = SimpleNamespace(copy_done=None)
        self.fence.on_forward_launched(nxt)
        self.allocator.free(busy[PAGE:])
        self.fence.on_forward_done(nxt)
        self.assertEqual(self.allocator.held_pages.num_pages, 0)

    def test_blocking_backup_before_delayed_sampling_waits_for_writer(self):
        """While processing A, B has launched but hasn't recorded copy_done."""
        self._setup()
        pages = self._alloc_pages(2)
        first = self._launch()
        second = self._launch()
        second.delay_sample_func = Mock()
        self.allocator.free(pages)

        def issue():
            self.log.append("dma")
            return Mock()

        def sync_device():
            self.assertEqual(self.allocator.held_pages.num_pages, 2)
            self.log.append("device")

        with patch.object(self.fence, "_synchronize_device", sync_device):
            deferred_dma_read(self.fence, issue).synchronize()
        self.assertEqual(self.log, ["copy_done", "device", "dma"])
        self.assertEqual(self.allocator.held_pages.num_pages, 0)
        second.delay_sample_func.assert_not_called()
        self.fence.on_forward_done(first)
        second.delay_sample_func = None
        self.fence.on_forward_done(second)

    def test_after_in_flight_runs_once_the_forwards_formed_so_far_finish(self):
        """A DMA read registered while forward N runs must not run before N
        finishes, and reads registered later never overtake earlier ones."""
        self._setup()
        ran = []
        first = self._launch()
        self.fence.after_in_flight(lambda: ran.append("a"))
        second = self._launch()
        self.fence.after_in_flight(lambda: ran.append("b"))
        self.assertEqual(ran, [])
        self.fence.on_forward_done(first)
        self.assertEqual(ran, ["a"])
        self.fence.on_forward_done(second)
        self.assertEqual(ran, ["a", "b"])
        self.fence.after_in_flight(lambda: ran.append("c"))
        self.assertEqual(ran, ["a", "b", "c"])

    def test_backup_of_values_past_the_write_horizon_is_issued_at_once(self):
        """A backup whose nodes were last inserted or unlocked before the running
        forward's batch formed runs under that forward; a later stamp, or none,
        waits for it as before."""
        from sglang.srt.mem_cache.unified_cache.components.base import (
            get_and_increase_time_counter,
        )
        from sglang_tpu.kv_free_fence import deferred_dma_read

        self._setup()
        ran = []
        old_stamp = get_and_increase_time_counter()
        running = self._launch()
        new_stamp = get_and_increase_time_counter()
        self.assertTrue(self.fence.no_running_forward_writes(old_stamp))
        self.assertFalse(self.fence.no_running_forward_writes(new_stamp))
        self.assertFalse(self.fence.no_running_forward_writes(None))

        event = deferred_dma_read(
            self.fence, lambda: ran.append("old") or "issued", old_stamp
        )
        self.assertEqual(ran, ["old"])
        self.assertEqual(event, "issued")
        self.assertNotIn("device", self.log)

        deferred_dma_read(self.fence, lambda: ran.append("new"), new_stamp)
        deferred_dma_read(self.fence, lambda: ran.append("unknown"))
        self.assertEqual(ran, ["old"])
        self.fence.on_forward_done(running)
        self.assertEqual(ran, ["old", "new", "unknown"])
        self.assertEqual(self.fence.stats.dma_reads_past_write_horizon, 1)

    def _backup_of_leaf_under_ancestor(self):
        """A queued backup acked under leaf 2 that also copies the window slice of
        its ancestor 1, both stamped before any forward formed."""
        from sglang.srt.mem_cache.unified_cache.components.base import (
            get_and_increase_time_counter,
        )

        nodes = {
            1: SimpleNamespace(write_horizon=get_and_increase_time_counter()),
            2: SimpleNamespace(write_horizon=get_and_increase_time_counter()),
        }
        core = SimpleNamespace(node_by_id=nodes.__getitem__)
        cache = SimpleNamespace(
            ongoing_write_through={2: SimpleNamespace(publish_node_ids=[1, 2])}
        )
        return nodes, core, cache

    def test_backup_of_an_old_leaf_with_a_fresh_ancestor_slice_waits(self):
        """The backup names only the leaf, but it reads the ancestor's window slice
        too; an insert to a sibling branch after the batch formed stamps the
        ancestor alone, and the copy must wait for that forward."""
        from sglang.srt.mem_cache.unified_cache.components.base import (
            get_and_increase_time_counter,
        )
        from sglang_tpu.kv_free_fence import backup_write_horizon

        self._setup()
        nodes, core, cache = self._backup_of_leaf_under_ancestor()
        running = self._launch()
        nodes[1].write_horizon = get_and_increase_time_counter()
        self.assertTrue(self.fence.no_running_forward_writes(nodes[2].write_horizon))

        horizon = backup_write_horizon(core, cache, [2])
        self.assertEqual(horizon, nodes[1].write_horizon)
        ran = []
        deferred_dma_read(self.fence, lambda: ran.append("leaf"), horizon)
        self.assertEqual(ran, [])
        self.assertEqual(self.fence.stats.dma_reads_past_write_horizon, 0)
        self.fence.on_forward_done(running)
        self.assertEqual(ran, ["leaf"])

    def test_backup_of_an_old_leaf_with_old_ancestor_slices_is_issued_at_once(self):
        from sglang_tpu.kv_free_fence import backup_write_horizon

        self._setup()
        nodes, core, cache = self._backup_of_leaf_under_ancestor()
        self._launch()

        horizon = backup_write_horizon(core, cache, [2])
        self.assertEqual(horizon, nodes[2].write_horizon)
        ran = []
        deferred_dma_read(self.fence, lambda: ran.append("leaf"), horizon)
        self.assertEqual(ran, ["leaf"])
        self.assertEqual(self.fence.stats.dma_reads_past_write_horizon, 1)

    def test_backup_with_an_unknown_node_or_stamp_has_no_write_horizon(self):
        """No publish set, a node that left the tree, or a missing stamp: the
        backup waits for the in-flight forwards."""
        from sglang_tpu.kv_free_fence import backup_write_horizon

        self._setup()
        nodes, core, cache = self._backup_of_leaf_under_ancestor()
        self.assertIsNone(backup_write_horizon(core, cache, []))
        self.assertIsNone(backup_write_horizon(core, cache, [1]))
        self.assertIsNone(backup_write_horizon(core, SimpleNamespace(), [2]))
        cache.ongoing_write_through[2].publish_node_ids.append(3)
        self.assertIsNone(backup_write_horizon(core, cache, [2]))
        nodes[3] = SimpleNamespace(write_horizon=None)
        self.assertIsNone(backup_write_horizon(core, cache, [2]))
        nodes[3] = SimpleNamespace()
        self.assertIsNone(backup_write_horizon(core, cache, [2]))

    def test_backup_with_no_forward_running_is_issued_at_once(self):
        from sglang_tpu.kv_free_fence import deferred_dma_read

        self._setup()
        ran = []
        deferred_dma_read(self.fence, lambda: ran.append("idle"), 0.0)
        self.assertEqual(ran, ["idle"])

    def test_after_in_flight_waits_for_a_formed_batch_not_yet_launched(self):
        """With overlap off for a batch, the previous result is processed after
        the batch forms; a read registered then must wait for that batch."""
        self._setup()
        ran = []
        previous = self._launch()
        self.fence.on_batch_formed()
        self.fence.after_in_flight(lambda: ran.append("read"))
        self.fence.on_forward_done(previous)
        self.assertEqual(ran, [])
        current = SimpleNamespace(copy_done=None)
        self.fence.on_forward_launched(current)
        self.fence.on_forward_done(current)
        self.assertEqual(ran, ["read"])

    def test_install_covers_swa_sub_pools_and_rejects_other_allocators(self):
        full, swa = (
            TpuPagedTokenToKVPoolAllocator(
                size=4 * PAGE,
                page_size=PAGE,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
            for _ in range(2)
        )
        wrapper = SWATokenToKVPoolAllocator.__new__(SWATokenToKVPoolAllocator)
        wrapper.full_attn_allocator = full
        wrapper.swa_attn_allocator = swa
        fence = _install(wrapper, synchronize_device=lambda: None)
        self.assertIs(full.kv_free_fence, fence)
        self.assertIs(swa.kv_free_fence, fence)

        generic = PagedTokenToKVPoolAllocator(
            size=4 * PAGE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        with self.assertRaises(ValueError):
            _install(generic, synchronize_device=lambda: None)

    def test_get_kv_free_fence_returns_concrete_fence_or_rejects_foreign(self):
        from contextlib import nullcontext

        class _ForeignFence:
            def forward_write_target(self):
                return nullcontext()

            def freeing_values_written_before(self, write_horizon):
                return nullcontext()

        allocator = TpuPagedTokenToKVPoolAllocator(
            size=4 * PAGE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        self.assertIsNone(get_kv_free_fence(allocator))
        fence = _install(allocator, synchronize_device=lambda: None)
        self.assertIs(get_kv_free_fence(allocator), fence)
        allocator.kv_free_fence = _ForeignFence()
        with self.assertRaises(TypeError):
            get_kv_free_fence(allocator)

    def test_install_allows_only_spec_algorithms_whose_result_copy_follows_kv(self):
        """copy_done covers a KV write only if a copied tensor is computed after
        it; EAGLE's draft extend writes KV after every result tensor but topk,
        and DFLASH, DSPARK and NGRAM write KV after all of them."""
        allowed = [
            (SpeculativeAlgorithm.NONE, False),
            (SpeculativeAlgorithm.FROZEN_KV_MTP, False),
            (SpeculativeAlgorithm.UNO, False),
            (SpeculativeAlgorithm.EAGLE, True),
            (SpeculativeAlgorithm.EAGLE3, True),
            (SpeculativeAlgorithm.STANDALONE, True),
        ]
        rejected = [
            (SpeculativeAlgorithm.EAGLE, False),
            (SpeculativeAlgorithm.DFLASH, True),
            (SpeculativeAlgorithm.DSPARK, True),
            (SpeculativeAlgorithm.NGRAM, True),
            (CustomSpecAlgo("PLUGIN", factory=lambda server_args: None), True),
        ]
        for spec_algorithm, copies_draft_tail in allowed + rejected:
            with self.subTest(spec=spec_algorithm, copies_draft_tail=copies_draft_tail):
                allocator = TpuPagedTokenToKVPoolAllocator(
                    size=4 * PAGE,
                    page_size=PAGE,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=None,
                    need_sort=False,
                )
                install = functools.partial(
                    install_kv_free_fence,
                    allocator,
                    synchronize_device=lambda: None,
                    spec_algorithm=spec_algorithm,
                    copies_draft_tail=copies_draft_tail,
                )
                if (spec_algorithm, copies_draft_tail) in allowed:
                    install()
                else:
                    with self.assertRaises(ValueError):
                        install()


class _StopLoop(Exception):
    pass


class TestOverlapLoopWiring(CustomTestCase):
    """Each overlap loop must form the next batch before processing the last
    result, and release a result's held pages only once it is processed."""

    def _run(self, loop, *, disable_overlap: bool):
        """Run batches A, B, then none; processing A frees two pages that a
        request still in B writes."""
        log = []
        allocator = TpuPagedTokenToKVPoolAllocator(
            size=4 * PAGE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        finished = allocator.alloc(2 * PAGE)
        held_at_processing = []

        def process_result(batch, result):
            held_at_processing.append(allocator.held_pages.num_pages)
            if batch is batch_a:
                allocator.free(finished)

        batch_a, batch_b = Mock(reqs=[]), Mock(reqs=[])
        for batch in (batch_a, batch_b):
            batch.copy.return_value = batch
            batch.forward_mode.is_decode.return_value = True
        plans = [
            SimpleNamespace(running_batch=None, batch_to_run=b)
            for b in (batch_a, batch_b, None)
        ]
        scheduler = Mock(
            gracefully_exit=False,
            pause_state=SimpleNamespace(paused=False, may_launch=lambda: True),
            enable_unified_memory=False,
            is_generation=True,
            running_batch=None,
            last_batch=None,
            kv_free_fence=_install(allocator, synchronize_device=lambda: None),
            # Upstream's loop skips batch creation while input is deferred.
            _deferred_input_requests=[],
        )
        # ... and waits for the oldest result when continuous polling is on.
        scheduler._is_continuous_input_polling_enabled.return_value = False
        scheduler.ngram_embedding_manager.prepare_for_forward.side_effect = (
            lambda batch, **kwargs: batch
        )
        for name in (
            "get_next_batch_to_run",
            "get_next_disagg_prefill_batch_to_run",
            "get_next_disagg_decode_batch_to_run",
        ):
            getattr(scheduler, name).side_effect = list(plans)
        # disable_overlap: batch A's result is processed before B launches.
        scheduler.should_process_last_batch_early.side_effect = [
            False,
            disable_overlap,
            False,
        ]
        scheduler.run_batch.side_effect = lambda batch: SimpleNamespace(
            copy_done=_CopyDone(log)
        )
        scheduler.batch_result_processor.process_batch_result_decode.side_effect = (
            process_result
        )
        scheduler.process_batch_result = functools.partial(
            Scheduler.process_batch_result, scheduler
        )
        scheduler.launch_batch_sample_if_needed.side_effect = [None, None, _StopLoop]
        with self.assertRaises(_StopLoop):
            loop(scheduler)
        # Processed early, A's result frees its pages before B forms, so B
        # cannot write them and nothing is held; otherwise they wait for B.
        self.assertEqual(held_at_processing, [0, 0] if disable_overlap else [0, 2])
        self.assertEqual(allocator.held_pages.num_pages, 0)
        self.assertEqual(log, ["copy_done", "copy_done"])

    def test_pages_freed_by_a_result_wait_for_the_next_forward(self):
        loops = [
            (Scheduler.event_loop_overlap, False),
            (Scheduler.event_loop_overlap, True),
            (Scheduler.event_loop_overlap_disagg_prefill, False),
            (Scheduler.event_loop_overlap_disagg_decode, False),
            (Scheduler.event_loop_overlap_disagg_decode, True),
        ]
        for loop, disable_overlap in loops:
            with self.subTest(loop=loop.__name__, disable_overlap=disable_overlap):
                self._run(loop, disable_overlap=disable_overlap)


class TestRadixEvictionUnderFence(CustomTestCase):
    """Radix eviction frees skip the hold only for nodes no running forward can
    write: last inserted or unlocked before the oldest running batch formed."""

    def setUp(self):
        size = 16 * PAGE
        kv_pool = MHATokenToKVPool(
            size=size,
            page_size=PAGE,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        self.allocator = TpuPagedTokenToKVPoolAllocator(
            size=size,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        self.fence = _install(self.allocator, synchronize_device=lambda: None)
        self.cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=ReqToTokenPool(
                    size=4,
                    max_context_len=64,
                    device="cpu",
                    enable_memory_saver=False,
                ),
                token_to_kv_pool_allocator=self.allocator,
                page_size=PAGE,
                eviction_policy="lru",
                tree_slots=tree_slots_of((ComponentType.FULL,)),
                # The fence's release stamps live in the Python core, which a TPU
                # allocator always resolves to; this CPU one would pick Rust.
                tree_core_backend="python",
            )
        )

    def _insert(self, token_ids):
        self.cache.insert(
            InsertParams(
                key=RadixKey(array("q", token_ids)),
                value=self.allocator.alloc(len(token_ids)).to(torch.int64),
            )
        )

    def _launch(self):
        result = SimpleNamespace(copy_done=None)
        self.fence.on_batch_formed()
        self.fence.on_forward_launched(result)
        return result

    def _evict_all(self):
        self.cache.evict(EvictParams(num_tokens=self.cache.evictable_size()))
        self.assertEqual(self.cache.evictable_size(), 0)

    def test_selective_backup_waits_for_shared_prefix_writer(self):
        # B's first hit queues nothing. A's second hit starts the backup.
        self._shared_prefix_backup(threshold=2, b_pages=1)

    def test_write_through_retry_waits_for_shared_prefix_writer(self):
        # Only one host page fits. B's two-page backup fails, then A's
        # overlapping one-page insert splits B's node and retries.
        self._shared_prefix_backup(threshold=1, b_pages=2)

    def _shared_prefix_backup(self, *, threshold, b_pages):
        cache = self.cache
        cache.tree_core.set_hicache_enabled()
        cache.write_through_threshold = threshold
        controller = TpuDMAHybridCacheController.__new__(TpuDMAHybridCacheController)
        cache.cache_controller = controller
        controller.kv_free_fence = self.fence
        controller.write_queue = []
        controller.ack_write_queue = []
        controller.mem_pool_host = SimpleNamespace(
            anchor_entry=SimpleNamespace(
                name="KV", host_pool=SimpleNamespace(shared_allocation_domain=None)
            ),
            available_size=lambda: PAGE,
        )
        controller.allocate_host_transfers = Mock(
            return_value=(torch.arange(PAGE), None)
        )
        controller._transfer_num_bytes = Mock(return_value=PAGE)
        cache._build_backup_sidecar = Mock(return_value=[])
        controller._issue_pool_dmas = Mock(return_value=[Mock()])

        def checkpoint(slots):
            cache.insert(
                InsertParams(key=RadixKey(array("q", range(len(slots)))), value=slots)
            )
            cache.flush_pending_backups()

        # PP2 depth 1. Both requests allocated before either checkpoint.
        slots_a = self.allocator.alloc(PAGE).long()
        _launch_polled(self.fence, done=True)
        slots_b = self.allocator.alloc(PAGE * b_pages).long()
        writer = _launch_polled(self.fence)
        self.fence.retire_completed()
        checkpoint(slots_b)
        self.assertEqual(controller.ack_write_queue, [])

        later = _launch_polled(self.fence)
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.pp_kv_free_fence = self.fence
        scheduler.tree_cache = cache
        scheduler.disaggregation_mode = DisaggregationMode.PREFILL
        scheduler.process_batch_result = lambda batch, result: checkpoint(slots_a)
        scheduler._pp_process_batch_result(
            SimpleNamespace(forward_mode=ForwardMode.EXTEND), object()
        )
        self.assertEqual(len(controller.ack_write_queue), 1)
        controller._issue_pool_dmas.assert_not_called()
        writer.done = later.done = True
        self.fence.retire_completed()
        controller._issue_pool_dmas.assert_called_once()
        op = controller._issue_pool_dmas.call_args.args[0]
        self.assertTrue(torch.equal(op.device_indices, slots_b[:PAGE]))

    def test_node_released_before_batch_formed_is_freed_at_once(self):
        self._insert(list(range(2 * PAGE)))
        self._launch()
        # Splitting after the batch formed keeps the stamp of the node it split.
        self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", list(range(PAGE)) + [99] * PAGE)))
        )
        self._evict_all()
        self.assertEqual(self.allocator.held_pages.num_pages, 0)
        self.assertEqual(self.fence.stats.pages_freed_past_write_horizon, 2)

    def test_node_inserted_or_unlocked_after_batch_formed_is_held(self):
        """A request in a running forward's batch can insert or unlock its
        pages once the batch formed, even before launch; evicting them early
        lets a load land under that forward's write."""
        self._insert(list(range(PAGE)))
        locked = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", list(range(PAGE)))))
        ).last_device_node
        receipt = self.cache.inc_lock_ref(locked)
        self.fence.on_batch_formed()
        self.cache.dec_lock_ref(locked, receipt.to_dec_params())
        first = SimpleNamespace(copy_done=None)
        self.fence.on_forward_launched(first)
        self._insert([100 + i for i in range(PAGE)])
        self._evict_all()
        self.assertEqual(self.allocator.held_pages.num_pages, 2)

        self.fence.on_forward_done(first)
        self.assertEqual(self.allocator.held_pages.num_pages, 0)

    def test_preserve_write_horizon_unlock_skips_hold_after_read_only_transfer(self):
        """Releasing a lock that only covered a read, after the request's forward
        finished, leaves write_horizon unchanged: evicting the path does not hold
        its pages behind a forward launched since."""
        from sglang.srt.mem_cache.base_prefix_cache import TreeLock
        from sglang.srt.mem_cache.common import _unlock_req

        self._insert(list(range(PAGE)))
        locked = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", list(range(PAGE)))))
        ).last_device_node
        receipt = self.cache.inc_lock_ref(locked).to_dec_params()
        # A later forward forms and launches while the transfer holds the lock on
        # a prefix written before it.
        first = self._launch()
        req = SimpleNamespace(lock=TreeLock(node=locked, receipt=receipt))
        _unlock_req(req, self.cache, preserve_write_horizon=True)
        self._evict_all()
        self.assertEqual(self.allocator.held_pages.num_pages, 0)
        self.assertEqual(self.fence.stats.pages_freed_past_write_horizon, 1)
        self.fence.on_forward_done(first)

    def test_unlock_without_preserve_stamps_and_holds(self):
        """The default release re-stamps: the same sequence holds the page."""
        from sglang.srt.mem_cache.base_prefix_cache import TreeLock
        from sglang.srt.mem_cache.common import _unlock_req

        self._insert(list(range(PAGE)))
        locked = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", list(range(PAGE)))))
        ).last_device_node
        receipt = self.cache.inc_lock_ref(locked).to_dec_params()
        first = self._launch()
        req = SimpleNamespace(lock=TreeLock(node=locked, receipt=receipt))
        _unlock_req(req, self.cache)
        self._evict_all()
        self.assertEqual(self.allocator.held_pages.num_pages, 1)
        self.fence.on_forward_done(first)
        self.assertEqual(self.allocator.held_pages.num_pages, 0)

    def test_every_tree_device_free_records_its_node_stamp(self):
        """A device value freed without recording its node's stamp is released
        early whenever its eviction also frees an older node's value."""
        stray = []
        for location, func in _srt_functions():
            for call in _attribute_calls(func):
                target = call.func.value
                if (
                    call.func.attr == "evict_component"
                    and func.name != "_evict_component_and_detach_lru"
                ) or (
                    call.func.attr in ("append", "extend")
                    and isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "device_frees"
                    and func.name != "evict_component"
                ):
                    stray.append(f"{location}:{call.lineno}")
        self.assertEqual(stray, [])

    def test_every_device_lock_release_stamps_its_node(self):
        """A lock release must stamp before it can evict; a stale stamp frees
        pages the releasing request's in-flight forward still writes."""
        releases = {
            "release_component_lock",
            "release_window_lock",
            "_release_components",
        }
        exempt = (
            # The shared helper; its callers stamp.
            "_release_components",
            # Host locks keep host values, which no forward writes.
            "dec_host_lock_ref",
        )
        stray = []
        for location, func in _srt_functions():
            if func.name in exempt:
                continue
            lines = {}
            for call in _attribute_calls(func):
                lines.setdefault(call.func.attr, []).append(call.lineno)
            release_lines = [n for name in releases for n in lines.get(name, ())]
            stamp_lines = lines.get("_stamp_write_horizon", [])
            if release_lines and min(stamp_lines, default=float("inf")) > min(
                release_lines
            ):
                stray.append(f"{location}:{func.name}")
        self.assertEqual(stray, [])


@functools.cache
def _srt_functions() -> List[Tuple[Path, ast.FunctionDef | ast.AsyncFunctionDef]]:
    """(path, function) for every function under sglang/srt."""
    srt = Path(sglang.__file__).parent / "srt"
    functions = []
    for path in srt.rglob("*.py"):
        # The Rust core reports no write horizon, so all its frees are held.
        if "rust_tree_core" in path.parts:
            continue
        with warnings.catch_warnings():
            # Some modules carry invalid escapes in non-raw strings.
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(path.read_text())
        functions.extend(
            (path.relative_to(srt), func)
            for func in ast.walk(tree)
            if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
    return functions


def _attribute_calls(func: ast.FunctionDef | ast.AsyncFunctionDef) -> List[ast.Call]:
    return [
        node
        for node in ast.walk(func)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]


class _LaunchEvent:
    """A launch event that only reports completion; blocking on it fails."""

    def __init__(self, done=False):
        self.done = done

    def query(self):
        return self.done

    def synchronize(self):
        raise AssertionError("the scheduler blocked on a launch event")


def _no_device_sync():
    raise AssertionError("the scheduler synchronized the device")


def _launch_polled(fence, done=False):
    forward = SimpleNamespace(copy_done=_LaunchEvent(done))
    fence.on_batch_formed()
    fence.on_forward_launched(forward)
    return forward.copy_done


class TestRetireCompleted(CustomTestCase):
    def test_reads_wait_for_the_forwards_formed_before_them(self):
        fence = KVFreeFence(synchronize_device=_no_device_sync)
        ran = []
        first = _launch_polled(fence)
        fence.after_in_flight(lambda: ran.append("a"))
        second = _launch_polled(fence)
        fence.after_in_flight(lambda: ran.append("b"))

        fence.retire_completed()
        self.assertEqual(ran, [])
        first.done = True
        fence.retire_completed()
        self.assertEqual(ran, ["a"])
        second.done = True
        fence.retire_completed()
        self.assertEqual(ran, ["a", "b"])

    def test_a_later_forward_finishing_first_releases_nothing(self):
        fence = KVFreeFence(synchronize_device=_no_device_sync)
        ran = []
        first = _launch_polled(fence)
        second = _launch_polled(fence)
        fence.after_in_flight(lambda: ran.append("read"))

        second.done = True
        fence.retire_completed()
        self.assertEqual(ran, [])
        first.done = True
        fence.retire_completed()
        self.assertEqual(ran, ["read"])


class TestPPLoopWiring(CustomTestCase):
    def test_backup_of_a_running_chunk_waits_for_its_launch_event(self):
        """A PP stage forms chunk 2 right after launching chunk 1; the backup
        of chunk 1 queued while forming chunk 2 must wait for chunk 1's
        forward, and is issued by polling, never by blocking."""
        fence = KVFreeFence(synchronize_device=_no_device_sync)
        chunk_1_launch = Mock(query=Mock(side_effect=[False, True]))
        chunk_1_launch.synchronize.side_effect = AssertionError("blocked")
        launch_events = [chunk_1_launch, _LaunchEvent()]
        plans = ["chunk 1", "chunk 2", None]
        issued = []
        issued_at_intake = []

        def form_batch(**kwargs):
            batch = plans.pop(0)
            if batch == "chunk 2":
                deferred_dma_read(fence, lambda: issued.append("chunk 1 backup"))
                self.assertEqual(issued, [])
                self.assertEqual(
                    (fence.stats.dma_reads_deferred, fence.stats.dma_reads_immediate),
                    (1, 0),
                )
            return SimpleNamespace(running_batch=None, batch_to_run=batch)

        def intake(**_):
            issued_at_intake.append(list(issued))
            if len(issued_at_intake) > 3:
                raise _StopLoop
            return []

        def init_loop_state():
            scheduler.pp_loop_size = 2
            scheduler.mbs = [None, None]
            scheduler.last_mbs = [None, None]
            scheduler.running_mbs = [None, None]
            scheduler.mb_metadata = [None, None]
            scheduler.last_rank_comm_queue = deque()
            scheduler.launch_event = None

        scheduler = Scheduler.__new__(Scheduler)
        Scheduler.init_pause_state(scheduler)
        scheduler._war_barrier_enabled = False
        scheduler.invariant_checker = Mock()
        scheduler.pp_kv_free_fence = fence
        scheduler.pp_group = SimpleNamespace(is_last_rank=True)
        scheduler.init_pp_loop_state = init_loop_state
        scheduler.ingest_requests = intake
        scheduler.get_next_batch_to_run = form_batch
        scheduler._pp_launch_batch = lambda *args: (object(), launch_events.pop(0))
        scheduler._pp_commit_send_output_work_and_preprocess_output_tensors = Mock(
            return_value=(None, None, Mock())
        )
        for name in (
            "_pp_begin_iteration",
            "_pp_recv_proxy",
            "_pp_commit_proxy_send_work",
            "_pp_process_batch_result",
            "_pp_send_proxy",
            "on_idle",
            "increment_scheduler_iterations",
        ):
            setattr(scheduler, name, Mock())

        with get_parallel().override(pp_size=2, pp_async_batch_depth=0):
            with self.assertRaises(_StopLoop):
                Scheduler.event_loop_pp(scheduler)
        # Chunk 1 is still running at the second intake; the poll ahead of
        # the third issues its backup.
        self.assertEqual(
            issued_at_intake, [[], [], ["chunk 1 backup"], ["chunk 1 backup"]]
        )

    def test_pd_prefill_backup_of_a_running_chunk_waits_for_its_launch_event(self):
        """The PD prefill PP loop checkpoints the chunk this stage launched one
        iteration earlier before forming the next; that chunk's HiCache backup
        must wait for its forward, and is issued by polling, never by blocking."""
        fence = KVFreeFence(synchronize_device=_no_device_sync)
        chunk_1_launch = Mock(query=Mock(side_effect=[False, True]))
        chunk_1_launch.synchronize.side_effect = AssertionError("blocked")
        launch_events = [chunk_1_launch, _LaunchEvent()]
        plans = ["chunk 1", "chunk 2", None]
        issued = []
        issued_at_checkpoint = []

        def checkpoint_chunk(**kwargs):
            issued_at_checkpoint.append(list(issued))
            if len(issued_at_checkpoint) == 2:
                deferred_dma_read(fence, lambda: issued.append("chunk 1 backup"))
                self.assertEqual(issued, [])
            if len(issued_at_checkpoint) > 3:
                raise _StopLoop

        def form_batch(running_batch):
            return SimpleNamespace(
                batch_to_run=plans.pop(0),
                running_batch=SimpleNamespace(batch_is_full=False),
            )

        def init_loop_state():
            scheduler.pp_loop_size = 2
            scheduler.mbs = [None, None]
            scheduler.last_mbs = [None, None]
            scheduler.running_mbs = [None, None]
            scheduler.mb_metadata = [None, None]
            scheduler.last_rank_comm_queue = deque()
            scheduler.launch_event = None
            scheduler.send_req_work = []

        scheduler = Scheduler.__new__(Scheduler)
        scheduler.pp_kv_free_fence = fence
        Scheduler.init_pause_state(scheduler)
        scheduler._war_barrier_enabled = False
        scheduler.invariant_checker = Mock()
        scheduler.pp_group = SimpleNamespace(is_last_rank=True)
        scheduler.enable_staging = False
        scheduler.disagg_prefill_inflight_queue = []
        scheduler.init_pp_loop_state = init_loop_state
        scheduler.process_prefill_chunk = checkpoint_chunk
        scheduler.get_new_batch_prefill = form_batch
        scheduler.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda batch: batch
        )
        scheduler._pp_launch_batch = lambda *args: (object(), launch_events.pop(0))
        scheduler._pp_commit_send_output_work_and_preprocess_output_tensors = Mock(
            return_value=(None, None, Mock())
        )
        scheduler._pp_pd_send_control = Mock(return_value=None)
        scheduler._pp_pd_consensus_turn = Mock(return_value=False)
        scheduler._pp_pd_get_bootstrapped_ids = Mock(return_value=None)
        scheduler._pp_pd_get_prefill_transferred_ids = Mock(return_value=None)
        scheduler.ingest_requests = Mock(return_value=[])
        for name in (
            "_pp_pd_begin_control_step",
            "process_pending_chunked_abort",
            "_pp_commit_comm_work",
            "_process_hicache_events",
            "_pp_begin_iteration",
            "_pp_recv_proxy",
            "_pp_commit_proxy_send_work",
            "_pp_pd_stage_ready",
            "_pp_process_batch_result",
            "_pp_send_proxy",
            "_pp_process_freeze_gc",
            "process_bootstrapped_queue",
            "on_idle",
            "increment_scheduler_iterations",
        ):
            setattr(scheduler, name, Mock())

        with get_parallel().override(pp_size=2, pp_async_batch_depth=0):
            with self.assertRaises(_StopLoop):
                Scheduler.event_loop_pp_disagg_prefill(scheduler)
        # Chunk 1 is still running at the second checkpoint; the poll ahead of
        # the third issues its backup.
        self.assertEqual(
            issued_at_checkpoint, [[], [], ["chunk 1 backup"], ["chunk 1 backup"]]
        )


class TestPPFenceGate(CustomTestCase):
    """The PP fence is installed only on TPU, under PP, in the loops that drive
    it, with a TPU DMA HiCache backend; every other server keeps none."""

    def _scheduler(self, *, device="tpu", mode="prefill"):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.scheduler_extension = (
            TpuSchedulerExtension() if device == "tpu" else SchedulerExtension()
        )
        scheduler.enable_overlap = False
        scheduler.enable_hierarchical_cache = True
        scheduler.disaggregation_mode = DisaggregationMode(mode)
        return scheduler

    @staticmethod
    def _hicache_io_backend(name):
        return patch(
            "sglang_tpu.scheduler_extension.get_memory",
            return_value=SimpleNamespace(hicache_io_backend=name),
        )

    def test_gate(self):
        def needs(pp_size=2, dma=True, **kwargs):
            with (
                get_parallel().override(pp_size=pp_size),
                self._hicache_io_backend("raiden" if dma else "kernel"),
            ):
                scheduler = self._scheduler(**kwargs)
                inputs = dict(
                    forward_may_outlive_scheduling=(
                        scheduler._forward_may_outlive_scheduling()
                    ),
                    disaggregation_mode=scheduler.disaggregation_mode,
                    enable_hierarchical_cache=scheduler.enable_hierarchical_cache,
                )
                ext = scheduler.scheduler_extension
                if isinstance(ext, TpuSchedulerExtension):
                    return ext._needs_kv_free_fence(**inputs)
                # Other platforms' extensions never build the fence.
                fence = ext.create_kv_free_fence(
                    allocator=None,
                    device_module=None,
                    spec_algorithm=None,
                    tree_cache=None,
                    **inputs,
                )
                return fence is not None

        self.assertTrue(needs(mode="prefill"))
        self.assertTrue(needs(mode="null"))
        self.assertFalse(needs(mode="decode"))
        self.assertFalse(needs(pp_size=1))
        self.assertFalse(needs(device="cuda"))
        self.assertFalse(needs(dma=False))

    def _init(
        self,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        allocator_cls=None,
        mode="prefill",
    ):
        size = 8 * PAGE
        kv_pool = MHATokenToKVPool(
            size=size,
            page_size=PAGE,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = (allocator_cls or TpuPagedTokenToKVPoolAllocator)(
            size=size,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        scheduler = self._scheduler(mode=mode)
        scheduler.token_to_kv_pool_allocator = allocator
        scheduler.spec_algorithm = spec_algorithm
        scheduler.device_module = SimpleNamespace(synchronize=_no_device_sync)
        scheduler.tree_cache = SimpleNamespace(cache_controller=None)
        with self._hicache_io_backend("raiden"), get_parallel().override(pp_size=2):
            scheduler.maybe_init_kv_free_fence()
        return scheduler, allocator

    def test_pp_fence_holds_pages_freed_under_a_running_chunk(self):
        """A PP chunk checkpoint frees slots its running forward still uses (SWA
        out of window, deduplicated pages); a HiCache load must not land in
        them until that forward retires."""
        scheduler, allocator = self._init()
        fence = scheduler.pp_kv_free_fence
        self.assertIsNotNone(fence)
        self.assertIsNone(scheduler.kv_free_fence)
        self.assertIs(allocator.kv_free_fence, fence)

        pages = allocator.alloc(allocator.size)
        launch = _launch_polled(fence)
        allocator.free(pages[:PAGE])
        self.assertEqual(allocator.held_pages.num_pages, 1)
        fence.retire_completed()
        self.assertEqual(allocator.held_pages.num_pages, 1)
        launch.done = True
        fence.retire_completed()
        self.assertEqual(allocator.held_pages.num_pages, 0)

    def test_pp_fence_spec_check_by_loop(self):
        """A PD prefill PP stage retires on a launch event after the whole
        forward, draft writes included, so a speculative PD prefill is fenced.
        The unified PP loop commits speculative KV after that event while
        processing results, so it refuses speculative decoding."""
        spec = CustomSpecAlgo("PLUGIN", factory=lambda args: None)
        scheduler, _ = self._init(spec_algorithm=spec)
        self.assertIsNotNone(scheduler.pp_kv_free_fence)
        with self.assertRaisesRegex(ValueError, "Disable hierarchical cache"):
            self._init(spec_algorithm=spec, mode="null")

    def test_pp_fence_refuses_pools_it_cannot_hold(self):
        with self.assertRaisesRegex(ValueError, "Disable hierarchical cache"):
            self._init(allocator_cls=PagedTokenToKVPoolAllocator)

    def test_deferred_dma_synchronize_waits_only_for_target_seq(self):
        """Synchronizing a deferred backup registered at seq 1 waits on seq 1's
        launch event without draining seq 2 via a full device sync."""
        fence = KVFreeFence(synchronize_device=_no_device_sync)
        ev1 = _LaunchEvent()
        ev2 = _LaunchEvent()

        def complete_writer():
            ev1.done = True

        ev1.synchronize = Mock(side_effect=complete_writer)
        ev2.synchronize = Mock(side_effect=AssertionError("drained newer forward"))

        fence.on_batch_formed()
        fence.on_forward_launched(SimpleNamespace(copy_done=ev1))
        issued = []
        dma_done = Mock(query=Mock(return_value=True), synchronize=Mock())

        def issue():
            self.assertTrue(ev1.done)
            issued.append("seq1")
            return dma_done

        deferred = deferred_dma_read(fence, issue)
        # Launch a newer micro-batch after registering the seq-1 backup.
        fence.on_batch_formed()
        fence.on_forward_launched(SimpleNamespace(copy_done=ev2))

        self.assertEqual(issued, [])
        deferred.synchronize()
        self.assertEqual(issued, ["seq1"])
        ev1.synchronize.assert_called_once()
        ev2.synchronize.assert_not_called()
        dma_done.synchronize.assert_called_once()
        self.assertEqual(len(fence._in_flight), 1)

    def test_deferred_backup_without_launch_event_falls_back_to_sync(self):
        device_sync = Mock()
        fence = KVFreeFence(synchronize_device=device_sync)
        fence.on_batch_formed()
        fence.on_forward_launched(SimpleNamespace(copy_done=None))
        dma = Mock()
        deferred_dma_read(fence, dma).synchronize()
        device_sync.assert_called_once()
        dma.return_value.synchronize.assert_called_once()


class TestTpuImportOrder(CustomTestCase):
    def test_tpu_allocator_import_stays_clear_of_the_unified_cache(self):
        # The TPU allocator imports the fence at module level; neither may import
        # the unified cache components, which reach back into the allocators.
        script = textwrap.dedent("""
            import sys
            import sglang_tpu.allocator_tpu
            assert "sglang_tpu.kv_free_fence" in sys.modules
            unified = [m for m in sys.modules if m.startswith("sglang.srt.mem_cache.unified")]
            assert not unified, unified
            """)
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=Path(sglang.__file__).parents[1],
        )
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
