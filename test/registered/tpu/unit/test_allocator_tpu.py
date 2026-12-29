"""Unit tests for :class:`TpuPagedTokenToKVPoolAllocator`."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=15, suite="stage-a-test-tpu-unit", chips=1)

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.decode import alloc_for_decode_prealloc
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.kv_free_fence import install_kv_free_fence


def _make_allocator(
    size: int = 32, page_size: int = 4, *, device: str = "cpu", need_sort: bool = False
):
    """Build an allocator. ``size`` must be a multiple of ``page_size``.
    ``kvcache=None`` is fine — the base class only stores the reference and
    never calls into it from the allocator path. ``device`` defaults to CPU
    (host-only logic); the hardware-gated tests pass ``device="tpu"``."""
    from sglang_tpu.allocator_tpu import (
        TpuPagedTokenToKVPoolAllocator,
    )

    return TpuPagedTokenToKVPoolAllocator(
        size=size,
        page_size=page_size,
        dtype=torch.bfloat16,
        device=device,
        kvcache=None,
        need_sort=need_sort,
    )


def _detect_tpu() -> bool:
    """True only when torch_tpu is installed AND a ``tpu`` device is usable.
    The ``import torch_tpu`` (which registers the PrivateUse1 backend and
    initialises PJRT) is gated behind ``find_spec`` so CPU-only machines incur
    no side effects at collection time."""
    import importlib.util

    if importlib.util.find_spec("torch_tpu") is None:
        return False
    try:
        import torch_tpu  # noqa: F401

        torch.zeros(1, dtype=torch.int32).to("tpu")
        return True
    except Exception:
        return False


_TPU_AVAILABLE = _detect_tpu()


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _expected_new_pages(prefix_lens, seq_lens, page_size: int) -> int:
    """Pages an extend should consume = sum of per-request page deltas."""
    return sum(
        _ceil_div(int(s), page_size) - _ceil_div(int(p), page_size)
        for p, s in zip(prefix_lens, seq_lens)
    )


class TestAllocatorPoolLifecycle(CustomTestCase):
    """Pool initialisation, accounting, and clear()."""

    def test_pool_starts_full_with_slot_zero_reserved(self):
        a = _make_allocator(size=32, page_size=4)
        # num_pages = 8; slot 0 reserved for the dummy-padding page;
        # so 8 usable pages with IDs 1..8.
        self.assertEqual(a.num_pages, 8)
        self.assertEqual(len(a.free_pages), 8)
        self.assertEqual(int(a.free_pages.min()), 1)
        self.assertEqual(int(a.free_pages.max()), 8)
        # available_size reports usable tokens, not pages.
        self.assertEqual(a.available_size(), 8 * 4)

    def test_index_dtype_matches_allocations(self):
        # dLLM FDFO KV reuse relies on this to type reused slot indices.
        a = _make_allocator(size=32, page_size=4)
        self.assertEqual(a.index_dtype, torch.int32)
        self.assertEqual(a.alloc(8).dtype, a.index_dtype)

    def test_clear_restores_full_pool(self):
        a = _make_allocator(size=32, page_size=4)
        # Drain a couple of pages, then clear() must restore IDs 1..8.
        out = a.alloc(8)  # 2 pages worth of tokens
        self.assertIsNotNone(out)
        self.assertEqual(len(a.free_pages), 6)
        a.clear()
        self.assertEqual(len(a.free_pages), 8)
        self.assertEqual(int(a.free_pages.min()), 1)


class TestAllocDecode(CustomTestCase):
    """``alloc_decode`` is the hot path the rewrite optimises. Output
    indices follow the device formula::

        need_new_pages[i] == 0  ->  out_indices[i] = last_loc[i] + 1
        need_new_pages[i] == 1  ->  out_indices[i] = new_page_id * page_size
    """

    def test_no_new_pages_continues_current_page(self):
        a = _make_allocator(size=32, page_size=4)
        # Two requests, both mid-page (seq_lens % 4 != 1). The allocator
        # should NOT consume any free pages — out_indices = last_loc + 1.
        seq_lens = torch.tensor([3, 7], dtype=torch.int32)
        last_loc = torch.tensor([5, 11], dtype=torch.int32)
        free_before = len(a.free_pages)

        out = a.alloc_decode(seq_lens, seq_lens.clone(), last_loc)

        self.assertTrue(torch.equal(out, torch.tensor([6, 12], dtype=torch.int32)))
        self.assertEqual(len(a.free_pages), free_before)

    def test_all_new_pages_assigns_fresh_page_per_req(self):
        a = _make_allocator(size=32, page_size=4)
        # Both reqs at a page boundary (seq_lens % 4 == 1).
        seq_lens = torch.tensor([5, 9], dtype=torch.int32)
        # Both cross a boundary -> last_loc lands on a full page's last slot
        # (15, 23); unused once a fresh page is assigned, but kept valid/in-range.
        last_loc = torch.tensor([15, 23], dtype=torch.int32)
        first_three_free = list(map(int, a.free_pages[:3]))

        out = a.alloc_decode(seq_lens, seq_lens.clone(), last_loc)

        # Each req gets the NEXT distinct page (in order). Pool was
        # [1, 2, 3, ...] so req 0 -> page 1, req 1 -> page 2.
        expected = torch.tensor(
            [first_three_free[0] * 4, first_three_free[1] * 4],
            dtype=torch.int32,
        )
        self.assertTrue(torch.equal(out, expected))
        # Consumed exactly two pages; rest stay.
        self.assertEqual(len(a.free_pages), 8 - 2)
        self.assertEqual(int(a.free_pages[0]), first_three_free[2])

    def test_mixed_decode_some_cross_boundary(self):
        a = _make_allocator(size=32, page_size=4)
        # Req 0 continues mid-page; req 1 crosses into a fresh page. Both
        # last_loc values are valid in-range slots consistent with the decode
        # invariant ((last_loc + 2) % 4 == seq_len % 4): req 0 at slot 9
        # (mid page 2), req 1 at slot 15 (its prior page is full, so the next
        # token needs a new page — though last_loc is then unused on that lane).
        seq_lens = torch.tensor([3, 5], dtype=torch.int32)
        last_loc = torch.tensor([9, 15], dtype=torch.int32)
        first_free = int(a.free_pages[0])

        out = a.alloc_decode(seq_lens, seq_lens.clone(), last_loc)

        self.assertEqual(int(out[0]), 10)  # last_loc[0] + 1, no new page
        self.assertEqual(int(out[1]), first_free * 4)  # new page * page_size
        # Exactly one page consumed.
        self.assertEqual(len(a.free_pages), 7)

    def test_returns_none_when_pool_exhausted(self):
        a = _make_allocator(size=8, page_size=4)  # only 2 usable pages
        # Drain both. last_loc=7 is the last slot of page 1 (valid for size=8).
        a.alloc_decode(
            torch.tensor([5, 5], dtype=torch.int32),
            torch.tensor([5, 5], dtype=torch.int32),
            torch.tensor([7, 7], dtype=torch.int32),
        )
        # Now ask for one more page — should return None, not crash.
        out = a.alloc_decode(
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([7], dtype=torch.int32),
        )
        self.assertIsNone(out)

    def test_decode_single_request_continue(self):
        a = _make_allocator(size=32, page_size=4)
        # bs=1, mid-page (6 % 4 == 2): no page consumed, out = last_loc + 1.
        out = a.alloc_decode(
            torch.tensor([6], dtype=torch.int32),
            torch.tensor([6], dtype=torch.int32),
            torch.tensor([10], dtype=torch.int32),
        )
        self.assertEqual(out.shape, (1,))
        self.assertEqual(int(out[0]), 11)
        self.assertEqual(len(a.free_pages), 8)

    def test_decode_single_request_new_page(self):
        a = _make_allocator(size=32, page_size=4)
        first_free = int(a.free_pages[0])
        # bs=1, at boundary (5 % 4 == 1): one fresh page. last_loc=15 is a
        # full page's last slot (valid/in-range); unused once a page is assigned.
        out = a.alloc_decode(
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([15], dtype=torch.int32),
        )
        self.assertEqual(out.shape, (1,))
        self.assertEqual(int(out[0]), first_free * 4)
        self.assertEqual(len(a.free_pages), 7)

    def test_decode_large_batch_all_continue(self):
        a = _make_allocator(size=64, page_size=4)
        bs = 8
        # No seq_len hits a page boundary (none % 4 == 1) -> all continue.
        seq_lens = torch.tensor([2, 3, 4, 6, 7, 8, 10, 11], dtype=torch.int32)
        last_loc = torch.arange(1, bs + 1, dtype=torch.int32)
        free_before = len(a.free_pages)

        out = a.alloc_decode(seq_lens, seq_lens.clone(), last_loc)

        self.assertEqual(out.shape, (bs,))
        self.assertTrue(torch.equal(out, last_loc + 1))
        self.assertEqual(len(a.free_pages), free_before)  # no pages consumed

    def test_decode_large_batch_mixed_assigns_pages_in_order(self):
        a = _make_allocator(size=64, page_size=4)
        # bs=6, pattern: continue, new, continue, new, continue, new.
        # last_loc values are valid in-range slots satisfying the decode
        # invariant ((last_loc + 2) % 4 == seq_len % 4); the "new" lanes sit
        # on a full page's last slot.
        seq_lens = torch.tensor([3, 5, 7, 9, 4, 13], dtype=torch.int32)
        last_loc = torch.tensor([21, 15, 29, 23, 38, 31], dtype=torch.int32)
        f = list(map(int, a.free_pages[:3]))  # first three free page IDs

        out = a.alloc_decode(seq_lens, seq_lens.clone(), last_loc)

        # Continues take last_loc+1; new pages take free pages in order.
        expected = torch.tensor(
            [22, f[0] * 4, 30, f[1] * 4, 39, f[2] * 4], dtype=torch.int32
        )
        self.assertTrue(torch.equal(out, expected))
        self.assertEqual(len(a.free_pages), 16 - 3)

    def test_decode_nondefault_page_size_eight(self):
        a = _make_allocator(size=64, page_size=8)
        first_free = int(a.free_pages[0])
        # req0 continues (8 % 8 == 0), req1 crosses a boundary (9 % 8 == 1).
        # last_loc are valid in-range slots; req1 sits on a full page's end.
        seq_lens = torch.tensor([8, 9], dtype=torch.int32)
        last_loc = torch.tensor([15, 23], dtype=torch.int32)

        out = a.alloc_decode(seq_lens, seq_lens.clone(), last_loc)

        self.assertTrue(
            torch.equal(out, torch.tensor([16, first_free * 8], dtype=torch.int32))
        )
        self.assertEqual(len(a.free_pages), 8 - 1)

    def test_decode_varied_batch_sizes_preserve_invariants(self):
        # Sweep batch sizes / boundary patterns; assert the invariants that
        # hold for ANY valid decode step. last_loc values are distinct,
        # in-range slots (100 + i) chosen high enough that "continue" outputs
        # never collide with the freshly-assigned low pages.
        configs = [
            (4, [5]),
            (4, [4, 6]),
            (4, [5, 9, 13]),
            (4, [3, 5, 7, 9, 4, 13, 8, 17]),
            (8, [8, 9, 16, 17]),
        ]
        for page_size, seq in configs:
            with self.subTest(page_size=page_size, seq=seq):
                a = _make_allocator(size=256, page_size=page_size)
                bs = len(seq)
                seq_t = torch.tensor(seq, dtype=torch.int32)
                last_loc = torch.tensor([100 + i for i in range(bs)], dtype=torch.int32)
                expected_pages = sum(1 for s in seq if s % page_size == 1)
                free_before = len(a.free_pages)

                out = a.alloc_decode(seq_t, seq_t.clone(), last_loc)

                self.assertIsNotNone(out)
                self.assertEqual(out.shape, (bs,))
                self.assertEqual(out.dtype, torch.int32)
                self.assertEqual(len(a.free_pages), free_before - expected_pages)
                # Each request either continues (last_loc+1) or lands on a
                # fresh, page-aligned slot.
                for i, s in enumerate(seq):
                    if s % page_size == 1:
                        self.assertEqual(int(out[i]) % page_size, 0)
                    else:
                        self.assertEqual(int(out[i]), 100 + i + 1)


class TestFreeRoundTrip(CustomTestCase):
    """``free`` accepts a device tensor of token indices and returns
    the corresponding page IDs to the pool."""

    def test_free_returns_pages_to_pool(self):
        a = _make_allocator(size=32, page_size=4)
        # Use alloc() to drain two pages (8 contiguous tokens).
        out = a.alloc(8)
        self.assertIsNotNone(out)
        self.assertEqual(len(a.free_pages), 6)

        # Free those 8 tokens; the two pages they came from should
        # re-enter the pool.
        a.free(out)
        self.assertEqual(len(a.free_pages), 8)

    def test_free_dedupes_same_page(self):
        a = _make_allocator(size=32, page_size=4)
        a.alloc(4)  # hands out page 1
        # All tokens belong to page 1 — freeing them should return
        # exactly one page to the pool.
        tok = torch.tensor([4, 5, 6, 7], dtype=torch.int64)
        before = len(a.free_pages)
        a.free(tok)
        self.assertEqual(len(a.free_pages), before + 1)

    def test_free_int64_preserves_pool_dtype_for_decode(self):
        a = _make_allocator(size=32, page_size=4)
        allocated = a.alloc(4)

        a.free(allocated.to(torch.int64))

        self.assertEqual(a.free_pages.dtype, torch.int32)
        out = a.alloc_decode(
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([15], dtype=torch.int32),
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.dtype, torch.int32)

    def test_free_segment_int64_preserves_pool_dtype_for_decode(self):
        # Radix-cache eviction frees int64 node values through free_segment.
        # When need_sort is enabled for P/D disaggregation, released pages pass
        # through staged_pages and merge_and_sort_free. An upcasted pool causes
        # mixed-dtype index_put rejections during boundary-crossing decode allocations.
        a = _make_allocator(size=32, page_size=4, need_sort=True)
        allocated = a.alloc(4)

        a.free_segment(allocated.to(torch.int64), start_pos=0)
        self.assertTrue(all(pages.dtype == torch.int32 for pages in a.staged_pages))
        a.merge_and_sort_free()

        self.assertEqual(a.free_pages.dtype, torch.int32)
        out = a.alloc_decode(
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([15], dtype=torch.int32),
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.dtype, torch.int32)

    def test_free_empty_is_noop(self):
        a = _make_allocator(size=32, page_size=4)
        before = len(a.free_pages)
        a.free(torch.empty(0, dtype=torch.int64))
        self.assertEqual(len(a.free_pages), before)


class TestAllocExtend(CustomTestCase):
    """``alloc_extend`` is the prefill / extend path. Less optimisation-
    critical than ``alloc_decode`` but still has to compute the right
    number of new pages from host tensors."""

    def test_extend_consumes_expected_pages(self):
        a = _make_allocator(size=32, page_size=4)
        # One request, prefix=0 tokens, target seq_lens=5 -> two pages
        # (one full + one partial); extend_num_tokens=5.
        prefix_lens = torch.tensor([0], dtype=torch.int32)
        seq_lens = torch.tensor([5], dtype=torch.int32)
        last_loc = torch.tensor([-1], dtype=torch.int32)

        out = a.alloc_extend(
            prefix_lens,
            prefix_lens.clone(),
            seq_lens,
            seq_lens.clone(),
            last_loc,
            extend_num_tokens=5,
        )
        # extend_num_tokens output slots.
        self.assertEqual(out.shape, (5,))
        # Two pages consumed (the formula in the kernel is roundup-based).
        self.assertEqual(len(a.free_pages), 8 - 2)

    def test_extend_fills_caller_owned_host_output(self):
        a = _make_allocator(size=32, page_size=4)
        prefix_lens = torch.tensor([0], dtype=torch.int32)
        seq_lens = torch.tensor([5], dtype=torch.int32)
        last_loc = torch.tensor([-1], dtype=torch.int32)
        host_out = torch.empty(5, dtype=torch.int32)

        out = a.alloc_extend(
            prefix_lens,
            prefix_lens.clone(),
            seq_lens,
            seq_lens.clone(),
            last_loc,
            extend_num_tokens=5,
            out_indices_cpu=host_out,
        )

        self.assertTrue(torch.equal(host_out, out.cpu()))

    def test_extend_returns_none_when_pool_too_small(self):
        a = _make_allocator(size=8, page_size=4)  # 2 usable pages
        prefix_lens = torch.tensor([0], dtype=torch.int32)
        seq_lens = torch.tensor([100], dtype=torch.int32)  # >> 2 pages
        last_loc = torch.tensor([-1], dtype=torch.int32)
        out = a.alloc_extend(
            prefix_lens,
            prefix_lens.clone(),
            seq_lens,
            seq_lens.clone(),
            last_loc,
            extend_num_tokens=100,
        )
        self.assertIsNone(out)

    def test_extend_multiple_requests(self):
        a = _make_allocator(size=32, page_size=4)
        # bs=3, all from scratch (prefix=0): pages = 1 + 2 + 2 = 5.
        prefix_lens = torch.tensor([0, 0, 0], dtype=torch.int32)
        seq_lens = torch.tensor([4, 8, 5], dtype=torch.int32)
        last_loc = torch.tensor([-1, -1, -1], dtype=torch.int32)
        extend = int((seq_lens - prefix_lens).sum())  # 17
        pages = _expected_new_pages(prefix_lens, seq_lens, 4)  # 5
        free_before = len(a.free_pages)

        out = a.alloc_extend(
            prefix_lens,
            prefix_lens.clone(),
            seq_lens,
            seq_lens.clone(),
            last_loc,
            extend_num_tokens=extend,
        )
        self.assertEqual(out.shape, (extend,))
        self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(len(torch.unique(out)), extend)  # no slot reused
        self.assertGreaterEqual(int(out.min()), 0)
        self.assertLess(int(out.max()), 32)
        self.assertEqual(len(a.free_pages), free_before - pages)

    def test_extend_from_nonzero_prefix_continues_partial_page(self):
        a = _make_allocator(size=32, page_size=4)
        # prefix=2 (mid reserved page 0), extend to seq=6. last_loc=1 so the
        # partial page is filled first (slots 2,3), then one fresh page (4,5).
        prefix_lens = torch.tensor([2], dtype=torch.int32)
        seq_lens = torch.tensor([6], dtype=torch.int32)
        last_loc = torch.tensor([1], dtype=torch.int32)

        out = a.alloc_extend(
            prefix_lens,
            prefix_lens.clone(),
            seq_lens,
            seq_lens.clone(),
            last_loc,
            extend_num_tokens=4,
        )
        self.assertTrue(torch.equal(out, torch.tensor([2, 3, 4, 5], dtype=torch.int32)))
        self.assertEqual(len(a.free_pages), 8 - 1)

    def test_extend_page_aligned_prefix_exact_indices(self):
        a = _make_allocator(size=32, page_size=4)
        # prefix=0 -> no partial page; seq=8 -> exactly two fresh pages.
        prefix_lens = torch.tensor([0], dtype=torch.int32)
        seq_lens = torch.tensor([8], dtype=torch.int32)
        last_loc = torch.tensor([-1], dtype=torch.int32)

        out = a.alloc_extend(
            prefix_lens,
            prefix_lens.clone(),
            seq_lens,
            seq_lens.clone(),
            last_loc,
            extend_num_tokens=8,
        )
        self.assertTrue(
            torch.equal(
                out, torch.tensor([4, 5, 6, 7, 8, 9, 10, 11], dtype=torch.int32)
            )
        )
        self.assertEqual(len(a.free_pages), 8 - 2)

    def test_extend_nondefault_page_size_eight(self):
        a = _make_allocator(size=64, page_size=8)
        prefix_lens = torch.tensor([0], dtype=torch.int32)
        seq_lens = torch.tensor([8], dtype=torch.int32)
        last_loc = torch.tensor([-1], dtype=torch.int32)

        out = a.alloc_extend(
            prefix_lens,
            prefix_lens.clone(),
            seq_lens,
            seq_lens.clone(),
            last_loc,
            extend_num_tokens=8,
        )
        self.assertTrue(
            torch.equal(
                out,
                torch.tensor([8, 9, 10, 11, 12, 13, 14, 15], dtype=torch.int32),
            )
        )
        self.assertEqual(len(a.free_pages), 8 - 1)

    def test_extend_aligned_prefix_never_reads_device_last_loc(self):
        # A meta last_loc raises on .cpu(), so these pass only if an all-aligned
        # batch skips the last_loc D2H read and still picks the right pages.
        page_size = 8
        cases = [
            ([0], [5], list(range(8, 13))),
            (
                [0, 8, 16],
                [3, 12, 20],
                [8, 9, 10, 16, 17, 18, 19, 24, 25, 26, 27],
            ),
            ([], [], []),
        ]
        for prefix, seq, expected in cases:
            with self.subTest(prefix=prefix):
                a = _make_allocator(size=64, page_size=page_size)
                prefix_t = torch.tensor(prefix, dtype=torch.int32)
                seq_t = torch.tensor(seq, dtype=torch.int32)
                out = a.alloc_extend(
                    prefix_t,
                    prefix_t.clone(),
                    seq_t,
                    seq_t.clone(),
                    torch.empty(len(prefix), dtype=torch.int64, device="meta"),
                    extend_num_tokens=len(expected),
                )
                self.assertTrue(
                    torch.equal(out, torch.tensor(expected, dtype=torch.int32))
                )
                self.assertEqual(
                    len(a.free_pages),
                    8 - _expected_new_pages(prefix, seq, page_size),
                )

    def test_extend_unaligned_prefix_reads_last_loc(self):
        # Any partial page in the batch needs last_loc: a meta last_loc must
        # fail, and a host last_loc must continue each partial page in place.
        for prefix in ([4, 6], [0, 4]):
            with self.subTest(prefix=prefix):
                a = _make_allocator(size=64, page_size=8)
                prefix_t = torch.tensor(prefix, dtype=torch.int32)
                seq_t = torch.tensor([8, 8], dtype=torch.int32)
                with self.assertRaises(NotImplementedError):
                    a.alloc_extend(
                        prefix_t,
                        prefix_t.clone(),
                        seq_t,
                        seq_t.clone(),
                        torch.empty(2, dtype=torch.int64, device="meta"),
                        extend_num_tokens=int((seq_t - prefix_t).sum()),
                    )

        a = _make_allocator(size=64, page_size=8)
        prefix_t = torch.tensor([4, 6], dtype=torch.int32)
        seq_t = torch.tensor([8, 8], dtype=torch.int32)
        out = a.alloc_extend(
            prefix_t,
            prefix_t.clone(),
            seq_t,
            seq_t.clone(),
            torch.tensor([19, 29], dtype=torch.int64),
            extend_num_tokens=6,
        )
        self.assertTrue(
            torch.equal(out, torch.tensor([20, 21, 22, 23, 30, 31], dtype=torch.int32))
        )
        self.assertEqual(len(a.free_pages), 8)

    def test_extend_varied_inputs_preserve_invariants(self):
        # Sweep page sizes / lengths / batch sizes (all prefix=0 so each
        # request allocates only fresh pages — no cross-request overlap in
        # the shared reserved page). Assert invariants that hold for ANY
        # valid extend allocation.
        configs = [
            (4, [3]),
            (4, [9]),
            (4, [4, 5]),
            (4, [4, 8, 5]),
            (4, [4, 9, 6, 11, 7]),
            (8, [8, 20]),
            (2, [3, 5, 6]),
        ]
        for page_size, seq in configs:
            with self.subTest(page_size=page_size, seq=seq):
                a = _make_allocator(size=256, page_size=page_size)
                prefix_t = torch.zeros(len(seq), dtype=torch.int32)
                seq_t = torch.tensor(seq, dtype=torch.int32)
                last_loc = torch.full((len(seq),), -1, dtype=torch.int32)
                extend = int(seq_t.sum())
                pages = _expected_new_pages(prefix_t, seq_t, page_size)
                free_before = len(a.free_pages)

                out = a.alloc_extend(
                    prefix_t,
                    prefix_t.clone(),
                    seq_t,
                    seq_t.clone(),
                    last_loc,
                    extend_num_tokens=extend,
                )
                self.assertIsNotNone(out)
                self.assertEqual(out.shape, (extend,))
                self.assertEqual(out.dtype, torch.int32)
                self.assertEqual(len(torch.unique(out)), extend)  # unique slots
                self.assertGreaterEqual(int(out.min()), 0)
                self.assertLess(int(out.max()), 256)
                self.assertEqual(len(a.free_pages), free_before - pages)


class TestSwaAllocExtendLastLoc(CustomTestCase):
    """Real ``SWATokenToKVPoolAllocator`` over TPU inner allocators, with the
    full pool one page ahead so full and SWA locations differ."""

    def _make_swa_allocator(self, *, debug_mode: bool):
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
        from sglang.srt.platforms import current_platform
        from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator

        pool = Mock(
            spec=BaseSWAKVPool,
            full_kv_pool=None,
            swa_kv_pool=None,
            swa_req_ring_size=None,
        )
        debug_env = {"SGLANG_DEBUG_MEMORY_POOL": "1" if debug_mode else "0"}
        with (
            patch.dict(os.environ, debug_env),
            patch.object(
                current_platform,
                "get_paged_allocator_cls",
                return_value=TpuPagedTokenToKVPoolAllocator,
            ),
        ):
            allocator = SWATokenToKVPoolAllocator(
                size=64,
                size_swa=64,
                page_size=8,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=pool,
                need_sort=False,
            )
        self.assertEqual(allocator.swa_attn_allocator.debug_mode, debug_mode)
        pool.full_to_swa_index_mapping = allocator.full_to_swa_index_mapping
        pool.translate_loc_from_full_to_swa.side_effect = lambda loc: (
            allocator.full_to_swa_index_mapping[loc]
        )
        # Full page 1 is taken, so full page k pairs with SWA page k - 1.
        allocator.full_attn_allocator.alloc(8)
        return allocator, pool.translate_loc_from_full_to_swa

    def _extend(self, allocator, prefix, seq, last_loc):
        prefix_t = torch.tensor(prefix, dtype=torch.int64)
        seq_t = torch.tensor(seq, dtype=torch.int64)
        return allocator.alloc_extend(
            prefix_t,
            prefix_t.clone(),
            seq_t,
            seq_t.clone(),
            last_loc,
            extend_num_tokens=int((seq_t - prefix_t).sum()),
        )

    def test_aligned_prefix_never_reads_last_loc(self):
        allocator, translate = self._make_swa_allocator(debug_mode=False)
        out = self._extend(
            allocator,
            [0, 8],
            [3, 12],
            torch.empty(2, dtype=torch.int64, device="meta"),
        )
        self.assertEqual(out.tolist(), [16, 17, 18, 24, 25, 26, 27])
        self.assertEqual(
            allocator.full_to_swa_index_mapping[out.long()].tolist(),
            [8, 9, 10, 16, 17, 18, 19],
        )
        translate.assert_not_called()

    def test_aligned_prefix_passes_debug_check_untranslated(self):
        # debug_mode checks last_loc against prefix_lens on both pools; a full
        # last_loc at a page end satisfies the SWA-side check untranslated.
        allocator, translate = self._make_swa_allocator(debug_mode=True)
        first = self._extend(allocator, [0], [8], torch.tensor([-1], dtype=torch.int64))
        self.assertEqual(first.tolist(), list(range(16, 24)))
        out = self._extend(
            allocator, [8, 0], [12, 3], torch.tensor([23, -1], dtype=torch.int64)
        )
        translate.assert_not_called()
        self.assertEqual(out.tolist(), [24, 25, 26, 27, 32, 33, 34])
        self.assertEqual(
            allocator.full_to_swa_index_mapping[out.long()].tolist(),
            [16, 17, 18, 19, 24, 25, 26],
        )

    def test_partial_page_continues_translated_swa_page(self):
        allocator, translate = self._make_swa_allocator(debug_mode=True)
        first = self._extend(allocator, [0], [4], torch.tensor([-1], dtype=torch.int64))
        self.assertEqual(first.tolist(), [16, 17, 18, 19])

        # Request 0 continues its partial page; request 1 is aligned. The SWA
        # side must continue at SWA slot 12, not at full slot 20.
        out = self._extend(
            allocator, [4, 0], [12, 3], torch.tensor([19, -1], dtype=torch.int64)
        )
        translate.assert_called_once()
        self.assertEqual(out.tolist(), [20, 21, 22, 23, 24, 25, 26, 27, 32, 33, 34])
        self.assertEqual(
            allocator.full_to_swa_index_mapping[out.long()].tolist(),
            [12, 13, 14, 15, 16, 17, 18, 19, 24, 25, 26],
        )


class TestNeedSortMergePath(CustomTestCase):
    """``need_sort=True`` (PD-disaggregation mode) routes frees into
    ``staged_pages`` and defers consolidation to ``merge_and_sort_free``.
    The default ``need_sort=False`` suites never touch this path; these
    exercise it on CPU (sort correctness + the auto-merge-when-short guard
    in ``alloc`` / ``alloc_extend``)."""

    def test_need_sort_routes_free_to_staged_pages(self):
        a = _make_allocator(size=32, page_size=4, need_sort=True)
        out = a.alloc(8)  # consumes pages 1, 2
        self.assertEqual(len(a.free_pages), 6)
        self.assertEqual(a.num_staged_pages, 0)

        a.free(out)
        # Frees are staged, NOT merged into free_pages yet.
        self.assertEqual(len(a.free_pages), 6)
        self.assertEqual(a.num_staged_pages, 2)

    def test_merge_and_sort_restores_sorted_pool(self):
        a = _make_allocator(size=32, page_size=4, need_sort=True)
        out = a.alloc(8)  # pages 1,2 -> free_pages = [3,4,5,6,7,8]
        a.free(out)  # staged_pages = [[1,2]]
        # A plain cat would give [3,4,5,6,7,8,1,2] (unsorted); merge must sort.
        a.merge_and_sort_free()

        self.assertEqual(a.num_staged_pages, 0)
        self.assertEqual(a.staged_pages, [])
        self.assertTrue(
            torch.equal(a.free_pages, torch.arange(1, 9, dtype=torch.int32))
        )
        # Pools stay host-resident int32.
        self.assertEqual(a.free_pages.device.type, "cpu")
        self.assertEqual(a.free_pages.dtype, torch.int32)

    def test_alloc_auto_merges_when_free_pages_short(self):
        a = _make_allocator(size=32, page_size=4, need_sort=True)
        first = a.alloc(16)  # pages 1..4 -> free_pages = [5,6,7,8]
        a.free(first)  # staged_pages = [[1,2,3,4]]; free_pages = [5,6,7,8]
        self.assertEqual(len(a.free_pages), 4)
        self.assertEqual(a.num_staged_pages, 4)

        # Needs 6 pages but only 4 in free_pages -> alloc must merge first.
        out = a.alloc(24)
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, (24,))
        self.assertEqual(a.num_staged_pages, 0)  # merged
        self.assertEqual(len(a.free_pages), 2)  # 8 - 6 consumed

    def test_alloc_extend_auto_merges_when_free_pages_short(self):
        a = _make_allocator(size=32, page_size=4, need_sort=True)
        first = a.alloc(16)  # pages 1..4 -> free_pages = [5,6,7,8]
        a.free(first)  # staged_pages = [[1,2,3,4]]
        # Extend needing 6 fresh pages while free_pages holds 4 -> merge, succeed.
        prefix = torch.tensor([0], dtype=torch.int32)
        seq = torch.tensor([24], dtype=torch.int32)
        out = a.alloc_extend(
            prefix,
            prefix.clone(),
            seq,
            seq.clone(),
            torch.tensor([-1], dtype=torch.int32),
            extend_num_tokens=24,
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, (24,))
        self.assertEqual(a.num_staged_pages, 0)
        self.assertEqual(len(a.free_pages), 2)

    def test_decode_auto_merges_when_free_pages_short(self):
        # alloc_decode calls merge_and_sort_free unconditionally when short.
        a = _make_allocator(size=32, page_size=4, need_sort=True)
        first = a.alloc(28)  # pages 1..7 -> free_pages = [8]
        a.free(first)  # staged_pages = [[1..7]]; free_pages = [8]
        self.assertEqual(len(a.free_pages), 1)
        self.assertEqual(a.num_staged_pages, 7)

        # Two reqs both crossing a boundary need 2 pages; free_pages has 1.
        out = a.alloc_decode(
            torch.tensor([5, 9], dtype=torch.int32),
            torch.tensor([5, 9], dtype=torch.int32),
            torch.tensor([15, 23], dtype=torch.int32),
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, (2,))
        self.assertEqual(a.num_staged_pages, 0)  # merged
        self.assertEqual(len(a.free_pages), 8 - 2)


@unittest.skipUnless(_TPU_AVAILABLE, "requires torch_tpu and a usable TPU device")
class TestAllocatorOnTpuDevice(CustomTestCase):
    """End-to-end checks on a real ``tpu`` device — the half the CPU tests
    cannot reach: the H2D copy + device formula round-trip, ``non_blocking``
    transfer lifetime, output device/dtype, and (critically) that the
    host-resident pools never migrate onto the accelerator.

    Strategy: run the same logical inputs through a CPU allocator and a TPU
    allocator built identically, then assert the device output (moved back
    with ``.cpu()``) equals the CPU reference. A correct H2D->formula->D2H
    round-trip is the only way they can match.
    """

    def _make_swa_allocator(self):
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool

        # The allocator only registers its mapping with the KV pool; no KV
        # payload is needed to exercise the real full/SWA index allocators.
        pool = Mock(
            spec=BaseSWAKVPool,
            full_kv_pool=None,
            swa_kv_pool=None,
            swa_req_ring_size=None,
        )
        return SWATokenToKVPoolAllocator(
            size=4096,
            size_swa=2048,
            page_size=128,
            dtype=torch.bfloat16,
            device="tpu",
            kvcache=pool,
            need_sort=False,
        )

    def _check_swa_tail_allocation(
        self, allocator, length, tail_length, return_host=False
    ):
        allocator.clear()
        mapping = allocator.full_to_swa_index_mapping
        # Nonzero old mappings expose a missing/overbroad clear of the head.
        mapping[:-1].fill_(7)
        expected_mapping = mapping.clone()
        prefix = torch.tensor([0], dtype=torch.int64)
        seq = torch.tensor([length], dtype=torch.int64)
        result = allocator.alloc_extend_swa_tail(
            prefix.to("tpu"),
            prefix,
            seq.to("tpu"),
            seq,
            torch.tensor([-1], dtype=torch.int64, device="tpu"),
            extend_num_tokens=length,
            swa_tail_len=tail_length,
            return_host=return_host,
        )

        self.assertEqual(result.device.type, "cpu" if return_host else "tpu")
        self.assertEqual(result.dtype, torch.int32)
        locations = torch.arange(128, 128 + length, dtype=torch.int64)
        self.assertTrue(torch.equal(result.cpu().long(), locations))
        expected_mapping[locations[:-tail_length]] = 0
        expected_mapping[locations[-tail_length:]] = torch.arange(
            128, 128 + tail_length, dtype=torch.int64
        )
        self.assertEqual(mapping.device.type, "cpu")
        self.assertTrue(torch.equal(mapping, expected_mapping))
        self.assertEqual(
            allocator.full_attn_allocator.available_size(),
            4096 - _ceil_div(length, 128) * 128,
        )
        self.assertEqual(
            allocator.swa_attn_allocator.available_size(),
            2048 - _ceil_div(tail_length, 128) * 128,
        )

    def test_swa_tail_mapping_boundaries(self):
        allocator = self._make_swa_allocator()
        for length, tail_length in (
            (257, 257),
            (257, 128),
            (257, 129),
        ):
            with self.subTest(length=length, tail_length=tail_length):
                self._check_swa_tail_allocation(allocator, length, tail_length)

    def test_swa_tail_returns_host_locations_on_request(self):
        """Catches ``return_host`` uploading the SWA tail's full-attention
        locations, or handing back different locations, mapping or page
        accounting than the upload path."""
        allocator = self._make_swa_allocator()
        for length, tail_length in (
            (257, 257),
            (257, 128),
            (257, 129),
        ):
            with self.subTest(length=length, tail_length=tail_length):
                self._check_swa_tail_allocation(
                    allocator, length, tail_length, return_host=True
                )

    def test_decode_prealloc_gives_a_host_request_table_host_locations(self):
        """Catches a PD decode preallocation uploading the locations a fenced
        host-resident request table takes on the host (the upload is read
        straight back, a read that waits for the forward in flight), or keeping
        them on the host without the KV free fence, where that read-back is what
        keeps the peer's KV behind the forward."""
        allocator = self._make_swa_allocator()
        table = ReqToTokenPool(
            size=1, max_context_len=1024, device="tpu", enable_memory_saver=False
        )
        self.assertTrue(table.host_resident)
        for fenced, req_to_token_pool, device in (
            (False, table, "tpu"),
            (True, table, "cpu"),
            (True, None, "tpu"),
        ):
            with self.subTest(fenced=fenced, host_table=req_to_token_pool is not None):
                if fenced and allocator.kv_free_fence is None:
                    install_kv_free_fence(
                        allocator,
                        synchronize_device=torch.accelerator.synchronize,
                        spec_algorithm=SpeculativeAlgorithm.NONE,
                        copies_draft_tail=False,
                    )
                allocator.clear()
                kv_loc = alloc_for_decode_prealloc(
                    StaticKVStorage(table, allocator),
                    allocator,
                    req=SimpleNamespace(kv=ReqKvInfo()),
                    fill_len=257,
                    delta_len=257,
                    prefix_len=0,
                    total_prefix_len=0,
                    prefix_indices=None,
                    uses_swa_tail=True,
                    window_tails=dict.fromkeys(allocator.window_pool_names(), 129),
                    req_to_token_pool=req_to_token_pool,
                    # A peer that writes only pages, as the KV free fence holds.
                    peer_state_types=(),
                )
                self.assertEqual(kv_loc.device.type, device)
                self.assertTrue(
                    torch.equal(kv_loc.cpu().long(), torch.arange(128, 128 + 257))
                )

    def test_swa_tail_does_not_compile_request_lengths(self):
        """New prompt lengths must not retain one TPU program per KV-index slice."""
        allocator = self._make_swa_allocator()
        # A prior run must not hide the regression by warming these lengths.
        torch.tpu._clear_cache()
        self._check_swa_tail_allocation(allocator, 512, 256)
        torch.accelerator.synchronize()
        misses = torch.tpu._get_cache_misses()

        for length in range(1025, 1041):
            # A page-aligned window start makes the live tail vary with the
            # prompt length too; both operands of the mapping must stay stable.
            tail_length = 256 + length % allocator.page_size
            self._check_swa_tail_allocation(allocator, length, tail_length)

        torch.accelerator.synchronize()
        self.assertEqual(torch.tpu._get_cache_misses(), misses)

    def test_decode_device_matches_cpu(self):
        # Mixed batch: continue / new / continue / new. last_loc values
        # satisfy the decode invariant ((last_loc+2) % page_size == seq %
        # page_size); the new-page entries are page-boundary slots.
        seq = [3, 5, 7, 9]
        last_loc = [9, 15, 13, 19]
        cpu_a = _make_allocator(size=64, page_size=4, device="cpu")
        tpu_a = _make_allocator(size=64, page_size=4, device="tpu")

        out_cpu = cpu_a.alloc_decode(
            torch.tensor(seq, dtype=torch.int32),
            torch.tensor(seq, dtype=torch.int32),
            torch.tensor(last_loc, dtype=torch.int32),
        )
        out_tpu = tpu_a.alloc_decode(
            torch.tensor(seq, dtype=torch.int32, device="tpu"),
            torch.tensor(seq, dtype=torch.int32),
            torch.tensor(last_loc, dtype=torch.int32, device="tpu"),
        )
        self.assertEqual(out_tpu.device.type, "tpu")
        self.assertEqual(out_tpu.dtype, torch.int32)
        self.assertTrue(torch.equal(out_tpu.cpu(), out_cpu))

    def test_extend_device_matches_cpu(self):
        prefix = [0, 0, 0]
        seq = [4, 8, 5]
        extend = sum(seq)
        cpu_a = _make_allocator(size=64, page_size=4, device="cpu")
        tpu_a = _make_allocator(size=64, page_size=4, device="tpu")

        out_cpu = cpu_a.alloc_extend(
            torch.tensor(prefix, dtype=torch.int32),
            torch.tensor(prefix, dtype=torch.int32),
            torch.tensor(seq, dtype=torch.int32),
            torch.tensor(seq, dtype=torch.int32),
            torch.tensor([-1, -1, -1], dtype=torch.int32),
            extend_num_tokens=extend,
        )
        out_tpu = tpu_a.alloc_extend(
            torch.tensor(prefix, dtype=torch.int32, device="tpu"),
            torch.tensor(prefix, dtype=torch.int32),
            torch.tensor(seq, dtype=torch.int32, device="tpu"),
            torch.tensor(seq, dtype=torch.int32),
            torch.tensor([-1, -1, -1], dtype=torch.int32, device="tpu"),
            extend_num_tokens=extend,
        )
        self.assertEqual(out_tpu.device.type, "tpu")
        self.assertEqual(out_tpu.dtype, torch.int32)
        self.assertTrue(torch.equal(out_tpu.cpu(), out_cpu))

    def test_extend_device_last_loc_matches_cpu(self):
        # Aligned nonzero prefixes take the skip-D2H path; mixed ones read the
        # device last_loc. Both must match a host-last_loc CPU allocator.
        cases = [
            ([0, 4, 8], [3, 6, 10], [-1, 3, 11]),
            ([0, 6], [3, 8], [-1, 9]),
        ]
        for prefix, seq, last_loc in cases:
            with self.subTest(prefix=prefix):
                extend = sum(s - p for p, s in zip(prefix, seq))
                cpu_a = _make_allocator(size=64, page_size=4, device="cpu")
                tpu_a = _make_allocator(size=64, page_size=4, device="tpu")
                out_cpu = cpu_a.alloc_extend(
                    torch.tensor(prefix, dtype=torch.int32),
                    torch.tensor(prefix, dtype=torch.int32),
                    torch.tensor(seq, dtype=torch.int32),
                    torch.tensor(seq, dtype=torch.int32),
                    torch.tensor(last_loc, dtype=torch.int32),
                    extend_num_tokens=extend,
                )
                out_tpu = tpu_a.alloc_extend(
                    torch.tensor(prefix, dtype=torch.int32, device="tpu"),
                    torch.tensor(prefix, dtype=torch.int32),
                    torch.tensor(seq, dtype=torch.int32, device="tpu"),
                    torch.tensor(seq, dtype=torch.int32),
                    torch.tensor(last_loc, dtype=torch.int32, device="tpu"),
                    extend_num_tokens=extend,
                )
                self.assertEqual(out_tpu.device.type, "tpu")
                self.assertTrue(torch.equal(out_tpu.cpu(), out_cpu))

    def test_alloc_device_matches_cpu(self):
        cpu_a = _make_allocator(size=32, page_size=4, device="cpu")
        tpu_a = _make_allocator(size=32, page_size=4, device="tpu")
        out_cpu = cpu_a.alloc(8)
        out_tpu = tpu_a.alloc(8)
        self.assertEqual(out_tpu.device.type, "tpu")
        self.assertEqual(out_tpu.dtype, torch.int32)
        self.assertTrue(torch.equal(out_tpu.cpu(), out_cpu))

    def test_pools_stay_on_host(self):
        # Even with device="tpu", the free/staged pools are host bookkeeping
        # and must never end up on the accelerator.
        a = _make_allocator(size=32, page_size=4, device="tpu")
        a.alloc_decode(
            torch.tensor([5, 9], dtype=torch.int32, device="tpu"),
            torch.tensor([5, 9], dtype=torch.int32),
            torch.tensor([15, 23], dtype=torch.int32, device="tpu"),
        )
        self.assertEqual(a.free_pages.device.type, "cpu")
        self.assertTrue(all(pages.device.type == "cpu" for pages in a.staged_pages))

    def test_merge_keeps_staged_pages_on_host(self):
        # need_sort=True routes frees into staged_pages. Verify those pages stay
        # on CPU and free()-after-merge keeps the pool host-resident.
        a = _make_allocator(size=32, page_size=4, device="tpu", need_sort=True)
        out = a.alloc(8)
        a.free(out)
        self.assertTrue(all(pages.device.type == "cpu" for pages in a.staged_pages))

        a.merge_and_sort_free()
        self.assertEqual(a.free_pages.device.type, "cpu")
        self.assertEqual(a.staged_pages, [])
        # Pool fully restored and sorted.
        self.assertEqual(len(a.free_pages), 8)
        self.assertTrue(torch.equal(a.free_pages, torch.sort(a.free_pages).values))

        # free() after a merge must not hit a cpu/tpu device mismatch.
        out2 = a.alloc(8)
        a.free(out2)
        self.assertTrue(all(pages.device.type == "cpu" for pages in a.staged_pages))


if __name__ == "__main__":
    unittest.main()
