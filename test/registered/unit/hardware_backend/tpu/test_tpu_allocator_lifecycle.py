"""CPU ownership checks across TPU allocation, exhaustion, and grouped release."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.managers.overlap_utils import resolve_forward_inputs
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocator import swa
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.log_utils import print_warning_once
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.allocator_tpu import (
    TpuPagedTokenToKVPoolAllocator,
    host_return_allocators,
)
from sglang_tpu.kv_free_fence import install_kv_free_fence
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _TpuIndices(torch.Tensor):
    """Host values that report a non-CPU device, as TPU indices would."""

    @property
    def device(self):
        return torch.device("meta")


class TestTpuAllocatorLifecycle(CustomTestCase):
    def test_direct_page_release_preserves_decode_dtype(self):
        page_size = 4
        allocator = TpuPagedTokenToKVPoolAllocator(
            size=6 * page_size,
            page_size=page_size,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        allocated = allocator.alloc(page_size)

        allocator.free_page_ids((allocated[::page_size] // page_size).long())

        self.assertEqual(allocator.free_pages.dtype, torch.int32)
        out = allocator.alloc_decode(
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([15], dtype=torch.int32),
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.dtype, torch.int32)

    def test_exhaustion_grouped_release_and_retry_preserve_ownership(self):
        for page_size in (4, 8, 32):
            for need_sort in (False, True):
                with self.subTest(page_size=page_size, need_sort=need_sort):
                    allocator = TpuPagedTokenToKVPoolAllocator(
                        size=6 * page_size,
                        page_size=page_size,
                        dtype=torch.bfloat16,
                        device="cpu",
                        kvcache=None,
                        need_sort=need_sort,
                    )
                    # Both requests own a partial page, then grow across it.
                    lengths = torch.tensor([page_size - 1, 1], dtype=torch.int64)
                    zero = torch.zeros(2, dtype=torch.int64)
                    first = allocator.alloc_extend(
                        zero, zero, lengths, lengths, zero - 1, int(lengths.sum())
                    )
                    requests = list(first.split(lengths.tolist()))
                    self._check_ownership(allocator, requests)

                    grown = lengths + page_size
                    added = allocator.alloc_extend(
                        lengths,
                        lengths,
                        grown,
                        grown,
                        torch.stack([row[-1] for row in requests]),
                        2 * page_size,
                    )
                    for old, new in zip(requests, added.split(page_size)):
                        self.assertEqual(int(new[0]), int(old[-1]) + 1)
                    requests = [
                        torch.cat((old, new))
                        for old, new in zip(requests, added.split(page_size))
                    ]
                    self._check_ownership(allocator, requests)

                    # An unsatisfied request must leave every existing owner intact.
                    self.assertIsNone(allocator.alloc(3 * page_size))
                    self._check_ownership(allocator, requests)
                    saved = [row.clone() for row in requests]
                    allocator.free_group_begin()
                    allocator.free_segment(requests[0].long(), start_pos=0)
                    allocator.free(requests[1].long())
                    self.assertEqual(allocator.available_size(), 2 * page_size)
                    allocator.free_group_end()
                    self._check_ownership(allocator, [])
                    for before, after in zip(saved, requests):
                        self.assertTrue(torch.equal(before, after))

                    # Reuse all released pages, then cross a decode page boundary.
                    full = allocator.alloc(6 * page_size)
                    self._check_ownership(allocator, [full])
                    seq = torch.tensor([page_size + 1], dtype=torch.int64)
                    last = full[page_size - 1 : page_size]
                    self.assertIsNone(allocator.alloc_decode(seq, seq, last))
                    self._check_ownership(allocator, [full])
                    allocator.free_segment(full[page_size:].long(), start_pos=page_size)
                    live = full[:page_size]
                    token = allocator.alloc_decode(seq, seq, last)
                    self.assertEqual(token.numel(), 1)
                    self.assertEqual(int(token[0]) % page_size, 0)
                    self._check_ownership(allocator, [torch.cat((live, token))])

    def test_swa_segment_frees_need_host_indices(self):
        """Segment frees index the host-resident full-to-SWA mapping directly:
        host indices free cleanly, and TPU indices fail with a clear message
        instead of an indexing error inside the free."""
        page_size, size = 4, 16
        frees = {
            "free_segment": lambda a, idx: a.free_segment(idx, start_pos=0),
            "free_full_segment": lambda a, idx: (
                a.free_swa_segment(idx, start_pos=0),
                a.free_full_segment(idx, start_pos=0),
            ),
        }
        for name, free in frees.items():
            with (
                self.subTest(free=name),
                patch.object(swa, "current_platform", TpuSRTPlatform()),
            ):
                kv_pool = SWAKVPool(
                    size=size,
                    size_swa=size,
                    page_size=page_size,
                    dtype=torch.bfloat16,
                    head_num=1,
                    head_dim=8,
                    swa_attention_layer_ids=[1],
                    full_attention_layer_ids=[0],
                    device="cpu",
                )
                allocator = swa.SWATokenToKVPoolAllocator(
                    size=size,
                    size_swa=size,
                    page_size=page_size,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=kv_pool,
                    need_sort=False,
                )
                zero = torch.zeros(1, dtype=torch.int64)
                seq = torch.tensor([2 * page_size], dtype=torch.int64)
                slots = allocator.alloc_extend(
                    zero, zero, seq, seq, zero - 1, 2 * page_size
                ).long()

                with self.assertRaisesRegex(
                    AssertionError, "SGLANG_TPU_REQ_TO_TOKEN_ON_HOST"
                ):
                    free(allocator, slots.as_subclass(_TpuIndices))
                free(allocator, slots)

                self.assertEqual(allocator.full_available_size(), size)
                self.assertEqual(allocator.swa_available_size(), size)
                self.assertFalse(allocator.full_to_swa_index_mapping[:-1].any())

    def _allocator(self, *, need_sort, page_size=4, num_pages=8):
        return TpuPagedTokenToKVPoolAllocator(
            size=num_pages * page_size,
            page_size=page_size,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=need_sort,
        )

    def test_releasing_a_free_page_again_raises(self):
        """A page freed in two separate calls would sit twice in the pools and
        the next allocation would hand it to two owners."""
        page_size = 4
        for need_sort in (False, True):
            frees = {
                "free": lambda a, idx: a.free(idx),
                "free_segment": lambda a, idx: a.free_segment(idx, start_pos=0),
                "free_page_ids": lambda a, idx: a.free_page_ids(
                    idx[::page_size] // page_size
                ),
            }
            for first_name, first in frees.items():
                for second_name, second in frees.items():
                    with self.subTest(
                        need_sort=need_sort, first=first_name, second=second_name
                    ):
                        allocator = self._allocator(need_sort=need_sort)
                        slots = allocator.alloc(2 * page_size).long()
                        other = allocator.alloc(page_size).long()
                        first(allocator, slots)
                        page = int(slots[0]) // page_size
                        with self.assertRaisesRegex(
                            RuntimeError, f"already free: \\[{page}, "
                        ):
                            second(allocator, slots)
                        # The second call changed nothing: one copy of each page.
                        self._check_ownership(allocator, [other])
                        reused = allocator.alloc(7 * page_size)
                        self.assertEqual(reused.numel(), torch.unique(reused).numel())

    def test_releasing_a_held_page_again_raises(self):
        """Under the KV free fence a freed page waits in held_pages while a
        forward is in flight; a second release must not slip past that."""
        page_size = 4
        allocator = self._allocator(need_sort=True)
        fence = install_kv_free_fence(
            allocator,
            synchronize_device=lambda: None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            copies_draft_tail=False,
        )
        slots = allocator.alloc(page_size).long()
        fence.on_batch_formed()
        fence.on_forward_launched(SimpleNamespace(copy_done=None))
        allocator.free(slots)
        self.assertEqual(allocator.held_pages.num_pages, 1)
        with self.assertRaisesRegex(RuntimeError, "already free"):
            allocator.free(slots)
        self.assertEqual(allocator.held_pages.num_pages, 1)

    def test_a_page_listed_twice_in_one_release_raises(self):
        """free_page_ids and free_segment take each page once; a repeat would
        enter the pools twice like a cross-call double release."""
        page_size = 4
        allocator = self._allocator(need_sort=False)
        slots = allocator.alloc(2 * page_size).long()
        pages = slots[::page_size] // page_size
        with self.assertRaisesRegex(RuntimeError, "twice in one call"):
            allocator.free_page_ids(torch.cat((pages, pages[:1])))
        allocator.free_page_ids(pages)
        self._check_ownership(allocator, [])

    def test_handing_out_a_page_twice_raises(self):
        """A duplicate that reached the free list by any other route is caught
        when it is handed out, not after two requests share the page."""
        page_size = 4
        allocator = self._allocator(need_sort=False)
        slots = allocator.alloc(page_size)
        allocator.free_pages = torch.cat(
            (allocator.free_pages, (slots[:1] // page_size).to(torch.int32))
        )
        with self.assertRaisesRegex(RuntimeError, "not free"):
            allocator.alloc(allocator.available_size())

    def _check_ownership(self, allocator, requests):
        owners = [set((row // allocator.page_size).tolist()) for row in requests]
        occupied = set().union(*owners)
        self.assertEqual(sum(map(len, owners)), len(occupied))
        for row in requests:
            self.assertEqual(row.numel(), torch.unique(row).numel())
        free = allocator.get_all_free_pages()
        self.assertEqual(free.dtype, torch.int32)
        self.assertEqual(free.device.type, "cpu")
        available = set(free.tolist())
        self.assertEqual(free.numel(), len(available))
        self.assertFalse(occupied & available)
        self.assertEqual(occupied | available, set(range(1, allocator.num_pages + 1)))
        self.assertEqual(
            allocator.available_size(), len(available) * allocator.page_size
        )


class TestHostExtendAllocation(CustomTestCase):
    def test_host_return_is_explicit_and_preserves_page_ownership(self):
        allocator = TpuPagedTokenToKVPoolAllocator(
            size=24,
            page_size=4,
            dtype=torch.bfloat16,
            device="meta",
            kvcache=None,
            need_sort=False,
        )
        prefix = torch.tensor([0, 0])
        lengths = torch.tensor([3, 2])
        mirror = torch.empty(5, dtype=torch.int32)
        # A supplied mirror alone must not change the old device-return contract.
        result = allocator.alloc_extend(
            prefix,
            prefix,
            lengths,
            lengths,
            prefix - 1,
            5,
            out_indices_cpu=mirror,
        )
        self.assertEqual(result.device.type, "meta")
        self.assertEqual(mirror.tolist(), [4, 5, 6, 8, 9])
        grown = torch.tensor([5, 5])
        result = allocator.alloc_extend(
            lengths,
            lengths,
            grown,
            grown,
            mirror[[2, 4]],
            5,
            return_host=True,
        )
        self.assertEqual(result.tolist(), [7, 12, 10, 11, 16])
        self.assertEqual(allocator.available_size(), 8)
        allocator.free(torch.cat([mirror, result]))
        allocator.merge_and_sort_free()
        self.assertEqual(allocator.available_size(), 24)

    def test_swa_host_return_reaches_both_inner_allocators(self):
        """Host-capable SWA wrappers stage tokens and allocation outputs on CPU.

        Rejecting the wrapper uploaded tokens before padding at arbitrary prompt
        lengths. Wrappers with device-resident mappings retain device staging.
        """
        page_size, size = 4, 32
        with (
            get_context().override_server_args(enable_torch_compile=True),
            patch.object(swa, "current_platform", TpuSRTPlatform()),
        ):
            kv_pool = SWAKVPool(
                size=size,
                size_swa=size,
                page_size=page_size,
                dtype=torch.bfloat16,
                head_num=1,
                head_dim=8,
                swa_attention_layer_ids=[1],
                full_attention_layer_ids=[0],
                device="cpu",
            )
            # "meta" stands in for TPU: only host returns produce CPU tensors.
            allocator = swa.SWATokenToKVPoolAllocator(
                size=size,
                size_swa=size,
                page_size=page_size,
                dtype=torch.bfloat16,
                device="meta",
                kvcache=kv_pool,
                need_sort=False,
            )
            inner = host_return_allocators(allocator)
            self.assertEqual(
                inner, [allocator.full_attn_allocator, allocator.swa_attn_allocator]
            )
            mapping = allocator.full_to_swa_index_mapping

            batch = ScheduleBatch(
                reqs=[
                    SimpleNamespace(
                        positional_embed_overrides=None,
                        input_embeds=None,
                        beam_group=None,
                    )
                    for _ in range(2)
                ],
                device="meta",
                spec_algorithm=SpeculativeAlgorithm.NONE,
                model_config=SimpleNamespace(
                    is_generation=True,
                    is_multimodal=False,
                    is_encoder_decoder=False,
                    use_ngram_embedding=False,
                    use_engram=False,
                ),
                token_to_kv_pool_allocator=allocator,
                req_to_token_pool=SimpleNamespace(req_to_token=torch.empty(2, 16)),
                prefill_input_ids_cpu=torch.arange(5),
            )
            batch.input_tensor_device = TpuSRTPlatform().get_batch_input_device(batch)
            resolve_forward_inputs(batch, None)
            self.assertEqual(batch.input_ids.device.type, "cpu")

            zero = torch.zeros(2, dtype=torch.int64)
            lengths = torch.tensor([3, 2])
            full = allocator.alloc_extend(
                zero,
                zero,
                lengths,
                lengths,
                zero - 1,
                5,
                return_host=batch.input_tensor_device == "cpu",
            )
            self.assertEqual(full.device.type, "cpu")
            self.assertTrue((mapping[full.long()] > 0).all())

            for a in inner:
                a.defer_decode_upload = True
            last = full[[2, 4]].long()
            grown = lengths + 1
            decoded = allocator.alloc_decode(grown, grown, last)
            self.assertEqual(decoded.device.type, "cpu")
            swa_slots = mapping[decoded.long()]
            self.assertTrue((swa_slots > 0).all())
            self.assertEqual(
                torch.unique(swa_slots).numel(), decoded.numel(), "SWA slots alias"
            )

            # A wrapper with a device mapping cannot support host staging, and
            # the skipped env must be reported with its reason.
            allocator.full_to_swa_index_mapping = mapping.to("meta")
            print_warning_once.cache_clear()
            with self.assertLogs("sglang.srt.utils.log_utils", level="WARNING") as logs:
                batch.input_tensor_device = TpuSRTPlatform().get_batch_input_device(
                    batch
                )
            self.assertIsNone(batch.input_tensor_device)
            self.assertIn("allocator returns device indices", logs.output[0])
            batch.prefill_input_ids_cpu = torch.arange(5)
            resolve_forward_inputs(batch, None)
            self.assertEqual(batch.input_ids.device.type, "meta")
            allocator.full_to_swa_index_mapping = mapping

        self.assertEqual(
            host_return_allocators(allocator.full_attn_allocator),
            [allocator.full_attn_allocator],
        )
        self.assertEqual(host_return_allocators(object()), [])

    def test_reclaim_for_prealloc_evicts_and_reports_shortfall(self):
        from unittest.mock import MagicMock

        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.capacity import reclaim_for_prealloc
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

        kv_pool = MagicMock()
        kv_pool.page_size = 16
        alloc = PagedTokenToKVPoolAllocator(
            size=64,
            page_size=16,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        tree = MagicMock()
        tree.supports_prefix_sharing.return_value = True

        # Sufficient free capacity does not trigger eviction.
        self.assertIsNone(reclaim_for_prealloc(tree, alloc, KVDemand(full_tokens=32)))
        tree.evict_for_alloc.assert_not_called()

        # Insufficient free capacity triggers eviction and succeeds when freed.
        alloc.alloc(48)
        self.assertEqual(alloc.available_size(), 16)
        tree.evict_for_alloc.side_effect = lambda _d: alloc.free(
            torch.arange(1, 33, dtype=torch.int64)
        )
        self.assertIsNone(reclaim_for_prealloc(tree, alloc, KVDemand(full_tokens=32)))
        tree.evict_for_alloc.assert_called_once()

        # Unmet demand returns a descriptive shortfall.
        tree.evict_for_alloc.side_effect = None
        err = reclaim_for_prealloc(tree, alloc, KVDemand(full_tokens=128))
        self.assertIsNotNone(err)
        self.assertIn("needed=128", err)

    def test_two_ended_long_uptime_churn_preserves_contiguity(self):
        """2,000-step steady-state churn (75-85% util, mixed 4..64p alloc/extend,
        1-3p tiny prompts, continuous 1p decode, 2% stragglers, and free_group)
        keeps multi-page allocations contiguous with <5% <16p fragmentation."""
        import random

        rng = random.Random(0)
        page_size, num_pages = 4, 512
        alloc = TpuPagedTokenToKVPoolAllocator(
            size=num_pages * page_size,
            page_size=page_size,
            dtype=torch.int8,
            device="cpu",
            kvcache=None,
            need_sort=True,
        )
        alloc.defer_decode_upload = True

        # Active entries: [slots_tensor, ttl_steps, is_straggler]
        active: list[list] = []
        mp_run_counts: list[int] = []
        mp_run_lens: list[int] = []
        ge16_total_pages = 0
        ge16_small_run_pages = 0

        def _record_runs(page_ids: list[int]) -> None:
            nonlocal ge16_total_pages, ge16_small_run_pages
            runs: list[int] = []
            cur = 1
            for a, b in zip(page_ids, page_ids[1:]):
                if b == a + 1:
                    cur += 1
                else:
                    runs.append(cur)
                    cur = 1
            runs.append(cur)
            mp_run_counts.append(len(runs))
            if len(page_ids) >= 16:
                mp_run_lens.extend(runs)
                ge16_total_pages += len(page_ids)
                ge16_small_run_pages += sum(r for r in runs if r < 16)

        for step in range(2000):
            # Retire expired requests (and evict when above 85% utilization).
            to_free: list[torch.Tensor] = []
            kept: list[list] = []
            for entry in active:
                entry[1] -= 1
                if entry[1] <= 0:
                    to_free.append(entry[0])
                else:
                    kept.append(entry)
            active = kept
            while active and (num_pages - alloc.available_size() // page_size) > int(
                0.85 * num_pages
            ):
                # Prefer evicting non-stragglers to sustain 2% long-lived stragglers.
                victim_i = next(
                    (i for i, e in enumerate(active) if not e[2]),
                    0,
                )
                to_free.append(active.pop(victim_i)[0])
            if to_free:
                if step % 5 == 0:
                    alloc.free_group_begin()
                    for slots in to_free:
                        alloc.free(slots)
                    alloc.free_group_end()
                else:
                    for slots in to_free:
                        alloc.free(slots)

            # Continuous 1-page decode growth from the high end.
            if active and alloc.available_size() >= page_size:
                seq = torch.tensor([page_size + 1], dtype=torch.int32)
                last = torch.tensor([0], dtype=torch.int32)
                dec = alloc.alloc_decode(seq, seq, last)
                if dec is not None:
                    page_slots = dec[0] + torch.arange(page_size, dtype=torch.int32)
                    # Attach the new decode page to a live entry so ownership drains cleanly.
                    target = active[rng.randrange(len(active))]
                    target[0] = torch.cat((target[0], page_slots))

            # Admit new requests while below 78% utilization.
            while (num_pages - alloc.available_size() // page_size) < int(
                0.78 * num_pages
            ):
                r = rng.random()
                if r < 0.25:
                    n_pg = rng.randint(1, 3)  # tiny prompt -> high end
                elif r < 0.55:
                    n_pg = rng.choice([4, 5, 8, 12])  # SWA / short prefill -> low end
                else:
                    n_pg = rng.choice([16, 24, 32, 48, 64])  # long prefill -> low end
                if alloc.available_size() < n_pg * page_size:
                    break
                if rng.random() < 0.5:
                    slots = alloc.alloc(n_pg * page_size, return_host=True)
                else:
                    z = torch.zeros(1, dtype=torch.int32)
                    sl = torch.tensor([n_pg * page_size], dtype=torch.int32)
                    slots = alloc.alloc_extend(
                        z, z, sl, sl, z - 1, n_pg * page_size, return_host=True
                    )
                if slots is None:
                    break
                is_straggler = rng.random() < 0.02
                ttl = rng.randint(150, 400) if is_straggler else rng.randint(4, 24)
                active.append([slots, ttl, is_straggler])
                # Record steady-state fragmentation after initial warmup.
                if step >= 100 and n_pg >= 4:
                    _record_runs((slots[::page_size] // page_size).tolist())

        avg_runs = sum(mp_run_counts) / len(mp_run_counts)
        avg_run_len = sum(mp_run_lens) / len(mp_run_lens)
        frag_pct = 100.0 * ge16_small_run_pages / ge16_total_pages
        self.assertLessEqual(avg_runs, 1.5, f"avg_runs={avg_runs:.2f}")
        self.assertGreaterEqual(avg_run_len, 16.0, f"avg_run_len={avg_run_len:.2f}")
        self.assertLess(frag_pct, 5.0, f"frag_pct={frag_pct:.2f}%")

        # Full drain must return every page cleanly with zero leaks.
        for slots, _, _ in active:
            alloc.free(slots)
        alloc.merge_and_sort_free()
        self.assertEqual(alloc.available_size(), num_pages * page_size)
        self.assertEqual(alloc.free_pages.numel(), num_pages)
        self.assertTrue(bool(alloc.page_is_free[1:].all()))

    def test_contiguous_selection_under_kv_free_fence_and_staged_guard(self):
        """Fence borrowing, staged reuse guards, alloc(0), and two-ended split."""
        from sglang_tpu.allocator_tpu import _try_pop_contiguous_pages

        # Sorted pool with leading holes skips the fragmented prefix via first-fit.
        holed = torch.tensor([1, 10, 11, 12, 100, 101, 102, 103], dtype=torch.int32)
        picked, rem = _try_pop_contiguous_pages(holed, 4)
        self.assertTrue(torch.equal(picked, torch.arange(100, 104, dtype=torch.int32)))
        self.assertEqual(rem.numel(), 4)

        # Fallback when no single run fits takes longest contiguous runs first.
        frag = torch.cat(
            [
                torch.tensor([2, 4, 6], dtype=torch.int32),
                torch.arange(20, 26, dtype=torch.int32),
                torch.arange(50, 62, dtype=torch.int32),
            ]
        )
        picked2, rem2 = _try_pop_contiguous_pages(frag, 16)
        self.assertTrue(
            torch.equal(
                picked2,
                torch.cat(
                    [
                        torch.arange(50, 62, dtype=torch.int32),
                        torch.arange(20, 24, dtype=torch.int32),
                    ]
                ),
            )
        )
        self.assertTrue(
            torch.equal(torch.sort(torch.cat([picked2, rem2]))[0], torch.sort(frag)[0])
        )

        # alloc(0) must return empty without slicing the whole pool via [-0:].
        page_size = 4
        alloc = TpuPagedTokenToKVPoolAllocator(
            size=128 * page_size,
            page_size=page_size,
            dtype=torch.int8,
            device="cpu",
            kvcache=None,
            need_sort=True,
        )
        alloc.defer_decode_upload = True
        empty = alloc.alloc(0, return_host=True)
        self.assertEqual(empty.numel(), 0)
        self.assertEqual(alloc.available_size(), 128 * page_size)

        # Two-ended split: <4p alloc and alloc_decode take from high end while
        # >=4p alloc takes contiguous runs from low end.
        tiny = alloc.alloc(2 * page_size, return_host=True)
        self.assertEqual((tiny[::page_size] // page_size).tolist(), [127, 128])
        seq = torch.tensor([page_size + 1], dtype=torch.int32)
        dec = alloc.alloc_decode(seq, seq, torch.tensor([0], dtype=torch.int32))
        self.assertEqual((dec // page_size).tolist(), [126])
        big = alloc.alloc(8 * page_size, return_host=True)
        self.assertEqual((big[::page_size] // page_size).tolist(), list(range(1, 9)))

        # _maybe_coalesce_staged skips sorting when the low end is already contiguous,
        # skips sorting when _staged_guard_event is set, and merges once unguarded + fragmented.
        guard_synced = []

        class _FakeGuard:
            def synchronize(self):
                guard_synced.append(True)

        bulk = alloc.alloc(70 * page_size, return_host=True)
        alloc.free(bulk)
        self.assertEqual(alloc.num_staged_pages, 70)
        # Low end is already contiguous ([79..125]): skip sorting staged pages.
        contig_take = alloc.alloc(8 * page_size, return_host=True)
        self.assertEqual(alloc.num_staged_pages, 70)
        alloc.free(contig_take)
        alloc.merge_and_sort_free()

        # Fragment the low end by freeing page 1 (inside big) while keeping pages 2..8.
        bulk2 = alloc.alloc(70 * page_size, return_host=True)
        alloc.free(big[:page_size])
        alloc.merge_and_sort_free()  # free_pages starts with [1, 79, ...] -> fragmented!

        alloc.set_reuse_guard_event(_FakeGuard())
        alloc.free(bulk2)
        alloc.set_reuse_guard_event(None)
        self.assertEqual(alloc.num_staged_pages, 70)
        self.assertIsNotNone(alloc._staged_guard_event)
        _ = alloc.alloc(8 * page_size, return_host=True)
        self.assertEqual(guard_synced, [])
        self.assertEqual(alloc.num_staged_pages, 70)

        # Once the guard is cleared and low end is fragmented, staged pages coalesce.
        alloc._staged_guard_event = None
        _ = alloc.alloc(8 * page_size, return_host=True)
        self.assertEqual(alloc.num_staged_pages, 0)

        # Unsorted held_pages.borrow() under kv_free_fence: _ensure_free_pages
        # borrows exactly short = num_pages - len(free_pages), so len(free_pages) == k
        # hits the num_pages == n fast return cleanly.
        fenced = TpuPagedTokenToKVPoolAllocator(
            size=16 * page_size,
            page_size=page_size,
            dtype=torch.int8,
            device="cpu",
            kvcache=None,
            need_sort=True,
        )
        fence = install_kv_free_fence(
            fenced,
            synchronize_device=lambda: None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            copies_draft_tail=False,
        )
        _ = fenced.alloc(14 * page_size, return_host=True)
        fence.on_batch_formed()
        fence.on_forward_launched(SimpleNamespace(copy_done=None))
        # Free non-contiguous pages into held_pages: [2, 6, 10, 5] -> len 4
        fenced.free_page_ids(torch.tensor([2, 6, 10, 5], dtype=torch.int32))
        with fence.forward_write_target():
            borrowed = fenced.alloc(4 * page_size, return_host=True)
        self.assertEqual(borrowed.numel(), 4 * page_size)
        self.assertEqual(torch.unique(borrowed).numel(), 4 * page_size)

    def test_contiguous_alloc_env_off_and_need_sort_false_restore_legacy(self):
        """SGLANG_TPU_CONTIGUOUS_ALLOC=0 or need_sort=False restores legacy front-pop."""
        from unittest import mock

        page_size = 4
        for env_val, need_sort in (("0", True), ("1", False)):
            with mock.patch.dict(
                "os.environ", {"SGLANG_TPU_CONTIGUOUS_ALLOC": env_val}
            ):
                alloc = TpuPagedTokenToKVPoolAllocator(
                    size=128 * page_size,
                    page_size=page_size,
                    dtype=torch.int8,
                    device="cpu",
                    kvcache=None,
                    need_sort=need_sort,
                )
            alloc.defer_decode_upload = True
            self.assertFalse(alloc._contiguous_alloc)

            # Tiny alloc, alloc_decode, and alloc_extend all pop from the front.
            tiny = alloc.alloc(2 * page_size, return_host=True)
            self.assertEqual((tiny[::page_size] // page_size).tolist(), [1, 2])
            seq = torch.tensor([page_size + 1], dtype=torch.int32)
            dec = alloc.alloc_decode(seq, seq, torch.tensor([0], dtype=torch.int32))
            self.assertEqual((dec // page_size).tolist(), [3])
            z = torch.zeros(1, dtype=torch.int32)
            sl = torch.tensor([2 * page_size], dtype=torch.int32)
            ext = alloc.alloc_extend(
                z, z, sl, sl, z - 1, 2 * page_size, return_host=True
            )
            self.assertEqual((ext[::page_size] // page_size).tolist(), [4, 5])

            if need_sort:
                # Multi-page alloc skips opportunistic staged merge and pops front even if fragmented.
                alloc.free(tiny)
                alloc.free(ext)
                alloc.merge_and_sort_free()
                mp = alloc.alloc(4 * page_size, return_host=True)
                self.assertEqual((mp[::page_size] // page_size).tolist(), [1, 2, 4, 5])
                bulk = alloc.alloc(70 * page_size, return_host=True)
                alloc.free(bulk)
                self.assertEqual(alloc.num_staged_pages, 70)
                _ = alloc.alloc(8 * page_size, return_host=True)
                self.assertEqual(alloc.num_staged_pages, 70)

    def test_shared_pages_allocator_group_binding_matches_handed_out_pages(self):
        """_SharedPagesAllocator keeps front-slice allocation under need_sort=True
        so _take_group_pages binds group slots to the exact handed-out primary pages."""
        from sglang_tpu.unified_kv_pool import _SharedPagesAllocator, _SharedPageStore

        page_size, num_pages = 4, 32
        group_pages = torch.zeros((2, num_pages + 1), dtype=torch.int32)
        alloc = _SharedPagesAllocator(
            page_store=_SharedPageStore(),
            size=num_pages * page_size,
            page_size=page_size,
            dtype=torch.int8,
            device="cpu",
            kvcache=None,
            need_sort=True,
            group_pages=group_pages,
        )
        self.assertFalse(alloc._contiguous_alloc)
        # Fragment the front so a contiguous allocator would skip page 1.
        first = alloc.alloc(2 * page_size, return_host=True)
        alloc.free(first[:page_size])
        alloc.merge_and_sort_free()
        # >=4p allocation via group path must bind group_pages to the exact returned pages.
        out = alloc.alloc(4 * page_size, return_host=True)
        handed_out = (out[::page_size] // page_size).long()
        self.assertTrue(bool((group_pages[:, handed_out] > 0).all()))
        alloc.free(first[page_size:])
        alloc.free(out)
        alloc.merge_and_sort_free()
        self.assertEqual(alloc.available_size(), (num_pages // 3) * page_size)
        self.assertTrue(bool(alloc.page_is_free[1:].all()))


@pytest.mark.parametrize(
    ("num_runs", "num_pages"),
    [
        pytest.param(30, 60, id="just_below_vectorized_threshold"),
        pytest.param(40, 110, id="just_above_vectorized_threshold"),
        pytest.param(200, 450, id="heavily_fragmented_200_runs"),
        pytest.param(80, 239, id="near_full_drain_vectorized"),
    ],
)
def test_try_pop_contiguous_pages_vectorized_matches_longest_first_reference(
    num_runs: int, num_pages: int
) -> None:
    """Vectorized multi-run selection (m > 32) is bit-identical to the
    longest-run-first slice reference and preserves sorted remaining pages."""
    from sglang_tpu.allocator_tpu import _try_pop_contiguous_pages

    # Build strictly-increasing fragmented runs with varying lengths (1..5).
    runs = []
    cursor = 10
    for i in range(num_runs):
        length = (i % 5) + 1
        runs.append((cursor, length))
        cursor += length + 2  # gap of 2 ensures disjoint runs
    free_pages = torch.cat(
        [torch.arange(s, s + ln, dtype=torch.int32) for s, ln in runs]
    )
    req = min(num_pages, int(free_pages.numel()))

    picked, remaining = _try_pop_contiguous_pages(free_pages, req)

    # Reference: sort runs by descending length (stable), take prefix to req.
    run_slices = []
    offset = 0
    for _, ln in runs:
        run_slices.append((offset, ln))
        offset += ln
    ordered = sorted(run_slices, key=lambda x: -x[1])
    ref_picked_parts = []
    taken_intervals = []
    left = req
    for s, ln in ordered:
        take = min(ln, left)
        ref_picked_parts.append(free_pages[s : s + take])
        taken_intervals.append((s, s + take))
        left -= take
        if left == 0:
            break
    ref_picked = torch.cat(ref_picked_parts)
    taken_intervals.sort()
    ref_kept_parts = []
    prev = 0
    for s, e in taken_intervals:
        if prev < s:
            ref_kept_parts.append(free_pages[prev:s])
        prev = e
    if prev < free_pages.numel():
        ref_kept_parts.append(free_pages[prev:])
    ref_remaining = torch.cat(ref_kept_parts) if ref_kept_parts else free_pages[:0]

    assert torch.equal(picked, ref_picked)
    assert torch.equal(remaining, ref_remaining)


def test_hicache_enables_contiguous_sort_on_singlehost_and_borrow_keeps_sorted() -> (
    None
):
    """Single-host HiCache enables need_sort/_contiguous_alloc on plain TPU
    paged allocators (leaving _SharedPagesAllocator untouched), and borrowing
    held pages inside forward_write_target preserves sorted free_pages."""
    from sglang_tpu.unified_kv_pool import _SharedPagesAllocator, _SharedPageStore

    page_size = 4
    num_pages = 16
    with patch(
        "sglang.srt.runtime_context.get_memory",
        return_value=SimpleNamespace(enable_hierarchical_cache=True),
    ):
        alloc = TpuPagedTokenToKVPoolAllocator(
            size=num_pages * page_size,
            page_size=page_size,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        assert alloc.need_sort is True
        assert alloc._contiguous_alloc is True

        # Opting out via SGLANG_TPU_CONTIGUOUS_ALLOC=0 disables single-host
        # HiCache contiguous sorting.
        from sglang_tpu.envs import envs as tpu_envs

        with patch.object(
            tpu_envs.SGLANG_TPU_CONTIGUOUS_ALLOC, "get", return_value=False
        ):
            opt_out_alloc = TpuPagedTokenToKVPoolAllocator(
                size=num_pages * page_size,
                page_size=page_size,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
            assert opt_out_alloc.need_sort is False
            assert opt_out_alloc._contiguous_alloc is False

        store = _SharedPageStore()
        shared = _SharedPagesAllocator(
            page_store=store,
            size=num_pages * page_size,
            page_size=page_size,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        assert shared.need_sort is False
        assert shared._contiguous_alloc is False

        # Verify borrowing unsorted held pages during forward_write_target
        # keeps free_pages strictly increasing for _try_pop_contiguous_pages.
        fence = install_kv_free_fence(
            alloc,
            synchronize_device=lambda: None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            copies_draft_tail=False,
        )
        low_block = alloc.alloc(6 * page_size, return_host=True)
        high_block = alloc.alloc(6 * page_size, return_host=True)
        mid_block = alloc.alloc(2 * page_size, return_host=True)
        assert len(alloc.free_pages) == 2

        fence.on_batch_formed()
        fence.on_forward_launched(SimpleNamespace(copy_done=None))
        # Free high pages before low pages so held_pages pops out of order.
        alloc.free(high_block)
        alloc.free(low_block)
        assert alloc.held_pages.num_pages == 12

        with fence.forward_write_target():
            reused = alloc.alloc(8 * page_size, return_host=True)
        assert reused is not None
        assert bool((alloc.free_pages[1:] > alloc.free_pages[:-1]).all())
        alloc.free(mid_block)
        alloc.free(reused)


if __name__ == "__main__":
    unittest.main()
