"""CPU ownership checks across TPU allocation, exhaustion, and grouped release."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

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
                patch.object(swa, "_is_tpu", True),
                patch.object(swa, "current_platform", TpuSRTPlatform()),
                patch.object(
                    swa,
                    "TpuPagedTokenToKVPoolAllocator",
                    TpuPagedTokenToKVPoolAllocator,
                    create=True,
                ),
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

    def test_decode_prealloc_takes_swa_tail_indices_on_host(self):
        """A PD decode preallocation writes its page indices to the host request
        table. Uploaded first, they were read straight back, which on TPU waits
        for the forward queued on the device at every arrival. Only the KV free
        fence makes that wait unnecessary, and only for pages: without it,
        with recurrent state slots, or where a peer writes a state entry that
        is not a window kept in pages, the indices are still uploaded."""
        from sglang.srt.disaggregation.base.conn import StateType
        from sglang.srt.disaggregation.decode import (
            DecodePreallocQueue,
            DecodeReqToTokenPool,
        )
        from sglang.srt.managers.schedule_batch import ReqKvInfo

        page_size, size, length, tail = 4, 1024, 10, 6
        with (
            patch.object(swa, "_is_tpu", True),
            patch.object(swa, "current_platform", TpuSRTPlatform()),
            patch.object(
                swa,
                "TpuPagedTokenToKVPoolAllocator",
                TpuPagedTokenToKVPoolAllocator,
                create=True,
            ),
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
            # "meta" stands in for TPU: an upload works, a read-back raises.
            allocator = swa.SWATokenToKVPoolAllocator(
                size=size,
                size_swa=size,
                page_size=page_size,
                dtype=torch.bfloat16,
                device="meta",
                kvcache=kv_pool,
                need_sort=False,
            )
            table = DecodeReqToTokenPool(
                size=1,
                max_context_len=size,
                device="cpu",
                enable_memory_saver=False,
                pre_alloc_size=0,
            )
            # The state entries the server registered with its peers: its
            # paged window and nothing else.
            kv_args = SimpleNamespace(state_types=[StateType.SWA])
            queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
            queue.req_to_token_pool = table
            queue.tree_cache = None
            queue.kv_manager = SimpleNamespace(kv_args=kv_args)

            def prealloc(allocator=allocator):
                windows = allocator.window_pool_names()
                return queue._alloc_for_decode_prealloc(
                    allocator,
                    req=SimpleNamespace(kv=ReqKvInfo()),
                    fill_len=length,
                    delta_len=length,
                    prefix_len=0,
                    total_prefix_len=0,
                    prefix_indices=None,
                    uses_swa_tail=bool(windows),
                    window_tails=dict.fromkeys(windows, tail),
                )

            # Without the fence the indices are still uploaded: reading them
            # back is the wait that keeps the peer's KV behind the forward.
            self.assertEqual(prealloc().device.type, "meta")
            install_kv_free_fence(
                allocator,
                synchronize_device=lambda: None,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                copies_draft_tail=False,
            )
            kv_loc = prealloc()
            self.assertEqual(kv_loc.device.type, "cpu")
            table.write((1, slice(0, length)), kv_loc)
            # The first call took full pages 1-3 and SWA pages 1-2.
            self.assertEqual(
                table.req_to_token[1, :length].tolist(), list(range(16, 26))
            )
            # Only the live tail is paired with SWA slots.
            self.assertEqual(
                allocator.full_to_swa_index_mapping[kv_loc.long()].tolist(),
                [0, 0, 0, 0, 12, 13, 14, 15, 16, 17],
            )
            # No other state entry counts as kept in pages: beside any of
            # them, one added later included, the indices are still uploaded.
            for state_type in StateType:
                if state_type is not StateType.SWA:
                    with self.subTest(state_type=state_type.value):
                        kv_args.state_types = [StateType.SWA, state_type]
                        self.assertEqual(prealloc().device.type, "meta")
            # Uploaded, they are read back into the host table, which is the
            # wait on TPU ("meta" raises instead).
            kv_args.state_types = [StateType.SWA, StateType.DSV4_REQUEST_STATE]
            with self.assertRaises(NotImplementedError):
                table.write((1, slice(0, length)), prealloc())
            # So are they when the pool keeps its window per request, as a
            # ring or a request window: that travels as SWA too.
            kv_args.state_types = [StateType.SWA]
            for per_request in ("swa_req_ring_size", "request_window"):
                with self.subTest(per_request), patch.object(kv_pool, per_request, 1):
                    self.assertEqual(prealloc().device.type, "meta")
            # The fence holds pages, not a hybrid model's state slots.
            allocator.state = object()
            self.assertEqual(prealloc().device.type, "meta")
            # A server without a window pool registers no state entry, so a
            # peer writes KV pages only: host indices too. Entries the caller
            # does not name, or a window beside a pool that keeps none, upload.
            plain = TpuPagedTokenToKVPoolAllocator(
                size=size,
                page_size=page_size,
                dtype=torch.bfloat16,
                device="meta",
                kvcache=None,
                need_sort=False,
            )
            install_kv_free_fence(
                plain,
                synchronize_device=lambda: None,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                copies_draft_tail=False,
            )
            for state_types, device in (
                ([], "cpu"),
                (None, "meta"),
                ([StateType.SWA], "meta"),
            ):
                with self.subTest(state_types=state_types):
                    kv_args.state_types = state_types
                    self.assertEqual(prealloc(plain).device.type, device)

    def test_swa_host_return_reaches_both_inner_allocators(self):
        """Host-capable SWA wrappers stage tokens and allocation outputs on CPU.

        Rejecting the wrapper uploaded tokens before padding at arbitrary prompt
        lengths. Wrappers with device-resident mappings retain device staging.
        """
        page_size, size = 4, 32
        with (
            get_context().override_server_args(enable_torch_compile=True),
            patch.object(swa, "_is_tpu", True),
            patch.object(swa, "current_platform", TpuSRTPlatform()),
            patch.object(
                swa,
                "TpuPagedTokenToKVPoolAllocator",
                TpuPagedTokenToKVPoolAllocator,
                create=True,
            ),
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


if __name__ == "__main__":
    unittest.main()
