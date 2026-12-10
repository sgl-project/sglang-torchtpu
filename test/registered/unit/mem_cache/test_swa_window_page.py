"""SWA sub-allocator paging finer than the full allocator (swa_page_size).

A hybrid-SWA allocator whose window pool pages at a divisor of the full page
hands out, retires and releases window rows at the window page, so a decoding
request holds about window + 2 window pages instead of whole full pages.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from parameterized import parameterized

from sglang.srt.managers.scheduler_components import invariant_checker
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    WindowPoolStats,
)
from sglang.srt.mem_cache import common
from sglang.srt.mem_cache import kv_cache_configurator as kvc_module
from sglang.srt.mem_cache.allocator import swa as swa_allocator
from sglang.srt.mem_cache.allocator.swa import (
    SWATokenToKVPoolAllocator,
    window_page_size_of,
)
from sglang.srt.mem_cache.common import free_kv_row_segments
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.pool_configurator import SWARequestCapPoolConfigurator
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGE, SWA_PAGE = 16, 4
FULL_TOKENS, SWA_TOKENS = 128, 64


def _allocator(swa_page_size=SWA_PAGE):
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=PAGE))
    pool = SWAKVPool(
        # One spare full page: the paged allocator hands out pages 1..N.
        size=FULL_TOKENS + PAGE,
        size_swa=SWA_TOKENS + PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=8,
        swa_attention_layer_ids=[0, 2],
        full_attention_layer_ids=[1],
        device="cpu",
    )
    return SWATokenToKVPoolAllocator(
        size=FULL_TOKENS,
        size_swa=SWA_TOKENS,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=pool,
        need_sort=False,
        swa_page_size=swa_page_size,
    )


def _i64(*values):
    return torch.tensor(values, dtype=torch.int64)


class TestSWAWindowPage(CustomTestCase):
    def test_window_rows_page_at_the_window_page_through_a_request_lifetime(self):
        alloc = _allocator()
        self.assertEqual(window_page_size_of(alloc), SWA_PAGE)

        # Prefill 10 tokens: one full page, three window pages.
        row = alloc.alloc_extend(
            prefix_lens=_i64(0),
            prefix_lens_cpu=_i64(0),
            seq_lens=_i64(10),
            seq_lens_cpu=_i64(10),
            last_loc=_i64(-1),
            extend_num_tokens=10,
        )
        self.assertEqual(alloc.full_available_size(), FULL_TOKENS - PAGE)
        self.assertEqual(alloc.swa_available_size(), SWA_TOKENS - 3 * SWA_PAGE)

        # Decode to 20 tokens, one token per step.
        for seq_len in range(11, 21):
            out = alloc.alloc_decode(
                seq_lens=_i64(seq_len),
                seq_lens_cpu=_i64(seq_len),
                last_loc=row[-1:].clone(),
            )
            row = torch.cat([row, out])
        self.assertEqual(alloc.full_available_size(), FULL_TOKENS - 2 * PAGE)
        self.assertEqual(alloc.swa_available_size(), SWA_TOKENS - 5 * SWA_PAGE)

        # Each window page holds SWA_PAGE consecutive positions, at offsets
        # equal to the positions' own offsets in it.
        swa = alloc.full_to_swa_index_mapping[row]
        self.assertTrue(bool((swa > 0).all()))
        positions = torch.arange(row.numel())
        self.assertTrue(torch.equal(swa % SWA_PAGE, positions % SWA_PAGE))
        pages = (swa // SWA_PAGE).reshape(-1, SWA_PAGE)
        self.assertTrue(bool((pages == pages[:, :1]).all()))
        self.assertEqual(torch.unique(pages[:, 0]).numel(), 5)

        # Window retirement frees whole window pages inside a full page; the
        # full side keeps the rows.
        alloc.free_swa_segment(row[:8], start_pos=0)
        self.assertEqual(alloc.swa_available_size(), SWA_TOKENS - 3 * SWA_PAGE)
        self.assertEqual(alloc.full_available_size(), FULL_TOKENS - 2 * PAGE)
        self.assertTrue(bool((alloc.full_to_swa_index_mapping[row[:8]] == 0).all()))
        self.assertTrue(bool((alloc.full_to_swa_index_mapping[row[8:]] > 0).all()))
        with self.assertRaises(AssertionError):
            alloc.free_swa_segment(row[8:12], start_pos=6)

        # Release with the retirement cursor inside a full page: the full side
        # goes back once over the whole row, the window side over its live part.
        free_kv_row_segments(alloc, [(row, 0)], window_evicted_seqlen=8)
        self.assertEqual(alloc.full_available_size(), FULL_TOKENS)
        self.assertEqual(alloc.swa_available_size(), SWA_TOKENS)

        # A resize keeps each side on its own page.
        alloc.resize(
            SimpleNamespace(full_max_total_num_tokens=64, swa_max_total_num_tokens=32)
        )
        self.assertEqual(alloc.full_attn_allocator.num_pages, 64 // PAGE)
        self.assertEqual(alloc.swa_attn_allocator.num_pages, 32 // SWA_PAGE)

    def test_decode_checks_both_sides_before_taking_a_page(self):
        """A request crosses a window page without crossing a full page: the
        capacity check counts that window page, and a decode the window side
        cannot serve takes no full page either."""
        alloc = _allocator()
        rows = alloc.alloc_extend(
            prefix_lens=_i64(0, 0),
            prefix_lens_cpu=_i64(0, 0),
            seq_lens=_i64(16, 4),
            seq_lens_cpu=_i64(16, 4),
            last_loc=_i64(-1, -1),
            extend_num_tokens=20,
        )
        # Fill the window pool: 5 pages hold the two prompts, 11 more are taken.
        filler = alloc.swa_attn_allocator.alloc(alloc.swa_available_size())
        self.assertEqual(alloc.swa_available_size(), 0)
        full_before = alloc.full_available_size()
        # Next tokens: position 16 opens a full and a window page, position 4
        # a window page only.
        requests = [
            SimpleNamespace(kv=SimpleNamespace(kv_committed_len=16)),
            SimpleNamespace(kv=SimpleNamespace(kv_committed_len=4)),
        ]
        cache = SimpleNamespace(supports_prefix_sharing=lambda: False)
        self.assertFalse(
            alloc.check_decode_capacity(
                num_tokens=PAGE, tree_cache=cache, requests=requests
            )
        )
        out = alloc.alloc_decode(
            seq_lens=_i64(17, 5),
            seq_lens_cpu=_i64(17, 5),
            last_loc=torch.stack([rows[15], rows[19]]),
        )
        self.assertIsNone(out)
        self.assertEqual(alloc.full_available_size(), full_before)
        alloc.swa_attn_allocator.free(filler)
        self.assertTrue(
            alloc.check_decode_capacity(
                num_tokens=PAGE, tree_cache=cache, requests=requests
            )
        )

    def test_decode_eviction_asks_each_pool_for_its_own_crossings(self):
        """The decode take evicts a window page per window crossing and a full
        page per full crossing, not a full page per request in both pools."""
        alloc = _allocator()
        rows = alloc.alloc_extend(
            prefix_lens=_i64(0, 0),
            prefix_lens_cpu=_i64(0, 0),
            seq_lens=_i64(16, 4),
            seq_lens_cpu=_i64(16, 4),
            last_loc=_i64(-1, -1),
            extend_num_tokens=20,
        )
        alloc.swa_attn_allocator.alloc(alloc.swa_available_size())
        demands = []
        cache = SimpleNamespace(
            supports_prefix_sharing=lambda: True, evict_for_alloc=demands.append
        )
        rooms = []
        storage = StaticKVStorage(None, alloc)
        # Position 16 opens a full and a window page, position 4 a window page.
        storage.take_decode(
            rows=None,
            seq_lens=_i64(17, 5),
            seq_lens_cpu=_i64(17, 5),
            last_loc=torch.stack([rows[15], rows[19]]),
            make_room=rooms.append,
            tree_cache=cache,
        )
        self.assertEqual(rooms, [])
        (demand,) = demands
        self.assertEqual(demand.full_tokens, PAGE)
        self.assertEqual(
            dict(demand.window_tokens),
            {name: 2 * SWA_PAGE for name in alloc.window_pool_names()},
        )

    @parameterized.expand(
        [
            ("free_of_one_slot", 0, lambda alloc, row: alloc.free(row[:1])),
            (
                "segment_of_one_slot",
                0,
                lambda alloc, row: alloc.free_segment(row[:1], start_pos=0),
            ),
            (
                "segment_after_retirement",
                8,
                lambda alloc, row: alloc.free_segment(row, start_pos=0),
            ),
        ]
    )
    def test_freeing_a_full_page_returns_all_its_window_peers(
        self, _name, retired, free
    ):
        """free() and free_segment() return the whole full page a slot
        touches, so the window side returns every window peer in it, once,
        also when retirement already returned some of them."""
        alloc = _allocator()
        row = alloc.alloc_extend(
            prefix_lens=_i64(0),
            prefix_lens_cpu=_i64(0),
            seq_lens=_i64(16),
            seq_lens_cpu=_i64(16),
            last_loc=_i64(-1),
            extend_num_tokens=16,
        )
        alloc.free_swa_segment(row[:retired], start_pos=0)
        free(alloc, row)
        self.assertEqual(alloc.full_available_size(), FULL_TOKENS)
        self.assertEqual(alloc.swa_available_size(), SWA_TOKENS)
        self.assertTrue(bool((alloc.full_to_swa_index_mapping[row] == 0).all()))

    @parameterized.expand(
        [
            ("finer_window_page", SWA_PAGE, PAGE, PAGE, 3 * SWA_PAGE),
            (
                "equal_pages_narrower_checker_page",
                None,
                SWA_PAGE,
                3 * SWA_PAGE,
                3 * SWA_PAGE,
            ),
        ]
    )
    def test_invariant_census_counts_window_rows_at_the_window_page(
        self, _name, swa_page_size, checker_page, full_want, window_want
    ):
        """The busy-pool check counts a request's window rows at the window
        page: a 10-token row holds 12 window slots, not a full page of 16.
        With equal pages it keeps its own page, which under TPU DCP is the
        configured page, narrower than the widened allocator page."""
        kv = SimpleNamespace(
            kv_allocated_len=10,
            cache_protected_len=0,
            get_evicted_seqlen=lambda sub_pool: 0,
            window_dead_lo=lambda page_size: 0,
        )
        req = SimpleNamespace(rid="r", kv=kv, beam_group=None)
        checker = SchedulerInvariantChecker.__new__(SchedulerInvariantChecker)
        checker.page_size = checker_page
        checker.token_to_kv_pool_allocator = _allocator(swa_page_size)
        with mock.patch.object(
            SchedulerInvariantChecker,
            "_requests_owning_rows",
            lambda self: [req],
        ):
            full, window = checker._get_total_uncached_sizes(("swa",))
        self.assertEqual(full, full_want)
        self.assertEqual(window, {"swa": window_want})

    def test_dcp_window_check_is_exact_for_a_finer_window_page(self):
        """Rows of a window pool paged finer than the full one are not
        DCP-widened, so the window check reports one missing window page
        instead of allowing DCP page slack."""
        checker = SchedulerInvariantChecker.__new__(SchedulerInvariantChecker)
        checker.page_size = PAGE
        checker.token_to_kv_pool_allocator = _allocator()
        checker.tree_cache = SimpleNamespace(window_protected_size=lambda sub_pool: 0)
        checker.pool_stats_observer = SimpleNamespace(
            session_held_window_tokens=lambda sub_pool: 0
        )
        dcp = SimpleNamespace(dcp_shards_every_kv_pool=lambda: True)
        with (
            mock.patch.object(invariant_checker, "current_platform", dcp),
            mock.patch.object(
                invariant_checker,
                "get_parallel",
                lambda: SimpleNamespace(dcp_enabled=True),
            ),
        ):
            for missing, leak in ((0, False), (SWA_PAGE, True)):
                window = WindowPoolStats(
                    name="swa",
                    sub_pool="swa",
                    capacity=SWA_TOKENS,
                    available_size=SWA_TOKENS - missing,
                    evictable_size=0,
                    num_used=missing,
                    token_usage=0.0,
                )
                self.assertEqual(checker._check_window_pool(window)[0], leak)

    def test_tpu_slot_set_free_clears_the_whole_window_page(self):
        """The TPU branch frees window pages by slot; a partial slot set must
        clear every slot mapped into the pages it returns, or a later free of
        the full page returns a window page twice."""
        alloc = _allocator()
        row = alloc.alloc_extend(
            prefix_lens=_i64(0),
            prefix_lens_cpu=_i64(0),
            seq_lens=_i64(16),
            seq_lens_cpu=_i64(16),
            last_loc=_i64(-1),
            extend_num_tokens=16,
        )
        with mock.patch.object(swa_allocator, "_is_tpu", True):
            alloc.free_swa(row[:1])
            self.assertEqual(alloc.swa_available_size(), SWA_TOKENS - 3 * SWA_PAGE)
            self.assertTrue(
                bool((alloc.full_to_swa_index_mapping[row[:SWA_PAGE]] == 0).all())
            )
            alloc.free(row[:1])
        self.assertEqual(alloc.full_available_size(), FULL_TOKENS)
        self.assertEqual(alloc.swa_available_size(), SWA_TOKENS)

    @parameterized.expand([("retired", 24, 0), ("dead_floor", 0, 32)])
    def test_trimmed_tail_returns_the_window_pages_past_the_owned_end(
        self, _name, retired, dead_lo
    ):
        """A release whose owned end stops inside a full page (strip-thinking
        trims the output) gives back the full page with the owned rows, the
        window pages past the owned end separately, and nothing twice: with
        retirement behind the owned end, and with nothing retired but the dead
        floor past it."""
        self._check_trimmed_tail(retired, dead_lo)

    def _check_trimmed_tail(self, retired, dead_lo):
        alloc = _allocator()
        row = alloc.alloc_extend(
            prefix_lens=_i64(0),
            prefix_lens_cpu=_i64(0),
            seq_lens=_i64(40),
            seq_lens_cpu=_i64(40),
            last_loc=_i64(-1),
            extend_num_tokens=40,
        )
        requests = ReqToTokenPool(
            size=2, max_context_len=64, device="cpu", enable_memory_saver=False
        )
        requests.req_to_token[0, :40] = row.to(requests.req_to_token.dtype)
        alloc.free_swa_segment(row[:retired], start_pos=0)
        evicted = retired

        def free_kv_row(kv, ranges):
            free_kv_row_segments(
                alloc,
                [(requests.req_to_token[0, a:b].to(torch.int64), a) for a, b in ranges],
                window_evicted_seqlen=evicted,
            )

        kv = SimpleNamespace(
            req_pool_idx=0,
            cache_protected_len=0,
            get_evicted_seqlen=lambda sub_pool: evicted,
            window_dead_lo=lambda page_size: dead_lo,
        )
        cache = SimpleNamespace(
            logical_page_size=PAGE,
            token_to_kv_pool_allocator=alloc,
            req_to_token_pool=requests,
            free_kv_row=free_kv_row,
        )
        # Owned end 26: the row's release, then the over-allocated tail.
        free_kv_row(kv, [(0, 26)])
        with (
            mock.patch.object(
                common,
                "get_spec",
                lambda: SimpleNamespace(speculative_algorithm=None),
            ),
            mock.patch.object(
                common,
                "get_serving",
                lambda: SimpleNamespace(strip_thinking_cache=True),
            ),
        ):
            common._release_overallocated_kv_indices(
                SimpleNamespace(kv=kv), 26, 40, cache
            )
        self.assertEqual(alloc.full_available_size(), FULL_TOKENS)
        self.assertEqual(alloc.swa_available_size(), SWA_TOKENS)

    def test_window_page_is_the_platform_answer_for_the_backend_pair(self):
        """The window page comes from SRTPlatform.swa_window_page_size, asked
        with the configured (prefill, decode) backends. The base platform must
        keep the full page: a finer default would page the window pool of a
        backend that reads one mapping slot per full page (the in-tree TPU RPA
        backend) and serve it wrong window KV."""
        calls = []

        def swa_window_page_size(*, attention_backends, full_page_size):
            calls.append((attention_backends, full_page_size))
            return full_page_size // 4

        configurator = object.__new__(kvc_module.KVCacheConfigurator)
        with (
            mock.patch.object(
                kvc_module,
                "current_platform",
                SimpleNamespace(swa_window_page_size=swa_window_page_size),
            ),
            mock.patch.object(
                kvc_module, "attention_backends", lambda: ("prefill", "decode")
            ),
            mock.patch.object(
                kvc_module, "get_schedule", lambda: SimpleNamespace(page_size=PAGE)
            ),
            mock.patch.object(
                kvc_module.KVCacheConfigurator,
                "swa_widening",
                new_callable=mock.PropertyMock,
                return_value=4,
            ),
        ):
            self.assertEqual(configurator.swa_alloc_page_size, PAGE)
        self.assertEqual(calls, [(("prefill", "decode"), 4 * PAGE)])
        self.assertEqual(
            SRTPlatform.swa_window_page_size(
                None, attention_backends=("prefill", "decode"), full_page_size=64
            ),
            64,
        )
        # The base platform waives P/D under no transfer backend.
        self.assertFalse(
            SRTPlatform.swa_window_page_pd_transfer(None, transfer_backend="custom")
        )

    @parameterized.expand(
        [
            # A 24-token window kept at 16-token tree pages: two pages, plus one.
            ("radix_on", True, PAGE, 2 * PAGE + PAGE),
            ("radix_off", False, SWA_PAGE, 24 + SWA_PAGE),
        ]
    )
    def test_prefill_budget_checkpoint_headroom_follows_window_retirement(
        self, _name, shares_prefixes, checkpoint_page, headroom
    ):
        """Chunk checkpoints retire window rows at the tree page while a radix
        tree caches them and at the window page otherwise; a continuation cap
        or reservation short of what a checkpoint keeps admits a chunk the
        window pool cannot hold ("Prefill out of memory"). A request's own
        allocation and decode retirement stay at the window page."""
        tree = SimpleNamespace(
            supports_prefix_sharing=lambda: shares_prefixes, sliding_window_size=24
        )
        budget = SWAPrefillBudget(_allocator(), tree)
        self.assertEqual(budget.window_page_size, SWA_PAGE)
        self.assertEqual(budget.checkpoint_page_size, checkpoint_page)
        with mock.patch.object(
            SWAPrefillBudget,
            "remaining_window_tokens",
            new_callable=mock.PropertyMock,
            # One row short of two pages past the checkpoint headroom.
            return_value=headroom + 2 * PAGE - 1,
        ):
            self.assertEqual(budget._continuation_chunk_cap(), PAGE)
        offsets = []
        for continuation in (False, True):
            budget.swa_offset = 0
            budget.reserve(PAGE, 1, is_chunked_continuation=continuation)
            offsets.append(budget.swa_offset)
        self.assertEqual(offsets[1] - offsets[0], headroom - (24 + SWA_PAGE))

    def test_prefill_budget_equal_pages_skip_the_prefix_sharing_query(self):
        tree = SimpleNamespace(sliding_window_size=24)
        budget = SWAPrefillBudget(_allocator(swa_page_size=None), tree)
        self.assertEqual(budget.window_page_size, PAGE)
        self.assertEqual(budget.checkpoint_page_size, PAGE)

    def test_window_page_must_divide_the_full_page(self):
        self.assertEqual(window_page_size_of(_allocator(swa_page_size=None)), PAGE)
        with self.assertRaises(AssertionError):
            _allocator(swa_page_size=6)

    def test_request_cap_rows_count_widened_locations(self):
        """The cap counts allocator locations; under TPU DCP one per-rank SWA row
        stands for dcp of them, so the pool needs cap / dcp rows, rounded up to
        the page multiple the pool sizing floors to."""
        configurator = SWARequestCapPoolConfigurator.__new__(
            SWARequestCapPoolConfigurator
        )
        configurator._swa_cap = 10_000
        configurator._swa_widening = 4
        configurator._swa_row_align_pages = 1
        self.assertEqual(configurator._swa_cap_rows(512), 2560)
        configurator._swa_widening = 1
        self.assertEqual(configurator._swa_cap_rows(512), 10_240)
        # TPU floors the pool to 8 pages; the cap rounds up to that multiple.
        configurator._swa_widening = 4
        configurator._swa_row_align_pages = 8
        self.assertEqual(configurator._swa_cap_rows(512), 4096)

    @staticmethod
    def _check_finer_page(
        radix_off=True,
        algorithm=None,
        streaming=False,
        pd="null",
        pd_waived=False,
        checksum=False,
        decode_radix=False,
        decode_offload=False,
        role_switch=False,
        retraction_backup="none",
        padded=False,
        swa_page=512,
        widening=4,
        prefill_aware=False,
        **memory,
    ):
        memory = {
            "disable_radix_cache": radix_off,
            "enable_hierarchical_cache": False,
            "enable_lmcache": False,
            "enable_flexkv": False,
            "enable_unified_cache_external_linker": False,
            "enable_session_radix_cache": False,
            "radix_cache_backend": None,
            **memory,
        }
        with mock.patch.multiple(
            kvc_module,
            get_disagg=lambda: SimpleNamespace(
                disaggregation_mode=pd,
                disaggregation_transfer_backend="custom",
                disaggregation_enable_kv_checksum=checksum,
                disaggregation_decode_enable_radix_cache=decode_radix,
                disaggregation_decode_enable_offload_kvcache=decode_offload,
                enable_pd_role_switch=role_switch,
                disaggregation_decode_retraction_backup=retraction_backup,
            ),
            current_platform=SimpleNamespace(
                swa_window_page_pd_transfer=lambda *, transfer_backend: (
                    pd_waived and transfer_backend == "custom"
                )
            ),
            is_cp_sharded_padded=lambda: padded,
            get_memory=lambda: SimpleNamespace(**memory),
            get_spec=lambda: SimpleNamespace(speculative_algorithm=algorithm),
            get_serving=lambda: SimpleNamespace(enable_streaming_session=streaming),
        ):
            configurator = object.__new__(kvc_module.KVCacheConfigurator)
            configurator.model = SimpleNamespace(
                is_prefill_aware_swa=lambda: prefill_aware
            )
            with mock.patch.object(
                kvc_module.KVCacheConfigurator,
                "swa_widening",
                new_callable=mock.PropertyMock,
                return_value=widening,
            ):
                configurator._check_finer_swa_page(swa_page)

    @parameterized.expand(
        [
            ("radix_off", {}),
            ("radix_on", {"radix_off": False}),
            ("prefill_aware_radix_off", {"prefill_aware": True}),
            ("pd_prefill_waived", {"pd": "prefill", "pd_waived": True}),
            ("pd_decode_waived", {"pd": "decode", "pd_waived": True}),
        ]
    )
    def test_finer_window_page_accepts_radix_and_waived_pd(self, _name, kwargs):
        """The unified radix tree serves a finer page, and so does P/D over a
        transfer backend the platform waives."""
        self._check_finer_page(**kwargs)

    @parameterized.expand(
        [
            (
                "hierarchical_cache",
                {"radix_off": False, "enable_hierarchical_cache": True},
                "--enable-hierarchical-cache",
            ),
            (
                "radix_cache_backend",
                {"radix_off": False, "radix_cache_backend": "custom"},
                "--radix-cache-backend",
            ),
            ("speculative", {"algorithm": "EAGLE"}, "speculative decoding"),
            ("streaming", {"streaming": True}, "--enable-streaming-session"),
            ("pd_not_waived", {"pd": "decode"}, "P/D over"),
            (
                "pd_checksum",
                {"pd": "prefill", "pd_waived": True, "checksum": True},
                "--disaggregation-enable-kv-checksum",
            ),
            (
                "pd_decode_radix",
                {"pd": "decode", "pd_waived": True, "decode_radix": True},
                "--disaggregation-decode-enable-radix-cache",
            ),
            (
                "pd_decode_radix_on_prefill",
                {"pd": "prefill", "pd_waived": True, "decode_radix": True},
                "--disaggregation-decode-enable-radix-cache",
            ),
            (
                "pd_decode_offload",
                {"pd": "decode", "pd_waived": True, "decode_offload": True},
                "--disaggregation-decode-enable-offload-kvcache",
            ),
            (
                "pd_role_switch",
                {"pd": "prefill", "pd_waived": True, "role_switch": True},
                "--enable-pd-role-switch",
            ),
            (
                "pd_host_pool_backup",
                {"pd": "decode", "pd_waived": True, "retraction_backup": "host_pool"},
                "retraction-backup other than none",
            ),
            (
                "pd_unset_backup",
                {"pd": "decode", "pd_waived": True, "retraction_backup": None},
                "retraction-backup other than none",
            ),
            (
                "prefill_aware_radix_on",
                {"radix_off": False, "prefill_aware": True},
                "prefill-aware SWA model",
            ),
            ("cp_padded", {"padded": True}, "CP-sharded padded"),
            ("unaligned", {"swa_page": 514}, "multiple of the DCP widening 4"),
        ]
    )
    def test_finer_window_page_refuses_what_it_does_not_handle(
        self, _name, kwargs, message
    ):
        with self.assertRaisesRegex(ValueError, message):
            self._check_finer_page(**kwargs)


if __name__ == "__main__":
    unittest.main()
