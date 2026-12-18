# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the DeepSeek-V4.1 host KV tier (SGLANG_TPU_DSV41_HICACHE).

A CPU model of raiden stands in for the DMA engine: a block is one dim-0 row of
each tensor a manager wraps, and a copy writes those tensors in place, as raiden
writes the device memory it registered.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import unittest
import zlib
from array import array
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import resolution_hooks
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.pool_host import base as pool_host_base
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of
from sglang_tpu import tpu_dma_hicache, tpu_platform
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
from sglang_tpu.compilation.kv_handback import KVHandback
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import hicache
from sglang_tpu.models.deepseek_v41 import hooks as dsv41_hooks
from sglang_tpu.models.deepseek_v41.memory_pool import DSV41TPUTokenToKVPool
from sglang_tpu.tpu_platform import TpuSRTPlatform

RATIOS = [0, 0] + [2] * 18 + [1] * 20
KV_SOURCES = [2, 8, 14, 20]
PAGE = 256
FULL_SIZE = 16 * PAGE


class _Future:
    def is_ready(self):
        return True

    def ok(self):
        return True


class _CpuRaiden:
    """raiden ``KVCacheManager`` on CPU: ``host_blocks`` host rows per tensor;
    ``d2h`` / ``h2d`` copy runs of (src block, dst block, block count). It holds
    detached aliases, as raiden holds raw device pointers: a tensor re-pointed to
    new memory (``set_``, as torch_tpu's ``copy_`` of an undonated output) leaves
    it on the old memory."""

    managers: list = []

    def __init__(self, tensors, host_blocks):
        self.tensors = [t.detach() for t in tensors]
        self.host = [
            torch.zeros((host_blocks, *t.shape[1:]), dtype=t.dtype) for t in tensors
        ]
        self.calls = []
        _CpuRaiden.managers.append(self)

    def d2h(self, src, dst, sizes):
        self.calls.append(("d2h", list(src), list(dst), list(sizes)))
        for t, h in zip(self.tensors, self.host):
            for s, d, n in zip(src, dst, sizes):
                h[d : d + n] = t[s : s + n]
        return _Future()

    def h2d(self, src, dst, sizes):
        self.calls.append(("h2d", list(src), list(dst), list(sizes)))
        for t, h in zip(self.tensors, self.host):
            for s, d, n in zip(src, dst, sizes):
                t[d : d + n] = h[s : s + n]
        return _Future()

    def read_block_bytes(self, layer, block):
        return self.host[layer][block].contiguous().numpy().tobytes()


def _make_pool(stack: ExitStack) -> DSV41TPUTokenToKVPool:
    """The serving layout: request-window SWA (encoder replay), sources
    {1: [20], 2: [2, 8, 14]}. The override unwinds with ``stack``, after every
    override entered on top of it."""
    stack.enter_context(
        get_context().override_server_args(
            page_size=PAGE,
            enable_encoder_swa_bounded_replay=True,
            chunked_prefill_size=1024,
        )
    )
    return DSV41TPUTokenToKVPool(
        max_num_reqs=4,
        num_req_slots=5,
        swa_size=8192,
        c4_size=0,
        c128_size=0,
        c4_state_pool_size=0,
        c128_state_pool_size=0,
        page_size=PAGE,
        swa_page_size=PAGE,
        sliding_window=128,
        dtype=torch.bfloat16,
        c4_state_dtype=torch.float32,
        c128_state_dtype=torch.float32,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        indexer_head_dim=128,
        layer_num=len(RATIOS),
        device="cpu",
        enable_memory_saver=False,
        compression_ratios=RATIOS,
        start_layer=0,
        end_layer=len(RATIOS),
        kv_source_layers=KV_SOURCES,
        full_size=FULL_SIZE,
    )


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32) if t.dtype == torch.float32 else t


def _page_rows(spec, pages) -> torch.Tensor:
    rows = spec.rows_per_page
    return torch.cat([torch.arange(p * rows, (p + 1) * rows) for p in pages])


def _fill_pages(pool, pages, seed: int) -> None:
    """Random bits on ``pages`` of every FULL-page tensor (fp32 kept finite)."""
    gen = torch.Generator().manual_seed(seed)
    for spec in hicache.page_tensors(pool):
        t = spec.tensor()
        rows = _page_rows(spec, pages)
        shape = (len(rows), *t.shape[1:])
        if t.dtype == torch.int32:
            values = torch.randint(-(2**31), 2**31 - 1, shape, generator=gen)
        else:
            values = torch.randn(shape, generator=gen)
        t[rows] = values.to(t.dtype)


def _snapshot(pool, pages) -> list[torch.Tensor]:
    return [
        _bits(spec.tensor()[_page_rows(spec, pages)]).clone()
        for spec in hicache.page_tensors(pool)
    ]


def _greedy(pool, page_ids, first_token: int, steps: int = 8) -> list[int]:
    """A toy greedy decoder whose every step depends on all bits of the prefix
    pages of all FULL-page tensors, in page order."""
    digest = 0
    for spec in hicache.page_tensors(pool):
        for i, page in enumerate(page_ids):
            rows = _bits(spec.tensor()[_page_rows(spec, [page])]).contiguous()
            digest = zlib.crc32(rows.numpy().tobytes(), digest ^ i)
    out, token = [], first_token
    for step in range(steps):
        token = (digest * 2654435761 + token * 40503 + step) % 129280
        out.append(token)
    return out


class _HiCacheTestBase(CustomTestCase):
    def setUp(self):
        _CpuRaiden.managers = []
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(
            patch.object(hicache, "_make_manager", side_effect=_CpuRaiden)
        )
        self.stack.enter_context(
            patch.dict(
                tpu_dma_hicache._ENGINES,
                {hicache.DSV41_RAIDEN_ENGINE: hicache._raiden_engine},
            )
        )
        self.stack.enter_context(
            patch.object(
                pool_host_base,
                "available_host_memory_bytes",
                return_value=(1 << 34)
                + pool_host_base.HICACHE_HOST_MEMORY_RESERVE_BYTES,
            )
        )
        self.pool = _make_pool(self.stack)


class TestPageTensors(_HiCacheTestBase):
    def test_host_bytes_per_token_match_the_pool_budget_without_swa(self):
        """A host page holds exactly the kv_source bytes the pool budgets per
        FULL token (1,620 B at sources {1: [20], 2: [2, 8, 14]})."""
        specs = hicache.page_tensors(self.pool)
        self.assertEqual(len(specs), 12)
        self.assertEqual(
            sorted({(s.rows_per_page, s.row_bytes()) for s in specs}),
            [(33, 512), (66, 512), (128, 4), (128, 512), (256, 4), (256, 512)],
        )
        budget = DSV41TPUTokenToKVPool.bytes_per_full_token(
            swa_ratio=0,
            bytes_per_swa_token=0,
            sources_by_ratio={1: [20], 2: [2, 8, 14]},
        )
        self.assertEqual(hicache.page_bytes(specs), 405 * 1024)
        self.assertEqual(hicache.page_bytes(specs) / PAGE, budget)
        # Every pool tensor a page id addresses, and nothing request-scoped.
        state_ids = {id(t) for t in self.pool.get_state()}
        self.assertTrue(all(id(s.tensor()) in state_ids for s in specs))
        swa_ids = {id(t) for t in self.pool._swa_storage().kv_buffer}
        self.assertFalse(swa_ids & {id(s.tensor()) for s in specs})
        self.assertIsNone(self.pool.swa_kv_pool)
        self.assertIsNotNone(self.pool.request_window)

    def test_segments_coalesce_runs_on_both_sides_only(self):
        src, dst, sizes = hicache._segments([3, 4, 5, 9, 10], [7, 8, 2, 3, 4], 33)
        self.assertEqual(src, [99, 165, 297])
        self.assertEqual(dst, [231, 66, 99])
        self.assertEqual(sizes, [66, 33, 66])
        covered_src = [r for s, n in zip(src, sizes) for r in range(s, s + n)]
        covered_dst = [r for d, n in zip(dst, sizes) for r in range(d, d + n)]
        self.assertEqual(
            list(zip(covered_src, covered_dst)),
            [
                (s * 33 + r, d * 33 + r)
                for s, d in zip([3, 4, 5, 9, 10], [7, 8, 2, 3, 4])
                for r in range(33)
            ],
        )


class TestRoundTrip(_HiCacheTestBase):
    def _engine(self, host_pages=8):
        return hicache.DSV41RaidenKVTransfer(self.pool, host_pages)

    def test_host_hit_restores_hbm_bytes_on_all_twelve_tensors(self):
        """Pages backed up, overwritten, and loaded into other device pages read
        back bitwise; pages outside the copy are untouched."""
        engine = self._engine()
        self.assertEqual(len(engine.groups), 6)
        src = [3, 4, 9]
        _fill_pages(self.pool, list(range(1, hicache.full_pages(self.pool))), seed=1)
        expected = _snapshot(self.pool, src)
        engine.backup(src, [5, 6, 0]).synchronize()
        _fill_pages(self.pool, src, seed=2)  # the freed pages are reused
        dst = [12, 2, 13]
        others = [p for p in range(1, hicache.full_pages(self.pool)) if p not in dst]
        untouched = _snapshot(self.pool, others)
        engine.load([5, 6, 0], dst).synchronize()
        for got, want in zip(_snapshot(self.pool, dst), expected):
            self.assertTrue(torch.equal(got, want))
        for got, want in zip(_snapshot(self.pool, others), untouched):
            self.assertTrue(torch.equal(got, want))

    def test_empty_page_list_issues_no_copy(self):
        """raiden reads an empty list as the whole buffer."""
        engine = self._engine()
        for manager in _CpuRaiden.managers:
            manager.calls.clear()  # the boot row check's copy of page 0
        engine.backup([], [])
        engine.load([], [])
        self.assertFalse(any(m.calls for m in _CpuRaiden.managers))

    def test_refuses_a_copy_once_the_pool_swapped_a_bound_tensor(self):
        engine = self._engine()
        state = self.pool.get_state()
        spec = engine.specs[0]
        index = next(i for i, t in enumerate(state) if t is spec.tensor())
        state[index] = state[index].clone()
        self.pool.set_state(state)
        with self.assertRaisesRegex(RuntimeError, spec.name):
            engine.load([1], [2])

    def test_kv_handback_writes_bound_tensors_in_place(self):
        """While the engine holds the twelve tensors the hand-back copies into
        them (raiden keeps their device memory) and still swaps the rest."""
        engine = self._engine()
        bound = {id(t) for t in engine._bound}
        handback = KVHandback(self.pool, lean=False, defer_drop=False)
        state = self.pool.get_state()
        updates = [t.clone() + 1 if t.is_floating_point() else t + 1 for t in state]
        swapped_ids = [id(u) for u in updates]
        handback(state, updates)
        del state
        after = self.pool.get_state()
        for t, update_id in zip(after, swapped_ids):
            self.assertEqual(id(t) in bound, id(t) != update_id)
        self.assertEqual(handback.copied, 12)
        self.assertEqual(handback.swapped, len(after) - 12)
        engine.load([1], [2])  # still bound

    def test_write_back_raises_once_a_write_left_raidens_memory(self):
        """A step that writes a bound tensor without donating it moves the
        tensor to the step's output while raiden keeps the old memory; the
        tensor object stays the pool's. A write-back then copies stale bytes,
        and its row check must raise rather than let host hits serve them."""
        engine = self._engine()
        _fill_pages(self.pool, [3], seed=1)
        engine.backup([3], [1]).synchronize()
        moved = engine.specs[4]
        moved.tensor().set_(moved.tensor().clone())
        _fill_pages(self.pool, [5], seed=2)
        with self.assertRaisesRegex(RuntimeError, f"row check.*{moved.name} row 0"):
            engine.backup([5], [2])


class TestUnifiedRadixCacheHostHit(_HiCacheTestBase):
    """The tree, the host pool, the controller and the engine end to end:
    an evicted prefix reloaded from the host serves the same greedy tokens as
    the same prefix kept in HBM."""

    def setUp(self):
        super().setUp()
        self.stack.enter_context(
            get_context().override_server_args(
                attention_backend="dsv4",
                tp_size=1,
                pp_size=1,
                dcp_size=1,
                attn_cp_size=1,
                enable_hierarchical_cache=True,
                hicache_io_backend="raiden",
                hicache_write_policy="write_through",
                hicache_mem_layout="page_first_fused",
                hicache_ratio=2.0,
                hicache_size=0,
                hicache_storage_backend=None,
                hicache_host_memory_mode="cache",
                page_size=PAGE,
            )
        )
        self.stack.enter_context(
            get_parallel().override(attn_tp_size=1, attn_dcp_size=1, dcp_enabled=False)
        )
        platform = TpuSRTPlatform()
        self.stack.enter_context(
            patch("sglang.srt.platforms.current_platform", platform)
        )
        self.stack.enter_context(platform.get_hicache_explicit_size_context())
        strategies = [
            hicache.DSV41HiCacheStrategy(),
            *hybrid_pool_assembler._STRATEGIES,
        ]
        self.stack.enter_context(
            patch.object(hybrid_pool_assembler, "_STRATEGIES", strategies)
        )
        self.stack.enter_context(
            patch.object(
                tpu_envs.SGLANG_TPU_DSV41_HICACHE_HOST_TOKENS, "get", lambda: 8 * PAGE
            )
        )
        self.req_pool = ReqToTokenPool(
            size=4, max_context_len=FULL_SIZE, device="cpu", enable_memory_saver=False
        )
        self.alloc = TpuPagedTokenToKVPoolAllocator(
            size=FULL_SIZE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=self.pool,
            need_sort=False,
        )
        params = CacheInitParams(
            req_to_token_pool=self.req_pool,
            token_to_kv_pool_allocator=self.alloc,
            page_size=PAGE,
            disable=False,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
            eviction_policy="lru",
            tree_core_backend="python",
        )
        self.cache = UnifiedRadixCache(params=params)
        server_args = ServerArgs(
            model_path="dummy",
            enable_hierarchical_cache=True,
            hicache_io_backend="raiden",
            page_size=PAGE,
        )
        self.cache.init_hicache(server_args, params)
        self.ctrl = self.cache.cache_controller

    def _prefill(self, tokens, seed):
        """Allocate and write a prompt's pages, then insert it into the tree."""
        loc = self.alloc.alloc(len(tokens))
        pages = (loc[::PAGE] // PAGE).tolist()
        _fill_pages(self.pool, pages, seed=seed)
        key = RadixKey(array("q", tokens))
        self.cache.insert(InsertParams(key=key, value=loc))
        self.ctrl.start_writing()
        self.cache.writing_check()
        return key, pages

    def _serve(self, key):
        """Match ``key``, loading any host part back, and decode from its pages."""
        match = self.cache.match_prefix(MatchPrefixParams(key=key))
        host_hit = match.host_hit_length
        if host_hit:
            self.assertTrue(self.cache.load_back(match.best_match_node))
            self.ctrl.start_loading()
            self.pool.layer_transfer_counter.wait()
            self.cache.loading_check()
            match = self.cache.match_prefix(MatchPrefixParams(key=key))
        loc = self.cache.path_device_indices(match.last_device_node)
        pages = (loc[::PAGE] // PAGE).tolist()
        return host_hit, pages, _greedy(self.pool, pages, first_token=key.token_ids[-1])

    def test_stack_is_the_dsv41_tier(self):
        self.assertIsInstance(self.ctrl, hicache.DSV41TpuDMAHybridCacheController)
        self.assertIs(self.pool.layer_transfer_counter, self.ctrl.layer_done_counter)
        host = self.cache.full_kv_pool_host
        self.assertIsInstance(host, hicache.DSV41TPUDMAHostKVPool)
        self.assertEqual((host.page_num, host.size_per_token), (8, 1620))

    def test_evicted_prefix_reloads_with_identical_greedy_tokens(self):
        prompt = list(range(1000, 1000 + 3 * PAGE))
        key, pages = self._prefill(prompt, seed=11)
        expected = _snapshot(self.pool, pages)
        hbm_hit, hbm_pages, hbm_tokens = self._serve(key)
        self.assertEqual((hbm_hit, hbm_pages), (0, pages))

        # Evict to host, then let another prompt take and overwrite the pages.
        self.cache.evict(EvictParams(num_tokens=len(prompt)))
        self.assertEqual(self.alloc.available_size(), FULL_SIZE)
        other, other_pages = self._prefill(list(range(5000, 5000 + 4 * PAGE)), seed=12)
        self.assertTrue(set(pages) & set(other_pages))

        host_hit, host_pages, host_tokens = self._serve(key)
        self.assertEqual(host_hit, len(prompt))
        self.assertNotEqual(host_pages, pages)
        for got, want in zip(_snapshot(self.pool, host_pages), expected):
            self.assertTrue(torch.equal(got, want))
        self.assertEqual(host_tokens, hbm_tokens)
        stats = self.ctrl.dsv41_stats
        self.assertEqual((stats.loads, stats.load_pages), (1, 3))
        self.assertEqual((stats.writes, stats.write_pages), (2, 7))

    def test_load_waits_for_in_flight_forwards_once_per_round(self):
        class _Fence:
            waits = 0
            stats = SimpleNamespace(dma_reads_immediate=0, dma_reads_deferred=0)

            def wait_for_in_flight(self):
                _Fence.waits += 1

            def after_in_flight(self, issue):
                issue()

        self.ctrl.kv_free_fence = _Fence()
        key, _ = self._prefill(list(range(7, 7 + 2 * PAGE)), seed=3)
        self.assertEqual(_Fence.waits, 0)  # a backup is deferred, not synced
        self.cache.evict(EvictParams(num_tokens=2 * PAGE))
        self.ctrl.start_loading()  # nothing queued
        self.assertEqual(_Fence.waits, 0)
        self._serve(key)
        self.assertEqual(_Fence.waits, 1)


class TestDraftPlan(_HiCacheTestBase):
    def test_dspark_draft_of_a_dsv41_target_gets_no_host_copy(self):
        """Core would make the draft ring a host sidecar, which the tier refuses
        at boot; other targets keep the core plan."""
        from sglang.srt.speculative.base_spec_worker import (
            HiCacheDraftMode,
            HiCacheDraftPlan,
        )

        sidecar = HiCacheDraftPlan(mode=HiCacheDraftMode.SIDECAR, device_pools=(1,))
        runner = SimpleNamespace(
            token_to_kv_pool=self.pool,
            mtp_draft_device_pools=(1,),
            mtp_draft_mamba_pools=(2,),
        )
        worker = SimpleNamespace(target_worker=SimpleNamespace(model_runner=runner))
        plan = hicache.no_draft_host_copy(lambda w: sidecar, worker)
        self.assertEqual(plan.mode, HiCacheDraftMode.NONE)
        self.assertEqual(
            (runner.mtp_draft_device_pools, runner.mtp_draft_mamba_pools), ((), ())
        )
        runner.token_to_kv_pool = object()
        self.assertIs(hicache.no_draft_host_copy(lambda w: sidecar, worker), sidecar)


class TestInstallAndArgs(CustomTestCase):
    def test_flag_off_installs_nothing(self):
        hooks_before = {k: list(v) for k, v in resolution_hooks._HOOKS.items()}
        strategies = list(hybrid_pool_assembler._STRATEGIES)
        with (
            patch.object(hicache, "_installed", False),
            patch.object(tpu_envs.SGLANG_TPU_DSV41_HICACHE, "get", lambda: False),
        ):
            hicache.install()
            self.assertFalse(hicache._installed)
        self.assertNotIn(hicache.DSV41_RAIDEN_ENGINE, tpu_dma_hicache._ENGINES)
        self.assertEqual(hybrid_pool_assembler._STRATEGIES, strategies)
        self.assertEqual(
            {k: list(v) for k, v in resolution_hooks._HOOKS.items()}, hooks_before
        )
        with patch.object(tpu_envs.SGLANG_TPU_DSV41_HICACHE, "get", lambda: False):
            self.assertEqual(dsv41_hooks.hicache_hook_specs(), [])

    def test_offload_gate_accepts_only_the_dsv41_backend_on_a_dma_engine(self):
        def previous(_):
            tpu_platform.validate_kv_offload_pools(
                io_backend=self.io_backend,
                attention_backend=self.backend,
                attention_backends=(),
                use_mla=True,
                hybrid_linear=False,
            )

        cases = (
            ("raiden", "dsv4", None),
            ("torch_tpu", "dsv4", "MLA model"),
            ("raiden", "pallas_tpu_mla", "MLA model"),
        )
        for self.io_backend, self.backend, error in cases:
            with self.subTest(io_backend=self.io_backend, backend=self.backend):
                call = lambda: hicache._allow_dsv41_offload(None, previous)
                if error is None:
                    call()
                else:
                    with self.assertRaisesRegex(ValueError, error):
                        call()
        # The gate is restored after the step.
        with self.assertRaisesRegex(ValueError, "MLA model"):
            tpu_platform.validate_kv_offload_pools(
                io_backend="raiden",
                attention_backend="dsv4",
                attention_backends=(),
                use_mla=True,
                hybrid_linear=False,
            )

    def test_resolution_turns_on_the_tier_with_its_own_host_size(self):
        from sglang.srt.arg_groups.model_override_base import resolving_view

        server_args = ServerArgs(model_path="dummy")
        server_args._resolved_overrides = []
        hicache._resolve_hicache_args(server_args, lambda _: None)
        cfg = resolving_view(server_args)
        self.assertTrue(cfg.enable_hierarchical_cache)
        self.assertEqual(cfg.hicache_io_backend, "raiden")
        self.assertEqual(cfg.hicache_mem_layout, "page_first_fused")
        self.assertEqual(cfg.hicache_write_policy, "write_through")
        # Auto-sizing would refuse the V4.1 pool; the tier sizes itself.
        self.assertIsNone(cfg.hicache_host_memory_fraction)


if __name__ == "__main__":
    unittest.main()
