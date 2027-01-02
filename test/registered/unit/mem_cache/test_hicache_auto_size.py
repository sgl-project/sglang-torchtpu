import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.mem_cache import hicache_auto_size as sizing
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import KVLayerRouter, PlainPoolRouter
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import base
from sglang.srt.mem_cache.pool_host import common as host_common
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.runtime_context import get_context, get_memory
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _leaf(pool):
    """Route a fake leaf pool as its own one sub-pool."""
    pool.start_layer, pool.layer_num = 0, 1
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    return pool


def _windowed(pool):
    """Route a fake pool over its full and sliding-window sub-pool views."""
    pool.layer_router = KVLayerRouter.from_layer_maps(
        pool,
        [
            (IdSpaceKind.FULL, pool.full_kv_pool, {}),
            (IdSpaceKind.SLIDING_WINDOW, pool.swa_kv_pool, {}),
        ],
    )
    return pool


def _hybrid_target():
    """A fake full/SWA target: 128 full slots of 32 bytes, 32 window slots of 32."""
    return _windowed(
        Mock(
            spec=SWAKVPool,
            size=128,
            full_kv_pool=_leaf(
                Mock(
                    size=128,
                    host_capacity_bytes=None,
                    get_kv_size_bytes=Mock(return_value=4096),
                )
            ),
            swa_kv_pool=_leaf(
                Mock(
                    size=32,
                    host_capacity_bytes=None,
                    get_kv_size_bytes=Mock(return_value=1024),
                )
            ),
        )
    )


def _mha_draft():
    """A fake plain draft: 16 slots of 16 bytes."""
    return _leaf(
        Mock(
            spec=MHATokenToKVPool,
            size=16,
            host_capacity_bytes=None,
            get_kv_size_bytes=Mock(return_value=(128, 128)),
        )
    )


def _window_draft():
    """A fake draft whose sidecar follows the target's window slots."""
    leaf = _mha_draft()
    return _windowed(Mock(spec=BaseSWAKVPool, full_kv_pool=leaf, swa_kv_pool=leaf))


def _params(target):
    return CacheInitParams(
        disable=False,
        req_to_token_pool=SimpleNamespace(holds_state_slots=False),
        token_to_kv_pool_allocator=Mock(
            get_kvcache=Mock(return_value=target), storage=None
        ),
        page_size=2,
    )


class _CombinedBudgetPlatform(SRTPlatform):
    """Books every explicitly sized pool of a rank against one snapshot."""

    def get_hicache_explicit_size_context(self):
        return base.host_memory_budget_scope(base.host_memory_budget_plain_hugetlb())


_SIZE = 10_240  # --hicache-size of the fixed-size tests, in bytes


class TestFixedSizeHostShares(CustomTestCase):
    """Pipeline stages split the host budget by what --hicache-size makes them
    build: the size itself, and a sidecar draft beside it where there is one."""

    def _fixed_size(self, swa_fraction=None, size=_SIZE):
        return get_context().override_server_args(
            enable_hierarchical_cache=True,
            hicache_host_memory_fraction=None,
            hicache_size=size / 1e9,
            hicache_swa_fraction=swa_fraction,
        )

    def _stages(self, others, *, nnodes=1, node_rank=0, pp_size=8):
        """Patch a live PP world whose other ranks need ``others`` (per node)."""
        reduce = Mock(
            side_effect=lambda value, op, group: value.add_(
                torch.tensor(others, dtype=torch.int64)
            )
        )
        parallel = SimpleNamespace(
            pp_size=pp_size,
            nnodes=nnodes,
            node_rank=node_rank,
            world_group=SimpleNamespace(cpu_group="world"),
        )
        return reduce, (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "all_reduce", reduce),
            patch.object(sizing, "get_parallel", return_value=parallel),
            patch.object(base, "ranks_per_host", return_value=pp_size // nnodes),
        )

    def test_need_is_the_size_plus_sidecar_drafts_beside_it(self):
        target = _hybrid_target()
        params = _params(target)
        # A window draft holds 16 bytes for each of the target's window slots and
        # a full draft 16 bytes for each of its full slots: 512 and 2048 bytes at
        # one host slot per device slot.
        for swa_fraction, draft, sidecar in (
            # By device bytes every view gets 10240 / 5120 = 2 host slots a slot.
            (None, _window_draft(), 512 * 2),
            (None, _mha_draft(), 2048 * 2),
            # 30% of the size over the window view's 1024 bytes is 3 slots a slot,
            # and the other 70% over the full view's 4096 bytes is 1.75.
            (0.3, _window_draft(), 512 * 3),
            (0.3, _mha_draft(), 2048 * 1.75),
        ):
            with (
                self.subTest(swa_fraction=swa_fraction, draft=type(draft).__name__),
                self._fixed_size(swa_fraction),
            ):
                plan = Mock(mode="sidecar", device_pools=(draft,))
                self.assertAlmostEqual(
                    sizing._fixed_size_need(params, plan), _SIZE + sidecar, delta=1
                )
        with self._fixed_size(0.3):
            # Packed drafts live inside the target pools, within the size.
            for plan in (None, Mock(mode="packed", device_pools=(_window_draft(),))):
                self.assertAlmostEqual(
                    sizing._fixed_size_need(params, plan), _SIZE, delta=1
                )

    def test_last_stage_gets_room_for_its_sidecar_and_the_others_keep_theirs(self):
        """Eight stages of one size, the last with a window sidecar: an equal
        split refuses the sidecar although the host has room; by need all fit."""
        params = _params(_hybrid_target())
        sidecar_plan = Mock(mode="sidecar", device_pools=(_window_draft(),))
        last_need = _SIZE + 1536
        host_need = 7 * _SIZE + last_need
        plain = host_need + 500  # the host holds every stage's pools, barely
        self.assertLess(plain // 8, last_need)
        shares = []
        for plan, need, others in (
            (sidecar_plan, last_need, 7 * _SIZE),
            (None, _SIZE, 6 * _SIZE + last_need),
        ):
            reduce, patches = self._stages([others])
            with (
                self.subTest(need=need),
                self._fixed_size(0.3),
                patches[0],
                patches[1],
                patches[2],
                patches[3],
                patch.object(sizing, "current_platform", _CombinedBudgetPlatform()),
                patch.object(
                    base,
                    "available_host_memory_bytes",
                    return_value=base.HICACHE_HOST_MEMORY_RESERVE_BYTES + plain,
                ),
                sizing.auto_size_hicache(params, plan, enabled=True),
            ):
                reduce.assert_called_once()
                self.assertEqual(reduce.call_args.kwargs["group"], "world")
                share, _ = base._host_memory_budget.get()
                self.assertEqual(share, plain * need // host_need)
                self.assertGreaterEqual(share, need)
                # The pools book the share as before: target pools, then the sidecar.
                for length in (_SIZE, need - _SIZE):
                    if length:
                        booked, free = base.host_memory_preflight([length])
                        self.assertLessEqual(booked, free)
                booked, free = base.host_memory_preflight([share - need + 1])
                self.assertGreater(booked, free)
                shares.append(share)
            self.assertIsNone(base._host_budget_share.get())
            self.assertIsNone(base._host_memory_budget.get())
        self.assertLessEqual(shares[0] + 7 * shares[1], plain)

    def test_equal_needs_are_the_equal_split(self):
        for plain in (0, 1, 7, 83_957, 772_300_000_001, -5):
            for ranks, need in ((8, 62_000_000_000), (3, 1), (1, 17)):
                with (
                    self.subTest(plain=plain, ranks=ranks),
                    patch.object(base, "ranks_per_host", return_value=ranks),
                    patch.object(
                        base,
                        "available_host_memory_bytes",
                        return_value=base.HICACHE_HOST_MEMORY_RESERVE_BYTES + plain,
                    ),
                ):
                    equal = base.host_memory_budget_plain_hugetlb()
                    self.assertEqual(equal, (plain // ranks, 0))
                    with base.host_budget_share_scope(need, ranks * need):
                        self.assertEqual(base.host_memory_budget_plain_hugetlb(), equal)
                    self.assertEqual(base.host_memory_budget_plain_hugetlb(), equal)

    def test_need_is_summed_over_the_ranks_of_this_host_only(self):
        reduce, patches = self._stages([100, 50], nnodes=2, node_rank=1)
        with patches[0], patches[1], patches[2], patches[3]:
            self.assertEqual(sizing._host_need(7), 57)
        sent = reduce.call_args.args[0]
        self.assertEqual(sent.dtype, torch.int64)
        self.assertEqual(reduce.call_args.kwargs["op"], torch.distributed.ReduceOp.SUM)

    def test_no_collective_unless_stages_build_different_pools(self):
        """One collective a rank, and only where needs can differ: a fixed
        --hicache-size under pipeline parallelism."""
        params = _params(_hybrid_target())
        plan = Mock(mode="sidecar", device_pools=(_window_draft(),))
        for name, config, pp_size, live, call_params in (
            ("one stage", {"hicache_size": _SIZE / 1e9}, 1, True, params),
            ("a ratio", {"hicache_ratio": 2.0}, 8, True, params),
            ("no world", {"hicache_size": _SIZE / 1e9}, 8, False, params),
            ("no pools", {"hicache_size": _SIZE / 1e9}, 8, True, None),
        ):
            reduce, patches = self._stages([0], pp_size=pp_size)
            with (
                self.subTest(name),
                get_context().override_server_args(
                    enable_hierarchical_cache=True,
                    hicache_host_memory_fraction=None,
                    **config,
                ),
                patch.object(torch.distributed, "is_initialized", return_value=live),
                patches[1],
                patches[2],
                patches[3],
                patch.object(sizing, "current_platform", SRTPlatform()),
                sizing.auto_size_hicache(call_params, plan, enabled=True),
            ):
                reduce.assert_not_called()
                self.assertIsNone(base._host_budget_share.get())

    def test_share_scope_rejects_a_need_outside_its_host(self):
        for need, host_need in ((0, 8), (9, 8), (-1, 8)):
            with (
                self.subTest(need=need),
                self.assertRaises(ValueError),
                base.host_budget_share_scope(need, host_need),
            ):
                pass


class TestFixedSizeNeedOnRealPools(CustomTestCase):
    """The need is checked against what real host pools book: full/SWA target
    pools sized by --hicache-size, and the window sidecar of a real draft."""

    def _build(self, plan, target, need_patches):
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.kv_cache_builder import maybe_register_hicache_draft
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.server_args import set_global_server_args_for_scheduler
        from sglang.test.tree_slots import tree_slots_of

        server_args = ServerArgs(
            model_path="dummy",
            page_size=4,
            enable_hierarchical_cache=True,
            hicache_io_backend="kernel",
            hicache_mem_layout="page_first",
            hicache_write_policy="write_through",
        )
        set_global_server_args_for_scheduler(server_args)
        requests = ReqToTokenPool(
            size=2, max_context_len=256, device="cpu", enable_memory_saver=False
        )
        allocator = SWATokenToKVPoolAllocator(
            size=256,
            size_swa=64,
            page_size=4,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=target,
            need_sort=False,
        )
        kv_storage_of(requests, allocator).bind_window_retention(8, None)
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=requests,
            token_to_kv_pool_allocator=allocator,
            page_size=4,
            is_eagle=plan is not None,
            tree_slots=tree_slots_of((ComponentType.FULL, ComponentType.SWA), window=8),
            sliding_window_size=8,
        )
        booked = []
        with (
            get_context().override_server_args(
                hicache_host_memory_fraction=None,
                hicache_size=self.size / 1e9,
                hicache_swa_fraction=0.3,
            ),
            need_patches[0],
            need_patches[1],
            need_patches[2],
            need_patches[3],
            patch.object(sizing, "current_platform", _CombinedBudgetPlatform()),
            patch.object(
                base,
                "available_host_memory_bytes",
                return_value=base.HICACHE_HOST_MEMORY_RESERVE_BYTES + self.plain,
            ),
            # Pinning the host buffers needs CUDA; the sizes do not.
            patch.object(host_common, "_cuda_host_register"),
            sizing.auto_size_hicache(params, plan, enabled=True),
        ):
            need = sizing._fixed_size_need(params, plan)
            share, _ = base._host_memory_budget.get()
            cache = UnifiedRadixCache(params)
            cache.init_hicache(server_args, params)
            self.addCleanup(cache.release_host_resources)
            if plan is not None:
                maybe_register_hicache_draft(tree_cache=cache, draft_plan=plan)
            booked.append(share - base._host_memory_budget.get()[0])
        return need, share, booked[0], cache

    size = 4_000_000
    plain = 8 * size + 2_000_000
    # Each host pool rounds up by one padding page: 4 slots of at most 3 layers.
    page_bytes = 4 * 3 * 2 * 2 * 64 * 2

    def _pool(self, swa_layers, full_layers, size, size_swa):
        return SWAKVPool(
            size=size,
            size_swa=size_swa,
            page_size=4,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=64,
            swa_attention_layer_ids=swa_layers,
            full_attention_layer_ids=full_layers,
            device="cpu",
        )

    def test_real_pools_book_the_size_and_the_sidecar_within_the_need(self):
        from sglang.srt.mem_cache.hicache_storage import PoolName
        from sglang.srt.speculative.base_spec_worker import (
            HiCacheDraftMode,
            HiCacheDraftPlan,
        )

        shares = TestFixedSizeHostShares._stages
        # A stage without the draft: its target pools alone, within the size.
        _, patches = shares(self, [7 * self.size])
        need, share, booked, _ = self._build(
            None, self._pool([0, 1], [2], 256, 64), patches
        )
        self.assertEqual(need, self.size)
        self.assertLessEqual(booked, need + 2 * self.page_bytes)
        self.assertGreater(booked, 0.95 * need)
        # The stage with the draft: the sidecar comes on top of the size.
        draft = self._pool([0, 1, 2], [3], 256, 64)
        plan = HiCacheDraftPlan(mode=HiCacheDraftMode.SIDECAR, device_pools=(draft,))
        _, patches = shares(self, [7 * self.size])
        need, share, booked, cache = self._build(
            plan, self._pool([0, 1], [2], 256, 64), patches
        )
        self.assertIn(PoolName.DRAFT_SWA, cache.host_pool_group.entry_map)
        self.assertGreater(need, self.size)
        self.assertGreater(booked, self.size)
        self.assertLessEqual(booked, need + 3 * self.page_bytes)
        self.assertGreater(booked, 0.95 * need)
        # An equal part of this host would not have held it.
        self.assertGreater(booked, self.plain // 8)
        self.assertLessEqual(need, share)


class TestHiCacheAutoSize(CustomTestCase):
    def test_hybrid_target_draft_uses_its_sidecar_slot_capacity(self):
        # EAGLE3 can pair a hybrid target with a plain MHA draft. Full drafts
        # follow full target slots; SWA drafts follow the smaller SWA capacity.
        target = _windowed(
            Mock(
                spec=SWAKVPool,
                size=128,
                full_kv_pool=_leaf(
                    Mock(
                        size=128,
                        host_capacity_bytes=None,
                        get_kv_size_bytes=Mock(return_value=4096),
                    )
                ),
                swa_kv_pool=_leaf(
                    Mock(
                        size=32,
                        host_capacity_bytes=None,
                        get_kv_size_bytes=Mock(return_value=1024),
                    )
                ),
            )
        )
        draft_mha = _leaf(
            Mock(
                spec=MHATokenToKVPool,
                size=16,
                host_capacity_bytes=None,
                get_kv_size_bytes=Mock(return_value=(128, 128)),
            )
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=False),
            token_to_kv_pool_allocator=Mock(
                get_kvcache=Mock(return_value=target), storage=None
            ),
            page_size=2,
        )
        for draft, expected_sidecar_bytes in (
            (draft_mha, 2048),
            (
                _windowed(
                    Mock(
                        spec=BaseSWAKVPool,
                        full_kv_pool=draft_mha,
                        swa_kv_pool=draft_mha,
                    )
                ),
                512,
            ),
        ):
            with self.subTest(
                draft_type=type(draft).__name__, bytes=expected_sidecar_bytes
            ):
                plan = Mock(mode="sidecar", device_pools=(draft,))
                self.assertEqual(
                    sizing._estimate_hicache_bytes(params, plan),
                    4096 + 1024 + expected_sidecar_bytes,
                )

    def test_unified_views_are_sized_from_host_capacity(self):
        """Unified sub-pools answer get_kv_size_bytes with zero (UnifiedKVPool
        logs the shared buffer once) and publish host_capacity_bytes instead,
        the weight the explicit host-size split already uses. An estimate taken
        from get_kv_size_bytes is zero device bytes, and the default ratio then
        divides by it."""
        target = _windowed(
            Mock(
                spec=SWAKVPool,
                size=128,
                full_kv_pool=_leaf(
                    Mock(
                        size=128,
                        host_capacity_bytes=4096,
                        get_kv_size_bytes=Mock(return_value=(0, 0)),
                    )
                ),
                swa_kv_pool=_leaf(
                    Mock(
                        size=32,
                        host_capacity_bytes=1024,
                        get_kv_size_bytes=Mock(return_value=(0, 0)),
                    )
                ),
            )
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=False),
            token_to_kv_pool_allocator=Mock(
                get_kvcache=Mock(return_value=target), storage=None
            ),
            page_size=2,
        )
        self.assertEqual(sizing._estimate_hicache_bytes(params, None), 4096 + 1024)

    def test_explicit_sizing_preserves_default_per_pool_admission(self):
        """The default platform keeps independent admission for explicit sizes."""
        pool = MHATokenToKVPool(
            size=128,
            page_size=2,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        for config in ({"hicache_ratio": 2.0}, {"hicache_size": 16_384 / 1e9}):
            with (
                self.subTest(config=config),
                patch.object(sizing, "current_platform", SRTPlatform()),
                get_context().override_server_args(
                    enable_hierarchical_cache=True,
                    hicache_host_memory_fraction=None,
                    **config,
                ),
                patch.object(base, "ranks_per_host", return_value=4),
                patch.object(
                    base,
                    "available_host_memory_bytes",
                    return_value=base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 20_000 * 4,
                ),
                sizing.auto_size_hicache(None, None, enabled=True),
            ):
                memory = get_memory()

                def build_host():
                    return MHATokenToKVPoolHost(
                        pool.get_device_pool_infos()[0].buffer_info,
                        memory.hicache_ratio,
                        memory.hicache_size,
                        2,
                        "layer_first",
                        pin_memory=False,
                        device="cpu",
                        device_capacity_tokens=pool.size,
                        start_layer=pool.start_layer,
                        end_layer=pool.end_layer,
                    )

                host = build_host()
                self.assertEqual(host.size, 258)
                second = build_host()
                self.assertEqual(second.size, 258)
                self.assertIsNone(base._host_memory_budget.get())
            self.assertIsNone(base._host_memory_budget.get())

    def test_default_ratio_fits_host_budget_and_pools_book_it(self):
        """With only --enable-hierarchical-cache the default ratio shrinks to the
        per-rank budget, pools book one snapshot, and an explicit ratio opts out."""
        pool = MHATokenToKVPool(
            size=128,
            page_size=2,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=False),
            token_to_kv_pool_allocator=Mock(
                get_kvcache=Mock(return_value=pool), storage=None
            ),
            page_size=2,
        )
        rank_budget = 10_000
        # Four ranks per host (e.g. TP8 over two 4-GPU nodes) share what psutil reports.
        host_free = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 4 * rank_budget
        with (
            get_context().override_server_args(enable_hierarchical_cache=True),
            patch.object(base, "ranks_per_host", return_value=4),
            patch.object(base, "available_host_memory_bytes", return_value=host_free),
            sizing.auto_size_hicache(params, None, enabled=True),
        ):
            ratio = get_memory().hicache_ratio
            self.assertLess(ratio, 2.0)
            host = MHATokenToKVPoolHost(
                pool.get_device_pool_infos()[0].buffer_info,
                ratio,
                0,
                2,
                "layer_first",
                pin_memory=False,
                device="cpu",
                device_capacity_tokens=pool.size
                if pool.host_capacity_tokens is None
                else pool.host_capacity_tokens,
                start_layer=pool.start_layer,
                end_layer=pool.end_layer,
                write_back_staging=pool.hicache_write_back_staging,
            )
            self.assertLessEqual(host.size * host.size_per_token, 0.8 * rank_budget)
            with self.assertRaisesRegex(ValueError, "Not enough host memory"):
                MHATokenToKVPoolHost(
                    pool.get_device_pool_infos()[0].buffer_info,
                    ratio,
                    0,
                    2,
                    "layer_first",
                    pin_memory=False,
                    device="cpu",
                    device_capacity_tokens=pool.size
                    if pool.host_capacity_tokens is None
                    else pool.host_capacity_tokens,
                    start_layer=pool.start_layer,
                    end_layer=pool.end_layer,
                    write_back_staging=pool.hicache_write_back_staging,
                )
        self.assertIsNone(base._host_memory_budget.get())

        explicit = ServerArgs(model_path="dummy", hicache_ratio=2.0)
        explicit.resolve_once()
        self.assertIsNone(
            resolution_result(explicit, "hicache_host_memory_fraction", 0.8)
        )

    def test_register_sizeable_pool_enables_custom_pool_and_is_idempotent(self):
        class _CustomDevicePool:
            host_capacity_bytes = None
            start_layer, layer_num = 0, 1

            @property
            def layer_router(self):
                # One sub-pool that is its own view: sized as a leaf pool.
                return PlainPoolRouter(self, IdSpaceKind.FULL)

            def get_kv_size_bytes(self) -> int:
                return 8192

        pool = _CustomDevicePool()
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=False),
            token_to_kv_pool_allocator=Mock(get_kvcache=Mock(return_value=pool)),
            page_size=2,
        )
        with patch.object(sizing, "_SIZEABLE_POOLS", sizing._SIZEABLE_POOLS):
            with self.assertRaisesRegex(
                ValueError, "HiCache auto-sizing does not support _CustomDevicePool"
            ):
                sizing._estimate_hicache_bytes(params, None)

            sizing.register_sizeable_pool(_CustomDevicePool)
            sizing.register_sizeable_pool(_CustomDevicePool)
            self.assertEqual(sizing._SIZEABLE_POOLS.count(_CustomDevicePool), 1)
            self.assertEqual(sizing._estimate_hicache_bytes(params, None), 8192)


if __name__ == "__main__":
    unittest.main()
