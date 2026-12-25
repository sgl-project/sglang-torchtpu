"""Unit tests for the TPU raiden hybrid (full + SWA) KV-offload path.

Covers the hardware-agnostic contracts with fake pools/futures and a CPU model
of raiden (no TPU): the hybrid assembler consults the platform host-pool hook
(the bug that routed TPU hybrid models to the CUDA host pool), each transfer
issues one all-layer DMA per pool and its ack completes only when every pool's
DMA has landed, load-back keeps index tensors host-resident by rewriting the
tree-owned PoolTransfer in place, a transfer with SWA pages but no Full pages
leaves the Full pool's KV untouched, and speculative-decoding draft sidecars
ride the same rounds (draft DMA issued per transfer, reload ack gates on it,
draft device pool wired to the whole-batch counter, host pool picked via the
platform hook).
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import gc
import threading
import unittest
import weakref
from types import SimpleNamespace
from typing import List
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.managers.cache_controller import (
    BatchDoneCounter,
    CacheOperation,
    LayerDoneCounter,
)
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.l2_transfer import L2TransferEngine
from sglang.srt.mem_cache.pool_host.group import HostPoolGroup, PoolEntry
from sglang.srt.platforms import current_platform
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.kv_free_fence import KVFreeFence, fence_hicache_backups
from sglang_tpu.kv_pool_host import (
    TPU_DMA_LAYOUT,
    TpuDMAHostKVPool,
    TpuDMAMambaPoolHost,
)
from sglang_tpu.raiden_transfer import RaidenKVTransfer
from sglang_tpu.tpu_dma_hybrid_cache_controller import (
    TpuDMAHybridCacheController,
)
from sglang_tpu.tpu_platform import TpuSRTPlatform


class _FakeFuture:
    def __init__(self):
        self.ready = False
        self.synchronized = False

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        self.synchronized = True
        self.ready = True


class _FakeHostPool:
    """Records all-layer transfer calls; returns controllable futures."""

    def __init__(self, size_per_token: int = 2, page_size: int = 4):
        self.size_per_token = size_per_token
        self.page_size = page_size
        self.backups = []
        self.loads = []
        self.backup_futures: List[_FakeFuture] = []
        self.load_futures: List[_FakeFuture] = []

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        self.backups.append((device_pool, host_indices, device_indices))
        fut = _FakeFuture()
        self.backup_futures.append(fut)
        return fut

    def load_all_layer(self, device_pool, host_indices, device_indices):
        self.loads.append((device_pool, host_indices, device_indices))
        fut = _FakeFuture()
        self.load_futures.append(fut)
        return fut


class _FakeEntry:
    def __init__(self, name, host_pool, device_pool):
        self.name = name
        self.host_pool = host_pool
        self.device_pool = device_pool
        self.device_indices_from_anchor_fn = None
        self.packed_draft_device_pools = ()
        self.layer_mapper = None
        self.device_translate = None


class _FakeGroup:
    def __init__(self, anchor: _FakeEntry, extra: List[_FakeEntry]):
        self.anchor_entry = anchor
        self.entries = [anchor, *extra]
        self.entry_map = {anchor.name: anchor}
        for entry in extra:
            self.entry_map[entry.name] = entry


def _make_controller() -> TpuDMAHybridCacheController:
    ctrl = object.__new__(TpuDMAHybridCacheController)
    full_pool = _FakeHostPool()
    swa_pool = _FakeHostPool()
    anchor = _FakeEntry(PoolName.KV, full_pool, device_pool=object())
    swa = _FakeEntry(PoolName.SWA, swa_pool, device_pool=object())
    ctrl.mem_pool_host = _FakeGroup(anchor, [swa])
    ctrl.io_backend = "raiden"
    ctrl.write_queue = []
    ctrl.load_queue = []
    ctrl.ack_write_queue = []
    ctrl.ack_load_queue = []
    ctrl.layer_done_counter = BatchDoneCounter()
    ctrl.kv_storage = None
    return ctrl


def _op(n_kv: int = 8, n_swa: int = 4) -> CacheOperation:
    return CacheOperation(
        torch.arange(n_kv, dtype=torch.int64),
        torch.arange(n_kv, dtype=torch.int64),
        node_id=1,
        pool_transfers=[
            PoolTransfer(
                name=PoolName.SWA,
                host_indices=torch.arange(n_swa, dtype=torch.int64),
                device_indices=torch.arange(n_swa, dtype=torch.int64),
            )
        ],
    )


class TestPlainKvController(CustomTestCase):
    def test_raiden_plain_kv_supports_forward_reload_wait(self):
        """Plain KV offload must provide the whole-batch forward reload gate."""
        device_pool = MagicMock()

        def init_base(controller, *args, **kwargs):
            controller.io_backend = kwargs["io_backend"]
            controller.mem_pool_device = device_pool
            controller.mem_pool_host = _FakeGroup(
                _FakeEntry(PoolName.KV, _FakeHostPool(), device_pool), []
            )
            controller.layer_done_counter = object.__new__(LayerDoneCounter)

        device_pool.layer_num = 1
        with (
            patch.object(HybridCacheController, "__init__", init_base),
            patch.object(hybrid_pool_assembler, "prepare_host_pool_config"),
            patch.object(hybrid_pool_assembler, "build_host_pool_group"),
            patch.object(hybrid_pool_assembler, "get_memory") as memory,
            # On TPU the platform picks the DMA hybrid controller for raiden.
            patch.object(
                current_platform,
                "get_hybrid_cache_controller_cls",
                lambda io_backend: TpuSRTPlatform.get_hybrid_cache_controller_cls(
                    current_platform, io_backend
                ),
            ),
        ):
            memory.return_value.hicache_io_backend = "raiden"
            controller = (
                hybrid_pool_assembler._KvStrategy()
                .build(
                    cache=MagicMock(),
                    kvcache=device_pool,
                    params=MagicMock(),
                    server_args=None,
                    load_cache_event=None,
                )
                .cache_controller
            )

        counter = controller.layer_done_counter
        counter.wait()
        event = _FakeFuture()
        slot = counter.update_producer()
        counter.set_event(slot, event)
        counter.set_consumer(slot)
        counter.wait()
        self.assertTrue(event.synchronized)
        device_pool.register_layer_transfer_counter.assert_called_once_with(counter)


class TestHybridWrite(CustomTestCase):
    def test_write_issues_one_backup_per_pool(self):
        ctrl = _make_controller()
        ctrl.write_queue.append(_op())
        ctrl.start_writing()

        full_pool = ctrl.mem_pool_host.anchor_entry.host_pool
        swa_pool = ctrl.mem_pool_host.entry_map[PoolName.SWA].host_pool
        self.assertEqual(len(full_pool.backups), 1)
        self.assertEqual(len(swa_pool.backups), 1)
        # Each pool's DMA targets its own entry's device pool.
        self.assertIs(
            full_pool.backups[0][0], ctrl.mem_pool_host.anchor_entry.device_pool
        )
        self.assertIs(
            swa_pool.backups[0][0],
            ctrl.mem_pool_host.entry_map[PoolName.SWA].device_pool,
        )

    def test_write_ack_completes_only_when_both_pools_land(self):
        ctrl = _make_controller()
        ctrl.write_queue.append(_op())
        ctrl.start_writing()

        (ack,) = ctrl.ack_write_queue
        full_fut = ctrl.mem_pool_host.anchor_entry.host_pool.backup_futures[0]
        swa_fut = ctrl.mem_pool_host.entry_map[PoolName.SWA].host_pool.backup_futures[0]
        self.assertFalse(ack.finish_event.query())
        full_fut.ready = True
        self.assertFalse(ack.finish_event.query())
        swa_fut.ready = True
        self.assertTrue(ack.finish_event.query())

    def test_write_ack_reports_per_pool_token_counts(self):
        ctrl = _make_controller()
        ctrl.write_queue.append(_op(n_kv=8, n_swa=4))
        ctrl.start_writing()
        (ack,) = ctrl.ack_write_queue
        self.assertEqual(
            ack.num_tokens_by_pool,
            {PoolName.KV.value: 8, PoolName.SWA.value: 4},
        )


class TestWriteThroughBehindInFlightForward(CustomTestCase):
    def _setup(self):
        self.syncs = []
        self.ctrl = _make_controller()
        self.full_pool = self.ctrl.mem_pool_host.anchor_entry.host_pool
        self.fence = KVFreeFence(
            synchronize_device=lambda: self.syncs.append(len(self.full_pool.backups))
        )
        fence_hicache_backups(self.ctrl, self.fence)

    def _launch(self):
        result = SimpleNamespace(copy_done=None)
        self.fence.on_batch_formed()
        self.fence.on_forward_launched(result)
        return result

    def test_backup_waits_for_the_in_flight_forward(self):
        """A request that finished at N-1 is still in batch N, so its inserted
        tail page holds the slot forward N writes; a D2H issued before forward
        N finishes copies that slot stale."""
        self._setup()
        result = self._launch()
        self.ctrl.write_queue.append(_op())
        self.ctrl.start_writing()

        (ack,) = self.ctrl.ack_write_queue
        self.assertEqual(self.full_pool.backups, [])
        self.assertFalse(ack.finish_event.query())

        self.fence.on_forward_done(result)
        self.assertEqual(len(self.full_pool.backups), 1)
        self.full_pool.backup_futures[0].ready = True
        swa_pool = self.ctrl.mem_pool_host.entry_map[PoolName.SWA].host_pool
        swa_pool.backup_futures[0].ready = True
        self.assertTrue(ack.finish_event.query())

    def test_blocking_wait_syncs_the_device_before_issuing(self):
        """The write-back path blocks on the ack; it must wait for the
        in-flight forward rather than spin on a backup never issued."""
        self._setup()
        self._launch()
        self.ctrl.write_queue.append(_op())
        self.ctrl.start_writing()

        (ack,) = self.ctrl.ack_write_queue
        ack.finish_event.synchronize()
        self.assertEqual(self.syncs, [0])
        self.assertEqual(len(self.full_pool.backups), 1)
        self.assertTrue(self.full_pool.backup_futures[0].synchronized)

    def test_blocking_wait_before_a_formed_batch_launches_still_completes(self):
        """A device sync cannot cover a batch formed but not launched; a
        blocking wait in that window must still return, not stall the
        scheduler."""
        self._setup()
        self.fence.on_batch_formed()
        self.ctrl.write_queue.append(_op())
        self.ctrl.start_writing()
        (ack,) = self.ctrl.ack_write_queue
        ack.finish_event.synchronize()
        self.assertEqual(len(self.full_pool.backups), 1)

    def test_backup_issues_at_once_without_an_in_flight_forward(self):
        self._setup()
        self.ctrl.write_queue.append(_op())
        self.ctrl.start_writing()
        self.assertEqual(len(self.full_pool.backups), 1)
        self.assertEqual(self.syncs, [])


class TestHybridLoad(CustomTestCase):
    def test_load_issues_both_pools_and_gates_forward_on_both(self):
        ctrl = _make_controller()
        ctrl.load_queue.append(_op())
        producer_id = ctrl.start_loading()

        full_pool = ctrl.mem_pool_host.anchor_entry.host_pool
        swa_pool = ctrl.mem_pool_host.entry_map[PoolName.SWA].host_pool
        self.assertEqual(len(full_pool.loads), 1)
        self.assertEqual(len(swa_pool.loads), 1)
        # start_loading returns with the DMAs still in flight ...
        self.assertFalse(full_pool.load_futures[0].synchronized)
        self.assertFalse(swa_pool.load_futures[0].synchronized)
        (ack,) = ctrl.ack_load_queue
        self.assertFalse(ack.finish_event.query())
        # ... and the whole-batch gate the consumer waits on lands both.
        ctrl.layer_done_counter.set_consumer(producer_id)
        ctrl.layer_done_counter.wait()
        self.assertTrue(full_pool.load_futures[0].synchronized)
        self.assertTrue(swa_pool.load_futures[0].synchronized)
        self.assertTrue(ack.finish_event.query())

    def test_load_rewrites_tree_owned_transfer_in_place(self):
        # The SWA component's commit slices the same PoolTransfer object it
        # handed to load(); the controller must fill (and keep) its device
        # indices on that object, host-resident.
        ctrl = _make_controller()
        swa_entry = ctrl.mem_pool_host.entry_map[PoolName.SWA]
        swa_alloc = MagicMock(return_value=torch.arange(4, dtype=torch.int64))
        swa_entry.device_alloc_fn = swa_alloc
        swa_entry.device_free_fn = MagicMock()
        swa_entry.host_evict_fn = None
        swa_entry.device_evict_fn = None

        # Hybrid load reads allocator.full_attn_allocator (the SWA composite
        # allocator shape) and falls back to the allocator itself.
        full_allocator = MagicMock(kv_free_fence=None)
        full_allocator.full_attn_allocator.alloc = MagicMock(
            return_value=torch.arange(8, dtype=torch.int64)
        )
        ctrl.mem_pool_device_allocator = full_allocator
        ctrl.device = "cpu"

        tree_transfer = PoolTransfer(
            name=PoolName.SWA,
            host_indices=torch.arange(4, dtype=torch.int64),
            device_indices=None,
        )
        host_indices = torch.arange(8, dtype=torch.int64)
        device_indices = ctrl.load(
            host_indices=host_indices, node_id=1, extra_pools=[tree_transfer]
        )

        self.assertIsNotNone(device_indices)
        self.assertEqual(device_indices.device.type, "cpu")
        # In-place rewrite: the tree-owned object now carries CPU device ids.
        self.assertIsNotNone(tree_transfer.device_indices)
        self.assertEqual(tree_transfer.device_indices.device.type, "cpu")
        swa_alloc.assert_called_once_with(4)


class _FakeReadyFuture:
    def is_ready(self) -> bool:
        return True

    def ok(self) -> bool:
        return True


class _FakeRaidenManager:
    """CPU model of raiden's ``d2h`` / ``h2d`` over one sub-pool's layers.

    A non-empty page list copies those pages in every layer. An empty list
    selects raiden's whole-buffer mode: each layer's entire device buffer is
    copied to (``d2h``) or from (``h2d``) the start of its host buffer.
    """

    def __init__(self, layers: int, device_pages: int, host_pages: int):
        self.device = torch.arange(layers * device_pages * 2.0).view(
            layers, device_pages, 2
        )
        self.host = -1 - torch.arange(layers * host_pages * 2.0).view(
            layers, host_pages, 2
        )

    def d2h(self, device_pages, host_pages, block_counts):
        if not device_pages:
            self.host[:, : self.device.shape[1]] = self.device
        else:
            self.host[:, host_pages] = self.device[:, device_pages]
        return _FakeReadyFuture()

    def h2d(self, host_pages, device_pages, block_counts):
        if not host_pages:
            self.device[:] = self.host[:, : self.device.shape[1]]
        else:
            self.device[:, device_pages] = self.host[:, host_pages]
        return _FakeReadyFuture()


def _raiden_host_pool(mgr: _FakeRaidenManager, page_size: int):
    """A real raiden host pool and transfer driving ``mgr``."""
    pool = object.__new__(TpuDMAHostKVPool)
    pool.page_size = page_size
    pool.page_num = mgr.host.shape[1]
    pool.size = pool.page_num * page_size
    pool.layout = TPU_DMA_LAYOUT
    pool.device = "cpu"
    pool.size_per_token = 1
    pool.lock = threading.RLock()
    pool.transfer = object.__new__(RaidenKVTransfer)
    pool.transfer._mgr = mgr
    pool.clear()
    return pool


class TestHybridTransferWithoutFullPages(CustomTestCase):
    """A hybrid transfer can carry SWA pages but no Full pages, under either
    write policy: load-back when a node's Full KV is still on device but its
    SWA KV was evicted, backup when its Full KV is already on host. The
    controller still issues the Full pool's DMA, and raiden must not see the
    empty page list as the whole buffer."""

    PAGE_SIZE = 2

    def setUp(self):
        self.full_mgr = _FakeRaidenManager(layers=2, device_pages=4, host_pages=8)
        self.swa_mgr = _FakeRaidenManager(layers=2, device_pages=4, host_pages=8)
        self.ctrl = _make_controller()
        self.ctrl.mem_pool_host = HostPoolGroup(
            [
                PoolEntry(
                    name=PoolName.KV,
                    host_pool=_raiden_host_pool(self.full_mgr, self.PAGE_SIZE),
                    device_pool=None,
                    layer_mapper=lambda layer_id: layer_id,
                    is_primary_index_anchor=True,
                ),
                PoolEntry(
                    name=PoolName.SWA,
                    host_pool=_raiden_host_pool(self.swa_mgr, self.PAGE_SIZE),
                    device_pool=None,
                    layer_mapper=lambda layer_id: layer_id,
                ),
            ]
        )
        self.ctrl.mem_pool_device_allocator = SimpleNamespace(kv_free_fence=None)
        self.ctrl.device = "cpu"

    def _tokens(self, pages: List[int]) -> torch.Tensor:
        pages = torch.tensor(pages, dtype=torch.int64)
        return (pages[:, None] * self.PAGE_SIZE + torch.arange(self.PAGE_SIZE)).view(-1)

    def test_swa_only_load_leaves_full_device_kv_intact(self):
        full_device = self.full_mgr.device.clone()
        swa = PoolTransfer(
            name=PoolName.SWA,
            host_indices=self._tokens([5]),
            device_indices=self._tokens([1]),
        )
        self.ctrl.load(host_indices=self._tokens([]), node_id=1, extra_pools=[swa])
        self.ctrl.start_loading()
        self.ctrl.ack_load_queue[0].finish_event.synchronize()

        torch.testing.assert_close(self.swa_mgr.device[:, 1], self.swa_mgr.host[:, 5])
        torch.testing.assert_close(self.full_mgr.device, full_device)

    def test_swa_only_backup_leaves_full_host_kv_intact(self):
        full_host = self.full_mgr.host.clone()
        swa = PoolTransfer(name=PoolName.SWA, device_indices=self._tokens([2]))
        self.ctrl.write(device_indices=self._tokens([]), node_id=1, extra_pools=[swa])
        self.ctrl.ack_write_queue[0].finish_event.synchronize()

        (host_page,) = (swa.host_indices[:: self.PAGE_SIZE] // self.PAGE_SIZE).tolist()
        torch.testing.assert_close(
            self.swa_mgr.host[:, host_page], self.swa_mgr.device[:, 2]
        )
        torch.testing.assert_close(self.full_mgr.host, full_host)


class TestAssemblerPlatformHook(CustomTestCase):
    def test_build_kv_host_pool_consults_platform_hook(self):
        # The hybrid assembler previously hard-coded the CUDA host-pool picker,
        # so TPU hybrid models got a CUDA host pool that died on the
        # page_first_fused layout. It must go through the platform hook.
        from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        built = {}

        class _RecordingPool:
            def __init__(self, *args, **kwargs):
                built["args"] = args
                built["kwargs"] = kwargs

        fake_platform = MagicMock()
        fake_platform.get_device_pool_kv_host_cls = MagicMock(
            return_value=_RecordingPool
        )

        args = ServerArgs(model_path="dummy")
        kv_pool = object()
        reset_context()
        publish(args, role="scheduler")
        try:
            with patch("sglang.srt.platforms.current_platform", fake_platform):
                # The assembler reads hicache sizing off the memory bag; the publish above configures it.
                pool = hybrid_pool_assembler.build_kv_host_pool(
                    kv_pool=kv_pool,
                    page_size=64,
                    pool_label="swa",
                )
        finally:
            reset_context()

        fake_platform.get_device_pool_kv_host_cls.assert_called_once_with(kv_pool)
        self.assertIs(built["args"][0], kv_pool)
        self.assertIsInstance(pool, _RecordingPool)
        self.assertEqual(built["kwargs"]["pool_label"], "swa")

    def test_fused_pool_describes_its_layers_for_host_assembly(self):
        # The assembler asks every KV root for its model layer IDs before the
        # platform hook builds the host pool from the device pool itself.
        from sglang.srt.mem_cache.hybrid_cache.host_pool_config import (
            prepare_host_pool_config,
        )
        from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool

        pool = TpuFusedMHATokenToKVPool(
            size=64,
            page_size=16,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=128,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
            start_layer=4,
        )
        config = prepare_host_pool_config(
            root=pool,
            full_layer_mapping={0: 0, 1: 1},
            transfer_layer_id_max=2,
            transfer_page_size=16,
        )
        self.assertIs(config.root, pool)
        self.assertEqual(config.pool_infos[PoolName.KV].layer_ids, (4, 5))
        self.assertEqual(config.sidecars, ())


class TestSplitDsaAndStateOffload(CustomTestCase):
    @staticmethod
    def _split_pool():
        from sglang_tpu.kv_pool import TpuSplitMLATokenToKVPool

        return TpuSplitMLATokenToKVPool(
            size=64,
            page_size=32,
            dtype=torch.float8_e4m3fn,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            layer_num=3,
            device="cpu",
            enable_memory_saver=False,
            index_head_dim=128,
            index_key_layers=[True, False, True],
            index_kpool=4,
        )

    def test_strategy_takes_tpu_state_pools_under_a_dma_engine_only(self):
        """The upstream mamba stack builds CUDA host pools that cannot read TPU's
        per-layer states, so the TPU stack must win exactly when it can copy them."""
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang_tpu.hybrid_linear_hicache import TpuDmaMambaStrategy
        from sglang_tpu.mamba_pool import TpuMambaPool

        tpu_kvcache = object.__new__(HybridLinearKVPool)
        tpu_kvcache.mamba_pool = object.__new__(TpuMambaPool)
        gpu_kvcache = object.__new__(HybridLinearKVPool)
        gpu_kvcache.mamba_pool = object()
        both = {ComponentType.FULL, ComponentType.MAMBA}
        cases = (
            ("raiden", tpu_kvcache, both, True),
            ("torch_tpu", tpu_kvcache, both, False),
            ("raiden", gpu_kvcache, both, False),
            ("raiden", tpu_kvcache, {ComponentType.FULL}, False),
        )
        for io_backend, kvcache, components, expected in cases:
            with (
                self.subTest(io_backend=io_backend, components=components),
                patch(
                    "sglang_tpu.hybrid_linear_hicache.get_memory",
                    return_value=SimpleNamespace(hicache_io_backend=io_backend),
                ),
            ):
                self.assertEqual(
                    TpuDmaMambaStrategy().matches(kvcache, components), expected
                )

    def test_strategy_builds_dma_host_pools_and_controller(self):
        from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang_tpu import hybrid_linear_hicache

        kv_host, state_host = MagicMock(), MagicMock()
        memory = SimpleNamespace(
            hicache_io_backend="raiden",
            hicache_size=0,
            hicache_ratio=2,
            hicache_state_ratio=None,
            hicache_mem_layout="page_first_fused",
            hicache_write_policy="write_through",
            hicache_host_memory_mode=None,
        )
        allocator = SimpleNamespace(
            state=SimpleNamespace(pool=SimpleNamespace(mamba_layer_ids=[1, 2])),
            state_slots=SimpleNamespace(alloc=MagicMock(), free=MagicMock()),
        )
        kvcache = SimpleNamespace(
            full_kv_pool=SimpleNamespace(layer_num=2),
            full_attention_layer_id_mapping={0: 0, 3: 1},
            start_layer=0,
            use_mla=True,
        )
        draft = object()
        params = SimpleNamespace(
            mtp_draft_device_pools=(draft,),
            page_size=128,
            token_to_kv_pool_allocator=allocator,
            tp_cache_group=None,
            attn_cp_cache_group=None,
            attn_tp_cache_group=None,
            pp_cache_group=None,
        )
        with (
            patch.object(hybrid_linear_hicache, "get_memory", return_value=memory),
            patch.object(hybrid_pool_assembler, "get_memory", return_value=memory),
            patch(
                "sglang_tpu.kv_pool_host.tpu_dma_host_kv_pool_cls",
                return_value=MagicMock(return_value=kv_host),
            ) as kv_host_cls,
            patch(
                "sglang_tpu.kv_pool_host.tpu_dma_mamba_pool_host_cls",
                return_value=MagicMock(return_value=state_host),
            ),
            patch.object(
                hybrid_linear_hicache.TpuDmaMambaStrategy, "cache_controller_cls"
            ) as controller,
        ):
            result = hybrid_linear_hicache.TpuDmaMambaStrategy().build(
                cache=MagicMock(),
                kvcache=kvcache,
                params=params,
                server_args=None,
                load_cache_event=None,
            )
        create = controller.create_for_backend
        self.assertIs(result.cache_controller, create.return_value)
        self.assertEqual(create.call_args.kwargs["io_backend"], "raiden")
        self.assertEqual(
            result.component_host_pools,
            {ComponentType.FULL: kv_host, ComponentType.MAMBA: state_host},
        )
        self.assertEqual(
            set(result.host_pool_group.entry_map), {PoolName.KV, PoolName.MAMBA}
        )
        self.assertTrue(result.loads_state_layer_wise)
        # MTP draft KV packs into the KV entry and its host pool, like upstream.
        kv_entry = result.host_pool_group.entry_map[PoolName.KV]
        self.assertEqual(kv_entry.packed_draft_device_pools, (draft,))
        self.assertEqual(
            kv_host_cls.return_value.call_args.kwargs["mtp_draft_device_pools"],
            (draft,),
        )
        # Transfer layer 4 (after layers 0-3) is the draft, host layer 2.
        self.assertEqual(kv_entry.layer_mapper(4), 2)

    def test_state_host_ratio_overrides_hicache_ratio(self):
        """--hicache-state-ratio sizes the recurrent-state host pool on its
        own, so host RAM can go to states or KV pages."""
        from sglang_tpu import hybrid_linear_hicache

        pool = object()
        for state_ratio, expected in ((None, 2), (3.5, 3.5)):
            memory = SimpleNamespace(
                hicache_io_backend="raiden",
                hicache_ratio=2,
                hicache_state_ratio=state_ratio,
                hicache_size=0,
            )
            with (
                self.subTest(state_ratio=state_ratio),
                patch.object(hybrid_linear_hicache, "get_memory", return_value=memory),
                patch("sglang_tpu.kv_pool_host.tpu_dma_mamba_pool_host_cls") as cls,
            ):
                hybrid_linear_hicache.TpuDmaMambaStrategy().mamba_host_pool_fn(
                    mamba_pool=pool, host_size=0
                )
            cls.return_value.assert_called_once_with(
                pool, expected, 0, sync_fixed_size=False
            )

    def test_split_pool_host_sizing_matches_its_allocation(self):
        """A host page holds every DSA buffer needed on reload (NoPE, RoPE,
        index keys; raw key|gate rows stay on device), so host bytes per token
        must equal the device pool's non-raw bytes per token."""
        from sglang_tpu.kv_pool import TpuSplitMLATokenToKVPool
        from sglang_tpu.kv_pool_host import TpuDMAHostKVPool
        from sglang_tpu.tpu_dma_hicache import page_major_tensors

        split = self._split_pool()
        tensors = page_major_tensors(split)
        # NoPE + RoPE on every layer; index keys on two (raw key|gate omitted).
        self.assertEqual(len(tensors), 3 * 2 + 2)
        self.assertEqual({t.shape[0] for t in tensors}, {split.num_pages})
        host = object.__new__(TpuDMAHostKVPool)
        host.device_pool, host.page_size, host.draft_pools = split, split.page_size, ()
        self.assertEqual(
            host.get_size_per_token(),
            TpuSplitMLATokenToKVPool.bytes_per_token(
                index_head_dim=128,
                index_key_layers=[True, False, True],
                index_kpool=4,
                raw_ring=True,
            ),
        )

    def test_host_pages_skip_raw_rows(self):
        """A HiCache host page leaves out the raw key|gate rows (target and
        packed draft), so the host pool is sized without them, while the device
        pool and the P/D transfer keep them."""
        from sglang_tpu.kv_pool import TpuSplitMLATokenToKVPool
        from sglang_tpu.kv_pool_host import TpuDMAHostKVPool
        from sglang_tpu.tpu_dma_hicache import page_major_tensors

        split, draft = self._split_pool(), self._split_pool()
        raw = {id(b) for b in split.kpool_raw_buffer if b is not None}
        self.assertEqual(len(raw), 2)
        host = object.__new__(TpuDMAHostKVPool)
        host.device_pool, host.page_size, host.draft_pools = split, split.page_size, ()
        without_raw = TpuSplitMLATokenToKVPool.bytes_per_token(
            index_head_dim=128,
            index_key_layers=[True, False, True],
            index_kpool=4,
            raw_ring=True,
        )
        with_raw = TpuSplitMLATokenToKVPool.bytes_per_token(
            index_head_dim=128,
            index_key_layers=[True, False, True],
            index_kpool=4,
            raw_ring=False,
        )
        tensors = page_major_tensors(split)
        per_token = host.get_size_per_token()
        host.draft_pools = (draft,)
        with_draft = host.get_size_per_token()
        host.draft_pools = ()
        # NoPE + RoPE on every layer; index keys on two; no raw rows.
        self.assertEqual(len(tensors), 3 * 2 + 2)
        self.assertFalse(raw & {id(t) for t in tensors})
        self.assertEqual({t.shape[0] for t in tensors}, {split.num_pages})
        self.assertEqual(per_token, without_raw)
        self.assertEqual(with_draft, 2 * without_raw)
        # Raw rows: 2 indexer layers x 2 * 128 bf16 = 512 B per token each.
        self.assertEqual(with_raw - per_token, 2 * 2 * 128 * 2)
        # The device pool and the P/D transfer still hold the raw rows.
        self.assertEqual(len(split.get_page_buffers(split.start_layer)), 4)
        self.assertEqual(
            raw,
            {
                id(b)
                for kind, _, b in split.transfer_page_entries()
                if kind == "dsa.raw"
            },
        )

    def test_mla_offload_needs_a_hybrid_model_dma_engine_and_split_pool(self):
        from sglang_tpu import tpu_platform

        cases = (
            ("raiden", "pallas_tpu_mla_sparse", (), True, None),
            ("raiden", "pallas_tpu_mla_sparse", (), False, "MLA model"),
            ("torch_tpu", "pallas_tpu_mla_sparse", (), True, "MLA model"),
            ("raiden", "pallas_tpu_mla", (), True, "MLA model"),
            ("raiden", "pallas_tpu_mla_sparse", ("pallas_tpu_mla",), True, "MLA model"),
        )
        for io_backend, backend, others, hybrid_linear, error in cases:
            with self.subTest(
                io_backend=io_backend,
                backend=backend,
                others=others,
                hybrid_linear=hybrid_linear,
            ):
                call = lambda: tpu_platform.validate_kv_offload_pools(
                    io_backend=io_backend,
                    attention_backend=backend,
                    attention_backends=others,
                    use_mla=True,
                    hybrid_linear=hybrid_linear,
                )
                if error is None:
                    call()
                else:
                    with self.assertRaisesRegex(ValueError, error):
                        call()


class TestRecurrentStateGate(CustomTestCase):
    def test_layer_wait_waits_for_the_batch(self):
        """Eager state copies on a prefix hit wait per layer through wait_until."""
        from sglang_tpu.tpu_dma_hybrid_cache_controller import BatchGateCounter

        counter = BatchGateCounter()
        event = MagicMock()
        counter.set_event(0, event)
        counter.set_consumer(0)
        counter.wait_until(3)
        event.synchronize.assert_called_once()

    def test_layer_wait_is_skipped_inside_a_compiled_forward(self):
        """In-graph KV accessors must not read the counter; the forward waited
        before entering the graph."""
        from sglang_tpu.tpu_dma_hybrid_cache_controller import BatchGateCounter

        counter = BatchGateCounter()
        event = MagicMock()
        counter.set_event(0, event)
        counter.set_consumer(0)
        with patch("torch.compiler.is_compiling", return_value=True):
            counter.wait_until(3)
        event.synchronize.assert_not_called()

    def test_backend_state_read_never_touches_the_transfer_counter(self):
        """The compiled forward reads state through _layer_state; consulting the
        offload counter there guards the graph on it, so registering the counter
        after warmup recompiles every graph at serve time."""
        from sglang_tpu.attention_gdn_pallas import TpuGDNAttnBackend

        class _Pool:
            mamba_map = {7: 2}
            mamba_pool = SimpleNamespace(mamba2_layer_cache=lambda i: ("state", i))

            @property
            def layer_transfer_counter(self):
                raise AssertionError("read the HiCache counter")

        backend = object.__new__(TpuGDNAttnBackend)
        backend.req_to_token_pool = _Pool()
        self.assertEqual(backend._layer_state(7), ("state", 2))

    def test_rpa_kv_read_never_touches_the_transfer_counter(self):
        """The RPA backend reads a hybrid model's full-attention KV inside the
        compiled forward; consulting the offload counter there guards the graph."""
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
        from sglang_tpu.attention_pallas_rpa_base import _fused_kv_operands

        class _Pool(HybridLinearKVPool):
            @property
            def layer_transfer_counter(self):
                raise AssertionError("read the HiCache counter")

        pool = object.__new__(_Pool)
        pool.full_attention_layer_id_mapping = {7: 2}
        pool.full_kv_pool = SimpleNamespace(get_fused_kv_buffer=lambda i: ("kv", i))
        self.assertEqual(_fused_kv_operands(pool, 7), (("kv", 2), None))


class TestDraftSidecar(CustomTestCase):
    def _controller_with_draft(self):
        ctrl = _make_controller()
        draft = _FakeEntry(PoolName.DRAFT, _FakeHostPool(), device_pool=object())
        ctrl.mem_pool_host.entry_map[PoolName.DRAFT] = draft
        return ctrl, draft

    def _op_with_draft(self):
        # The draft sidecar's indices follow the full pool
        # (SidecarPoolSpec(indices_from_pool=PoolName.KV)).
        op = _op(n_kv=8, n_swa=4)
        op.pool_transfers.append(
            PoolTransfer(
                name=PoolName.DRAFT,
                host_indices=torch.arange(8, dtype=torch.int64),
                device_indices=torch.arange(8, dtype=torch.int64),
            )
        )
        return op

    def test_write_piggybacks_draft_pool(self):
        # Guards the draft rejection this path used to raise: a spec-decoding
        # write-back must issue the draft pool's DMA alongside full + SWA.
        ctrl, draft = self._controller_with_draft()
        ctrl.write_queue.append(self._op_with_draft())
        ctrl.start_writing()
        self.assertEqual(len(draft.host_pool.backups), 1)
        self.assertIs(draft.host_pool.backups[0][0], draft.device_pool)

    def test_load_ack_gates_on_draft_dma(self):
        # The whole-batch reload gate must not release before the draft KV
        # has landed: a target-only conjunction would let the draft forward
        # read stale draft KV.
        ctrl, draft = self._controller_with_draft()
        ctrl.load_queue.append(self._op_with_draft())
        producer_id = ctrl.start_loading()
        self.assertGreaterEqual(producer_id, 0)
        (ack,) = ctrl.ack_load_queue
        self.assertEqual(len(draft.host_pool.loads), 1)
        # Target pools landed, draft still in flight: the ack must stay closed.
        anchor_fut = ctrl.mem_pool_host.anchor_entry.host_pool.load_futures[0]
        swa_fut = ctrl.mem_pool_host.entry_map[PoolName.SWA].host_pool.load_futures[0]
        anchor_fut.ready = True
        swa_fut.ready = True
        self.assertFalse(ack.finish_event.query())
        draft.host_pool.load_futures[0].ready = True
        self.assertTrue(ack.finish_event.query())


class TestDraftCounterRegistration(CustomTestCase):
    def _register(self, name):
        ctrl = _make_controller()
        entry = _FakeEntry(name, _FakeHostPool(), device_pool=MagicMock())
        with patch.object(
            HybridCacheController, "register_host_pool_entry"
        ) as base_register:
            ctrl.register_host_pool_entry(entry)
        base_register.assert_called_once_with(entry)
        return ctrl, entry

    def test_draft_entry_gates_on_batch_counter(self):
        # The draft model's forward gates on its own pool's transfer counter;
        # without this registration the counter is None and the draft forward
        # consumes reloaded draft KV without waiting for the DMA.
        for name in (PoolName.DRAFT, PoolName.DRAFT_SWA):
            ctrl, entry = self._register(name)
            entry.device_pool.register_layer_transfer_counter.assert_called_once_with(
                ctrl.layer_done_counter
            )

    def test_non_draft_entry_keeps_its_counter_wiring(self):
        # Target pools get the counter through the SWAKVPool wrapper at
        # controller init; re-registering per entry would be wrong.
        ctrl, entry = self._register(PoolName.SWA)
        entry.device_pool.register_layer_transfer_counter.assert_not_called()


class TestKVFreeFenceCoverage(CustomTestCase):
    def test_state_slot_load_waits_for_in_flight_forwards(self):
        """A freed Mamba state slot is not held by the KV free fence, so a load
        into one must wait until no in-flight forward can still write it."""
        ctrl = _make_controller()
        mamba = _FakeEntry(PoolName.MAMBA, _FakeHostPool(page_size=1), object())
        ctrl.mem_pool_host.entries.append(mamba)
        ctrl.mem_pool_host.entry_map[PoolName.MAMBA] = mamba
        ctrl.kv_free_fence = MagicMock()

        ctrl.load_queue.append(_op())
        ctrl.start_loading()
        ctrl.kv_free_fence.wait_for_in_flight.assert_not_called()

        op = _op()
        op.pool_transfers.append(
            PoolTransfer(
                name=PoolName.MAMBA,
                host_indices=torch.tensor([3]),
                device_indices=torch.tensor([5]),
            )
        )
        ctrl.load_queue.append(op)
        ctrl.start_loading()
        ctrl.kv_free_fence.wait_for_in_flight.assert_called_once()
        self.assertEqual(len(mamba.host_pool.loads), 1)

    def test_pool_outside_the_offload_set_is_rejected(self):
        indexer = _FakeEntry(PoolName.INDEXER, _FakeHostPool(), MagicMock())
        with self.assertRaises(NotImplementedError):
            _make_controller().register_host_pool_entry(indexer)

    def test_load_inside_forward_write_target_is_rejected(self):
        """A raiden load inside forward_write_target() could be given a page an
        in-flight forward still writes, since only forward allocations may borrow."""
        ctrl = _make_controller()
        allocator = MagicMock()
        allocator.full_attn_allocator.alloc.return_value = torch.arange(8)
        allocator.kv_free_fence = KVFreeFence(synchronize_device=MagicMock())
        ctrl.mem_pool_device_allocator = allocator
        with allocator.kv_free_fence.forward_write_target():
            with self.assertRaises(AssertionError):
                ctrl.load(host_indices=torch.arange(8))
        allocator.full_attn_allocator.alloc.assert_not_called()

        self.assertIsNotNone(ctrl.load(host_indices=torch.arange(8)))


class TestDraftSidecarPlatformHook(CustomTestCase):
    def test_draft_host_pool_consults_platform_hook(self):
        # Same bug class as build_kv_host_pool above, on the draft-sidecar
        # path: hard-coding the CUDA host-pool picker gives spec-decoding
        # draft sidecars a CUDA host pool on TPU raiden.
        from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler

        built = {}

        class _RecordingPool:
            def __init__(self, *args, **kwargs):
                built["args"] = args
                built["kwargs"] = kwargs

        fake_platform = MagicMock()
        fake_platform.get_device_pool_kv_host_cls = MagicMock(
            return_value=_RecordingPool
        )

        pool = object()
        with patch("sglang.srt.platforms.current_platform", fake_platform):
            host_pool = hybrid_pool_assembler._build_mha_mla_host_pool(
                pool=pool,
                # TPU fused MHA pools describe no buffer layout (buffer_info
                # None); an MLA fallback would read their kv_cache_dim.
                buffer_info=None,
                host_to_device_ratio=2.0,
                page_size=64,
                layout="page_first_fused",
                allocator_type="default",
                pool_label="draft",
            )

        fake_platform.get_device_pool_kv_host_cls.assert_called_once_with(pool)
        self.assertIsInstance(host_pool, _RecordingPool)
        self.assertIs(built["args"][0], pool)
        self.assertEqual(built["kwargs"]["pool_label"], "draft")


class _LoggedStateDma:
    """A recurrent-state pool's DMA engine that logs each backup and each wait on it."""

    def __init__(self, log: list):
        self.log = log

    def backup(self, device_pages, host_pages):
        self.log.append(("dma", device_pages, host_pages))
        event = MagicMock()
        event.synchronize.side_effect = lambda: self.log.append(("dma waited",))
        return event


class TestHostOnlyStateCheckpoint(CustomTestCase):
    """SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT copies a state slot to the host inside the
    tree insert (MambaComponent._backup_mamba_slot), and the slot may be freed or
    rewritten once that returns."""

    def _controller(self):
        self.log = []
        state_host = object.__new__(TpuDMAMambaPoolHost)
        state_host.page_size = 1
        state_host.transfer = _LoggedStateDma(self.log)
        device_pool = MagicMock()

        def init_base(controller, *args, io_backend, **kwargs):
            controller.io_backend = io_backend
            controller.is_kv_sharded = False
            controller.mem_pool_device = device_pool
            controller.mem_pool_host = _FakeGroup(
                _FakeEntry(PoolName.KV, _FakeHostPool(), device_pool),
                [_FakeEntry(PoolName.MAMBA, state_host, object())],
            )
            controller.l2_transfer_engine = L2TransferEngine(io_backend)

        with patch.object(HybridCacheController, "__init__", init_base):
            return TpuDMAHybridCacheController(io_backend="raiden")

    def _setup(self):
        from sglang.srt.mem_cache.unified_cache.components.mamba import (
            MambaComponent,
        )

        ctrl = self._controller()
        self.fence = KVFreeFence(
            synchronize_device=lambda: self.log.append(("device sync",))
        )
        fence_hicache_backups(ctrl, self.fence)
        mamba = SimpleNamespace(cache=SimpleNamespace(cache_controller=ctrl))
        self.checkpoint = lambda host_slot, device_slot: (
            MambaComponent._backup_mamba_slot(
                mamba, torch.tensor([host_slot]), torch.tensor([device_slot])
            )
        )

    def test_copy_follows_the_in_flight_forward_and_lands_before_return(self):
        """The DMA engine is ordered against neither compute nor torch events: a
        copy issued while a forward runs can read the slot before it is written, and
        one still running at return can read the slot after it is reused."""
        self._setup()
        self.fence.on_batch_formed()
        self.fence.on_forward_launched(SimpleNamespace(copy_done=None))

        self.checkpoint(host_slot=3, device_slot=5)

        self.assertEqual(
            self.log, [("device sync",), ("dma", [5], [3]), ("dma waited",)]
        )

    def test_copy_without_an_in_flight_forward_skips_the_device_sync(self):
        self._setup()
        self.checkpoint(host_slot=3, device_slot=5)
        self.assertEqual(self.log, [("dma", [5], [3]), ("dma waited",)])

    def test_dropping_the_controller_frees_it_without_the_gc(self):
        """A reference cycle leaves the host pools to the garbage collector, which at
        exit runs after the TPU runtime is gone: the process then crashes."""
        if gc.isenabled():
            gc.disable()
            self.addCleanup(gc.enable)
        controller = self._controller()
        freed = weakref.ref(controller)
        del controller
        self.assertIsNone(freed())


class _RowCopyTransfer:
    """CPU stand-in for a DMA engine bound to a pool's page-major tensors."""

    def __init__(self, tensors, num_host_pages: int):
        self.device = tensors
        self.host = [
            torch.zeros((num_host_pages, *t.shape[1:]), dtype=t.dtype) for t in tensors
        ]

    def backup(self, device_pages, host_pages):
        from sglang_tpu.tpu_dma_hicache import NOOP_EVENT

        for device, host in zip(self.device, self.host, strict=True):
            host[host_pages] = device[device_pages]
        return NOOP_EVENT

    def load(self, host_pages, device_pages):
        from sglang_tpu.tpu_dma_hicache import NOOP_EVENT

        for device, host in zip(self.device, self.host, strict=True):
            device[device_pages] = host[host_pages]
        return NOOP_EVENT


class TestSwaStateOffload(CustomTestCase):
    """Full + SWA KV with per-layer recurrent or conv-only state on TPU."""

    @staticmethod
    def _swa_kvcache(*, has_window: bool, state: object):
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        kvcache = object.__new__(SWAKVPool)
        kvcache.__dict__["layer_router"] = SimpleNamespace(
            sub_pool=lambda name: object() if has_window else None,
            part_view=lambda part: state,
        )
        return kvcache

    def test_strategy_takes_tpu_state_with_a_window_under_a_dma_engine_only(self):
        """The upstream SWA + state stack reads stacked CUDA-layout state, so a
        TPU per-layer state pool must select the TPU stack instead."""
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang_tpu import hybrid_linear_hicache
        from sglang_tpu.mamba_pool import TpuMambaPool

        tpu_state = object.__new__(TpuMambaPool)
        tpu = self._swa_kvcache(has_window=True, state=tpu_state)
        all_three = {ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA}
        cases = (
            ("raiden", tpu, all_three, True),
            ("torch_tpu", tpu, all_three, False),
            (
                "raiden",
                self._swa_kvcache(has_window=True, state=object()),
                all_three,
                False,
            ),
            (
                "raiden",
                self._swa_kvcache(has_window=False, state=tpu_state),
                all_three,
                False,
            ),
            ("raiden", tpu, {ComponentType.FULL, ComponentType.MAMBA}, False),
        )
        for io_backend, kvcache, components, expected in cases:
            with (
                self.subTest(io_backend=io_backend, components=components),
                patch.object(
                    hybrid_linear_hicache,
                    "get_memory",
                    return_value=SimpleNamespace(hicache_io_backend=io_backend),
                ),
            ):
                self.assertEqual(
                    hybrid_linear_hicache.TpuDmaMambaSwaStrategy().matches(
                        kvcache, components
                    ),
                    expected,
                )
        hybrid_linear_hicache.install()
        with patch.object(
            hybrid_linear_hicache,
            "get_memory",
            return_value=SimpleNamespace(hicache_io_backend="raiden"),
        ):
            selected = hybrid_pool_assembler._select_strategy(tpu, all_three)
        self.assertIsInstance(selected, hybrid_linear_hicache.TpuDmaMambaSwaStrategy)

    def test_strategy_builds_dma_host_pools_for_every_component(self):
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang_tpu import hybrid_linear_hicache

        memory = SimpleNamespace(
            hicache_io_backend="raiden",
            hicache_size=20,
            hicache_ratio=2,
            hicache_state_ratio=None,
            hicache_swa_fraction=None,
            hicache_mem_layout="page_first_fused",
            hicache_write_policy="write_through",
            hicache_host_memory_mode=None,
        )

        def pool(nbytes):
            return SimpleNamespace(
                host_capacity_bytes=None, get_kv_size_bytes=lambda: nbytes
            )

        full, swa = pool(6), pool(3)
        state = SimpleNamespace(mamba_layer_ids=[0, 1, 2, 3], **vars(pool(1)))
        slots = SimpleNamespace(alloc=MagicMock(), free=MagicMock())
        allocator = SimpleNamespace(
            state=SimpleNamespace(pool=state),
            state_slots=slots,
            swa_attn_allocator=SimpleNamespace(alloc=MagicMock(), free=MagicMock()),
        )
        # Every layer holds conv state; layer 2 is full attention, the rest SWA.
        kvcache = SimpleNamespace(
            full_kv_pool=full,
            swa_kv_pool=swa,
            start_layer=0,
            layers_mapping={0: (0, True), 1: (1, True), 2: (0, False), 3: (2, True)},
        )
        params = SimpleNamespace(
            mtp_draft_device_pools=(),
            mtp_draft_mamba_pools=(),
            page_size=128,
            token_to_kv_pool_allocator=allocator,
            tp_cache_group=None,
            attn_cp_cache_group=None,
            attn_tp_cache_group=None,
            pp_cache_group=None,
        )
        kv_hosts = {"full": MagicMock(), "swa": MagicMock()}
        state_host = MagicMock()
        with (
            patch.object(hybrid_linear_hicache, "get_memory", return_value=memory),
            patch.object(hybrid_pool_assembler, "get_memory", return_value=memory),
            patch.object(
                hybrid_pool_assembler,
                "build_kv_host_pool",
                side_effect=lambda **kw: kv_hosts[kw["pool_label"]],
            ) as build_kv_host,
            patch(
                "sglang_tpu.kv_pool_host.tpu_dma_mamba_pool_host_cls",
                return_value=MagicMock(return_value=state_host),
            ) as state_host_cls,
            patch.object(
                hybrid_linear_hicache, "TpuDMAHybridCacheController"
            ) as controller,
        ):
            result = hybrid_linear_hicache.TpuDmaMambaSwaStrategy().build(
                cache=MagicMock(),
                kvcache=kvcache,
                params=params,
                server_args=None,
                load_cache_event=None,
            )
        create = controller.create_for_backend
        self.assertIs(result.cache_controller, create.return_value)
        self.assertEqual(create.call_args.kwargs["io_backend"], "raiden")
        self.assertEqual(create.call_args.kwargs["transfer_layer_id_max"], 4)
        self.assertEqual(
            result.component_host_pools,
            {
                ComponentType.FULL: kv_hosts["full"],
                ComponentType.SWA: kv_hosts["swa"],
                ComponentType.MAMBA: state_host,
            },
        )
        group = result.host_pool_group
        self.assertEqual(
            set(group.entry_map), {PoolName.KV, PoolName.SWA, PoolName.MAMBA}
        )
        self.assertTrue(result.loads_state_layer_wise)
        # --hicache-size splits by device bytes: full 6, SWA 3, state 1 of 10.
        sizes = {
            c.kwargs["pool_label"]: c.kwargs["host_size"]
            for c in build_kv_host.call_args_list
        }
        self.assertEqual(sizes, {"full": 12, "swa": 6})
        state_host_cls.return_value.assert_called_once_with(
            state, 2, 2, sync_fixed_size=True
        )
        mamba = group.entry_map[PoolName.MAMBA]
        self.assertEqual([mamba.layer_mapper(i) for i in range(5)], [0, 1, 2, 3, None])
        self.assertEqual(group.entry_map[PoolName.KV].layer_mapper(2), 0)
        self.assertIsNone(group.entry_map[PoolName.KV].layer_mapper(1))
        self.assertIs(mamba.device_alloc_fn, slots.alloc)

    def test_conv_only_state_round_trips_through_host(self):
        """A conv-only state pool has no recurrent tensors: its host page is the
        conv rows alone, and a reload restores them into another slot."""
        from sglang.srt.configs.inkling import (
            InklingConvCacheParams,
            InklingConvStateShape,
        )
        from sglang_tpu.kv_pool_host import TpuDMAMambaPoolHost
        from sglang_tpu.mamba_pool import TpuMambaPool
        from sglang_tpu.tpu_dma_hicache import page_major_tensors

        pool = TpuMambaPool(
            size=4,
            spec_state_size=4,
            cache_params=InklingConvCacheParams(
                shape=InklingConvStateShape(conv=[(3, 16), (3, 8)], temporal=(0, 0, 0)),
                layers=[0, 2],
            ),
            mamba_layer_ids=[0, 2],
            device="cpu",
        )
        tensors = page_major_tensors(pool)
        self.assertEqual(len(tensors), 2 * 2)
        with patch(
            "sglang_tpu.kv_pool_host.create_tpu_dma_kv_transfer",
            side_effect=lambda backend, device_pool, pages, draft_pools=(): (
                _RowCopyTransfer(page_major_tensors(device_pool), pages)
            ),
        ):
            host = TpuDMAMambaPoolHost(pool, host_to_device_ratio=2, host_size=0)
        self.assertEqual(host.size_per_token, sum(t[0].nbytes for t in tensors))
        for tensor in tensors:
            tensor.copy_(torch.randn(tensor.shape))
        expected = [tensor[3].clone() for tensor in tensors]
        host_slot = host.alloc(1)
        host.backup_from_device_all_layer(pool, host_slot, torch.tensor([3]), "raiden")
        for tensor in tensors:
            tensor.zero_()
        host.load_all_layer(pool, host_slot, torch.tensor([1]))
        for tensor, rows in zip(tensors, expected, strict=True):
            self.assertTrue(torch.equal(tensor[1], rows))
            self.assertEqual(int(tensor[[0, 2, 3, 4]].count_nonzero()), 0)


class TestDispatch(CustomTestCase):
    def test_raiden_io_backend_selects_tpu_hybrid_controller(self):
        with (
            patch("sglang.srt.platforms.current_platform", TpuSRTPlatform()),
            patch.object(
                TpuDMAHybridCacheController, "__init__", return_value=None
            ) as init,
        ):
            ctrl = HybridCacheController.create_for_backend(io_backend="raiden")
        self.assertIsInstance(ctrl, TpuDMAHybridCacheController)
        init.assert_called_once()


if __name__ == "__main__":
    unittest.main()
