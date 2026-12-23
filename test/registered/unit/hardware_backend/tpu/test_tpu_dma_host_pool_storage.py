"""L3 storage over the TPU DMA (tpu-sync / Raiden) host pools.

The engine owns the host memory, so a storage page is the engine's host page:
the page's block of every bound tensor, as the engine holds it (the device
page's raw bytes, which the device tiling may pad). These cases drive the real
``RaidenKVTransfer`` over a stand-in tpu-sync manager and a real
``HiCacheFile`` the way the HiCache controller does (``_generic_page_set`` /
``_generic_page_get`` for the KV pool, ``batch_set_v2`` / ``batch_get_v2``
for the recurrent-state pool), and pin:

* pages one server wrote come back byte for byte in a second server's host
  pool, at other host pages, and load to the device intact: the KV pool (two
  tensors per page, like MLA latent + DSA index keys) and the state pool (one
  slot per page, like KDA conv + recurrent state);
* the block padding round-trips, so storage keeps the engine's raw layout;
* restoring a page drops the peer metadata retained for it;
* storage keys name the page format of every pool in the group, so a page
  persisted in another format misses instead of loading.
"""

import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.cache_controller import storage_model_name
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload.host_page_metadata import (
    HostPageMetadata,
)
from sglang_tpu.kv_pool_host import TpuDMAHostKVPool, TpuDMAMambaPoolHost
from sglang_tpu.tpu_dma_hicache import (
    TPU_HICACHE_IO_BACKEND,
    tpu_dma_hicache_has_host_page_access,
)
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_SIZE = 4
DEVICE_PAGES = 8
STATE_SLOTS = 6
# Bytes a tiled device layout adds past the page's elements.
BLOCK_PAD = 24


def _raw(t: torch.Tensor) -> bytes:
    return t.contiguous().view(torch.uint8).numpy().tobytes()


class _ReadyFuture:
    def is_ready(self) -> bool:
        return True

    def ok(self) -> bool:
        return True


class _FakeManager:
    """tpu-sync's ``KVCacheManager`` over host blocks padded past the page
    bytes. ``d2h`` derives the pad from the page, so a restore that dropped or
    shifted it shows."""

    def __init__(self, kv_caches, *, host_blocks_to_allocate, **_):
        self.tensors = [shards[0] for shards in kv_caches]
        self.blocks = [
            [
                bytearray(len(_raw(t[0])) + BLOCK_PAD)
                for _ in range(host_blocks_to_allocate)
            ]
            for t in self.tensors
        ]

    def d2h(self, device_pages, host_pages, _counts):
        for t, blocks in zip(self.tensors, self.blocks):
            for d, h in zip(device_pages, host_pages):
                raw = _raw(t[d])
                blocks[h][:] = raw + bytes((raw[0] + i) % 256 for i in range(BLOCK_PAD))
        return _ReadyFuture()

    def h2d(self, host_pages, device_pages, _counts):
        for t, blocks in zip(self.tensors, self.blocks):
            page_bytes = len(_raw(t[0]))
            for h, d in zip(host_pages, device_pages):
                page = torch.frombuffer(
                    bytearray(blocks[h][:page_bytes]), dtype=torch.uint8
                )
                t[d] = page.view(t.dtype).reshape(t.shape[1:])
        return _ReadyFuture()

    def read_block_bytes(self, layer, block):
        return bytes(self.blocks[layer][block])

    def write_block_bytes(self, layer, block, payload):
        assert isinstance(payload, bytes)
        assert len(payload) == len(self.blocks[layer][block])
        self.blocks[layer][block][:] = payload


def _fake_tpu_sync():
    module = types.ModuleType("tpu_sync.api.torch.kv_cache_manager")
    module.KVCacheManager = _FakeManager
    return module


def _device_layouts(tiles=(8, 128)):
    """torch_tpu's layout getter, for CPU tensors standing in for TPU ones."""

    def layout(t):
        return list(range(t.dim() - 1, -1, -1)), [list(tiles)], t.element_size() * 8

    return patch.object(
        torch,
        "tpu",
        SimpleNamespace(get_device_layout_if_materialized=layout),
        create=True,
    )


_layouts = _device_layouts()


def setUpModule():
    _layouts.start()


def tearDownModule():
    _layouts.stop()


def _random(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, shape, dtype=torch.uint8, generator=g).view(dtype)


class _Server:
    """One server's device pools and the two host pools over them."""

    def __init__(self, seed: int, state_dtype=torch.float32):
        # Split sparse-MLA pages: latent (bf16) and DSA index keys (uint8).
        self.kv_tensors = [
            _random((DEVICE_PAGES, PAGE_SIZE, 16), torch.uint8, seed).view(
                torch.bfloat16
            ),
            _random((DEVICE_PAGES, PAGE_SIZE, 12), torch.uint8, seed + 1),
        ]
        # KDA recurrent state and conv state, one row per slot.
        self.state_tensors = [
            _random(
                (STATE_SLOTS, 2, 4, 4 * state_dtype.itemsize), torch.uint8, seed + 2
            ).view(state_dtype),
            _random((STATE_SLOTS, 3, 16), torch.uint8, seed + 3).view(torch.bfloat16),
        ]
        kv_device = SimpleNamespace(
            store_dtype=torch.bfloat16,
            size=DEVICE_PAGES * PAGE_SIZE,
            start_layer=0,
            end_layer=1,
            layer_num=1,
            page_buffers=lambda: self.kv_tensors,
        )
        state_device = SimpleNamespace(
            size=STATE_SLOTS,
            num_mamba_layers=1,
            page_buffers=lambda: self.state_tensors,
        )
        with (
            patch.dict(
                sys.modules, {"tpu_sync.api.torch.kv_cache_manager": _fake_tpu_sync()}
            ),
            patch.dict(os.environ),
            patch(
                "sglang_tpu.kv_pool_host.host_memory_preflight",
                return_value=(0, 1 << 40),
            ),
        ):
            self.kv = TpuDMAHostKVPool(
                kv_device,
                host_to_device_ratio=2,
                host_size=0,
                page_size=PAGE_SIZE,
                layout="page_first_fused",
            )
            self.state = TpuDMAMambaPoolHost(
                state_device, host_to_device_ratio=2, host_size=0
            )

    def blocks(self, pool, page):
        return [blocks[page] for blocks in pool.transfer._mgr.blocks]


def _attach_namespace(server: _Server) -> str:
    """The anchor tag the TPU hybrid controller names storage keys with."""
    controller = TpuDMAHybridCacheController.__new__(TpuDMAHybridCacheController)
    controller.mem_pool_host = SimpleNamespace(
        entries=[
            SimpleNamespace(host_pool=server.kv),
            SimpleNamespace(host_pool=server.state),
        ]
    )
    controller.storage_host_pool = server.kv
    seen = []
    with patch.object(
        HybridCacheController,
        "attach_storage_backend",
        side_effect=lambda *a, **k: seen.append(server.kv.storage_format_tag),
    ):
        controller.attach_storage_backend(storage_backend="file")
    # The base attach (which builds the keys) already sees the group's tag.
    assert seen == [server.kv.storage_format_tag]
    return storage_model_name("unit/k31", server.kv, torch.bfloat16)


def _file_backend(tmpdir, server: _Server, model_name: str) -> HiCacheFile:
    config = HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=True,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=model_name,
    )
    with patch.dict(os.environ, {"SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": ""}):
        backend = HiCacheFile(config, file_path=tmpdir)
    backend.register_mem_pool_host(server.kv)
    backend.register_mem_host_pool_v2(server.kv, PoolName.KV)
    backend.register_mem_host_pool_v2(server.state, PoolName.MAMBA)
    return backend


class TestTpuDMAHostPoolStorage(CustomTestCase):
    def test_raiden_serves_storage_and_other_engines_do_not_by_default(self):
        self.assertTrue(tpu_dma_hicache_has_host_page_access(TPU_HICACHE_IO_BACKEND))
        self.assertTrue(tpu_dma_hicache_has_host_page_access("raiden"))
        self.assertFalse(tpu_dma_hicache_has_host_page_access("torch_tpu"))

    def test_storage_page_is_every_tensors_padded_host_block(self):
        server = _Server(seed=1)
        for pool, tensors in (
            (server.kv, server.kv_tensors),
            (server.state, server.state_tensors),
        ):
            with self.subTest(pool=pool.pool_label):
                expected = sum(len(_raw(t[0])) + BLOCK_PAD for t in tensors)
                self.assertEqual(pool.get_dummy_flat_data_page().numel(), expected)
                self.assertEqual(pool.get_dummy_flat_data_page().dtype, torch.uint8)

    def test_pages_restore_after_a_restart_from_file_storage(self):
        keys = ["page-a", "page-b"]
        with tempfile.TemporaryDirectory() as tmpdir:
            first = _Server(seed=10)
            device_pages = torch.arange(1 * PAGE_SIZE, 3 * PAGE_SIZE)
            host = first.kv.alloc(2 * PAGE_SIZE)
            first.kv.backup_from_device_all_layer(None, host, device_pages, "tpu-sync")
            state_host = first.state.alloc(1)
            first.state.backup_from_device_all_layer(
                None, state_host, torch.tensor([3]), "tpu-sync"
            )
            backend = _file_backend(tmpdir, first, _attach_namespace(first))
            # The controller's generic KV write, then the sidecar v2 write.
            self.assertTrue(
                backend.batch_set(
                    keys,
                    [
                        first.kv.get_data_page(host[i * PAGE_SIZE])
                        for i in range(len(keys))
                    ],
                )
            )
            state_write = PoolTransfer(
                name=PoolName.MAMBA, keys=keys[-1:], host_indices=state_host
            )
            self.assertEqual(
                backend.batch_set_v2([state_write]), {PoolName.MAMBA: [True]}
            )

            second = _Server(seed=99)
            backend = _file_backend(tmpdir, second, _attach_namespace(second))
            query = PoolTransfer(
                name=PoolName.MAMBA,
                keys=keys[-1:],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
            hits = backend.batch_exists_v2(keys, [query])
            self.assertEqual(hits.kv_hit_pages, 2)
            self.assertEqual(hits.restorable_prefix_pages, [2])
            # Other host pages than the writer's, and a retained peer row on one.
            host2 = second.kv.alloc(3 * PAGE_SIZE)[PAGE_SIZE:]
            table = HostPageMetadata(second.kv)
            table.restore([1, 0], [b"stale", b"kept"])
            pages = backend.batch_get(
                keys, [second.kv.get_dummy_flat_data_page() for _ in keys]
            )
            for i, page in enumerate(pages):
                self.assertIsNotNone(page)
                second.kv.set_from_flat_data_page(host2[i * PAGE_SIZE], page)
            self.assertEqual(table.export([1, 0]), [b"", b"kept"])
            state_host2 = second.state.alloc(2)[1:]
            state_read = PoolTransfer(
                name=PoolName.MAMBA, keys=keys[-1:], host_indices=state_host2
            )
            self.assertEqual(
                backend.batch_get_v2([state_read]), {PoolName.MAMBA: [True]}
            )

            for i in range(len(keys)):
                self.assertEqual(
                    second.blocks(second.kv, 1 + i), first.blocks(first.kv, i)
                )
            self.assertEqual(
                second.blocks(second.state, 1), first.blocks(first.state, 0)
            )
            second.kv.load_all_layer(
                None, host2, torch.arange(5 * PAGE_SIZE, 7 * PAGE_SIZE)
            )
            second.state.load_all_layer(None, state_host2, torch.tensor([0]))
            for t2, t1 in zip(second.kv_tensors, first.kv_tensors):
                self.assertEqual(_raw(t2[5:7]), _raw(t1[1:3]))
            for t2, t1 in zip(second.state_tensors, first.state_tensors):
                self.assertEqual(_raw(t2[0]), _raw(t1[3]))

    def test_storage_keys_name_every_pools_page_format(self):
        same = _attach_namespace(_Server(seed=1)), _attach_namespace(_Server(seed=2))
        self.assertEqual(same[0], same[1])
        # Same KV pages, recurrent state in another dtype of the same size.
        other_state = _attach_namespace(_Server(seed=1, state_dtype=torch.int32))
        self.assertNotEqual(other_state, same[0])
        # Same pages, tiled differently on the device.
        server = _Server(seed=1)
        with _device_layouts(tiles=(16, 128)):
            relaid = server.kv.transfer.page_format_tag()
        self.assertNotEqual(relaid, server.kv.transfer.page_format_tag())
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = _Server(seed=3)
            host = writer.kv.alloc(PAGE_SIZE)
            writer.kv.backup_from_device_all_layer(
                None, host, torch.arange(PAGE_SIZE), "tpu-sync"
            )
            backend = _file_backend(tmpdir, writer, same[0])
            self.assertTrue(
                backend.batch_set(["p"], [writer.kv.get_data_page(host[0])])
            )
            self.assertTrue(backend.exists("p"))
            self.assertFalse(_file_backend(tmpdir, writer, other_state).exists("p"))

    def test_storage_refuses_a_tensor_whose_pages_are_not_major(self):
        server = _Server(seed=1)

        def slot_minor(t):
            # Page dim tiled with the minor dim and the next dim most major.
            return [t.dim() - 1, 0, *range(t.dim() - 2, 0, -1)], [[8, 128]], 16

        relaid = patch.object(
            torch,
            "tpu",
            SimpleNamespace(get_device_layout_if_materialized=slot_minor),
            create=True,
        )
        with relaid, self.assertRaisesRegex(ValueError, "not pages"):
            _attach_namespace(server)

    def test_separately_paged_draft_pool_has_no_storage_page(self):
        server = _Server(seed=1)
        server.kv.draft_transfer = Mock()
        with self.assertRaisesRegex(NotImplementedError, "separately paged draft"):
            server.kv.get_data_page(0)


if __name__ == "__main__":
    unittest.main()
