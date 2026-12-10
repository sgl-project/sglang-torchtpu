"""The TPU fused host pool's L3 storage seams move one page as one opaque row.

``TpuFusedMHATokenToKVPoolHost`` keeps the device page verbatim, page-major:
``kv_buffer[page_num, layer_num, *device_page_shape]``. A storage backend
therefore reads and writes ``kv_buffer[page_id]`` as a flat blob through
``get_data_page`` / ``get_dummy_flat_data_page`` / ``set_from_flat_data_page``,
the three methods the HiCache controller's generic page path calls
(``_generic_page_set`` / ``_generic_page_get``). These cases pin:

* the row is addressed by the page's first token slot, like every other host
  entry point on this pool;
* the flat page is a view of the host buffer (no copy on the backup path);
* a dummy page has the same element count and dtype as a real one, which is
  what ``HiCacheFile.get`` sizes its read against;
* an fp8 page round-trips bit-exactly through a real ``HiCacheFile`` on disk,
  under both device page layouts.
"""

import os
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.cache_controller import storage_model_name
from sglang.srt.mem_cache.hicache_storage import HiCacheFile, HiCacheStorageConfig
from sglang.srt.mem_cache.pool_host.base import host_memory_budget_scope
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.kv_pool_host import TpuDMAHostKVPool, TpuFusedMHATokenToKVPoolHost

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_SIZE = 64
LAYER_NUM = 3
PAGE_NUM = 8
# Same element count either way; see test_tpu_host_pool_kv_layout.py.
TOKEN_MAJOR_PAGE = (PAGE_SIZE, 4, 4, 128)  # page, heads_packed, packing, head_dim
SEQ_ALONG_LANE_PAGE = (16, 32, 4, PAGE_SIZE)  # 2H, head_dim_lanes/p, p, page
LAYOUTS = (("token_major", TOKEN_MAJOR_PAGE), ("seq_along_lane", SEQ_ALONG_LANE_PAGE))


class _FakeDevicePool:
    def __init__(
        self,
        page_shape,
        dtype,
        layout="token-major",
        kv_pack_heads=1,
        layer_num=LAYER_NUM,
        start_layer=0,
    ):
        self._fused = torch.empty((2,) + page_shape, dtype=dtype)
        self.layer_num = layer_num
        self.start_layer = start_layer
        # init_kv_buffer picks the host allocator by the DEVICE pool's device
        # ("tpu" -> alloc_tpu_host, plain unpinned CPU memory).
        self.device = "tpu"
        self.KV_LAYOUT_NAME = layout
        self.kv_pack_heads = kv_pack_heads
        # Elements per 32-bit lane, as the real pools derive it from store_dtype.
        self.kv_packing = 4 // dtype.itemsize

    def get_fused_kv_buffer(self, layer_id):
        return self._fused

    def kv_layout_tag(self):
        return f"{self.KV_LAYOUT_NAME}-hp{self.kv_pack_heads}-p{self.kv_packing}"


def _host_pool(
    page_shape, dtype=torch.float32, *, page_size=PAGE_SIZE, **device_pool_kwargs
):
    pool = TpuFusedMHATokenToKVPoolHost.__new__(TpuFusedMHATokenToKVPoolHost)
    pool.device_pool = _FakeDevicePool(page_shape, dtype, **device_pool_kwargs)
    pool.page_size = page_size
    pool.dtype = dtype
    pool.page_num = PAGE_NUM
    pool.pin_memory = False
    pool.device = "cpu"
    pool.allocator = None
    pool.size_per_token = pool.get_size_per_token()
    pool.kv_buffer = pool.init_kv_buffer()
    pool.kv_buffer.zero_()
    # __init__ is bypassed above, so set the tag the way it does.
    pool.storage_format_tag = pool._storage_format_tag()
    return pool


def _fill_page(pool, page_id, seed):
    """Give page ``page_id`` a per-element pattern no other page shares."""
    numel = pool.kv_buffer[page_id].numel()
    pattern = (torch.arange(numel, dtype=torch.int64) * 7 + seed) % 251
    pool.kv_buffer[page_id] = (
        pattern.to(torch.float32).to(pool.dtype).reshape(pool.kv_buffer.shape[1:])
    )


def _as_bytes(t):
    return t.contiguous().view(torch.uint8)


def _file_backend(tmpdir, model_name="unit/tpu-host-pool"):
    config = HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=False,
        model_name=model_name,
    )
    # The env var overrides file_path; make the test independent of the shell.
    with patch.dict(os.environ, {"SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": ""}):
        return HiCacheFile(config, file_path=tmpdir)


class TestTpuHostPoolStoragePages(CustomTestCase):
    def test_get_data_page_is_a_view_of_the_host_row(self):
        for name, page_shape in LAYOUTS:
            with self.subTest(layout=name):
                pool = _host_pool(page_shape)
                _fill_page(pool, 3, seed=11)
                flat = pool.get_data_page(3 * PAGE_SIZE)
                self.assertEqual(flat.shape, (pool.kv_buffer[3].numel(),))
                self.assertTrue(torch.equal(flat, pool.kv_buffer[3].flatten()))
                # Backup serializes straight out of the pool: no copy.
                self.assertEqual(flat.data_ptr(), pool.kv_buffer[3].data_ptr())
                self.assertEqual(
                    pool.get_data_page(3 * PAGE_SIZE, flat=False).shape,
                    (LAYER_NUM,) + page_shape,
                )

    def test_dummy_page_matches_a_real_page(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                pool = _host_pool(TOKEN_MAJOR_PAGE, dtype=dtype)
                dummy = pool.get_dummy_flat_data_page()
                real = pool.get_data_page(0)
                self.assertEqual(dummy.numel(), real.numel())
                self.assertEqual(dummy.dtype, real.dtype)
                self.assertEqual(dummy.dim(), 1)
                self.assertTrue(dummy.is_contiguous())
                self.assertEqual(dummy.device.type, "cpu")

    def test_set_from_flat_data_page_writes_only_that_row(self):
        for name, page_shape in LAYOUTS:
            with self.subTest(layout=name):
                pool = _host_pool(page_shape)
                _fill_page(pool, 3, seed=11)
                _fill_page(pool, 4, seed=23)
                before_4 = pool.kv_buffer[4].clone()
                pool.set_from_flat_data_page(
                    5 * PAGE_SIZE, pool.get_data_page(3 * PAGE_SIZE).clone()
                )
                self.assertTrue(torch.equal(pool.kv_buffer[5], pool.kv_buffer[3]))
                self.assertTrue(torch.equal(pool.kv_buffer[4], before_4))
                self.assertEqual(pool.kv_buffer[6].abs().sum().item(), 0)

    def test_index_is_the_pages_first_token_slot(self):
        # Allocator output is page-aligned, so the token slot maps to its page;
        # a sub-page offset is dropped the way _to_page_ids drops it.
        pool = _host_pool(TOKEN_MAJOR_PAGE)
        _fill_page(pool, 2, seed=5)
        row = pool.kv_buffer[2].flatten()
        for index in (2 * PAGE_SIZE, torch.tensor(2 * PAGE_SIZE), 2 * PAGE_SIZE + 7):
            with self.subTest(index=index):
                self.assertTrue(torch.equal(pool.get_data_page(index), row))

    def test_fp8_page_roundtrips_through_hicache_file(self):
        for name, page_shape in LAYOUTS:
            with self.subTest(layout=name), tempfile.TemporaryDirectory() as tmp:
                pool = _host_pool(page_shape, dtype=torch.float8_e4m3fn)
                storage = _file_backend(tmp)
                _fill_page(pool, 1, seed=3)
                original = _as_bytes(pool.kv_buffer[1]).clone()

                # Backup: the controller hands the backend get_data_page(flat).
                self.assertTrue(storage.set("page-1", pool.get_data_page(PAGE_SIZE)))
                files = [f for f in os.listdir(tmp) if f.endswith(".bin")]
                self.assertEqual(len(files), 1)
                page_bytes = LAYER_NUM * torch.Size(page_shape).numel()
                self.assertEqual(
                    os.path.getsize(os.path.join(tmp, files[0])), page_bytes
                )

                # Prefetch into a different, empty page: dummy -> readinto -> set.
                fetched = storage.get("page-1", pool.get_dummy_flat_data_page())
                self.assertIsNotNone(fetched)
                pool.set_from_flat_data_page(6 * PAGE_SIZE, fetched)
                self.assertTrue(torch.equal(_as_bytes(pool.kv_buffer[6]), original))
                self.assertIsNone(
                    storage.get("missing", pool.get_dummy_flat_data_page())
                )

    def test_controller_generic_page_helpers_against_file_backend(self):
        # Drive the controller's own helper bodies, unbound, with the exact
        # argument shapes the backup / prefetch threads use: a page-aligned
        # host_indices tensor indexed at i * page_size (a 0-d tensor).
        from sglang.srt.managers.cache_controller import HiCacheController

        with tempfile.TemporaryDirectory() as tmp:
            pool = _host_pool(TOKEN_MAJOR_PAGE, dtype=torch.bfloat16)
            storage = _file_backend(tmp)
            for page_id, seed in ((2, 1), (3, 2), (4, 3)):
                _fill_page(pool, page_id, seed)
            src_rows = [pool.kv_buffer[p].clone() for p in (2, 3, 4)]
            hashes = ["h2", "h3", "h4"]
            src_indices = torch.arange(2 * PAGE_SIZE, 5 * PAGE_SIZE)
            dst_indices = torch.arange(5 * PAGE_SIZE, 8 * PAGE_SIZE)

            ctl = SimpleNamespace(
                storage_host_pool=pool, page_size=PAGE_SIZE, storage_backend=storage
            )
            self.assertTrue(
                HiCacheController._generic_page_set(ctl, hashes, src_indices)
            )
            op = SimpleNamespace(request_id="req", is_terminated=lambda: False)
            self.assertEqual(
                HiCacheController._generic_page_get(ctl, op, hashes, dst_indices), 3
            )
            for row, page_id in zip(src_rows, (5, 6, 7)):
                self.assertTrue(torch.equal(pool.kv_buffer[page_id], row))

            # A missing page stops the prefix at that page, as upstream does.
            self.assertEqual(
                HiCacheController._generic_page_get(
                    ctl, op, ["h2", "nope", "h4"], dst_indices
                ),
                1,
            )

    def test_storage_format_tag_separates_layouts_and_dtypes(self):
        # Token-major and seq-along-lane pages have identical byte counts; the
        # format tag in storage_model_name keeps one layout from reading back a
        # page persisted by the other or by a different store dtype.
        tm_bf16 = _host_pool(TOKEN_MAJOR_PAGE, dtype=torch.bfloat16)
        sal_bf16 = _host_pool(
            SEQ_ALONG_LANE_PAGE, dtype=torch.bfloat16, layout="seq-along-lane"
        )
        tm_fp8 = _host_pool(TOKEN_MAJOR_PAGE, dtype=torch.float8_e4m3fn)

        tags = {
            tm_bf16.storage_format_tag,
            sal_bf16.storage_format_tag,
            tm_fp8.storage_format_tag,
        }
        self.assertEqual(len(tags), 3)
        self.assertEqual(
            storage_model_name("org/model", tm_bf16, torch.bfloat16),
            f"org/model-{tm_bf16.storage_format_tag}-dtype_bfloat16",
        )

        with tempfile.TemporaryDirectory() as tmp:
            tm_store = _file_backend(
                tmp, storage_model_name("org/model", tm_bf16, torch.bfloat16)
            )
            sal_store = _file_backend(
                tmp, storage_model_name("org/model", sal_bf16, torch.bfloat16)
            )
            fp8_store = _file_backend(
                tmp, storage_model_name("org/model", tm_fp8, torch.float8_e4m3fn)
            )
            untagged_store = _file_backend(tmp, "org/model")

            _fill_page(tm_bf16, 0, seed=17)
            self.assertTrue(tm_store.set("page-0", tm_bf16.get_data_page(0)))
            self.assertTrue(tm_store.exists("page-0"))
            self.assertFalse(sal_store.exists("page-0"))
            self.assertFalse(fp8_store.exists("page-0"))
            self.assertFalse(untagged_store.exists("page-0"))

    def test_storage_format_tag_names_the_layout_and_packing(self):
        # Dims and dtype alone do not fix the bytes: the same page dims can
        # come from another layout, or from heads packed side by side into one
        # row. Both must land under their own storage key.
        base = _host_pool(TOKEN_MAJOR_PAGE, dtype=torch.float8_e4m3fn)
        other_layout = _host_pool(
            TOKEN_MAJOR_PAGE, dtype=torch.float8_e4m3fn, layout="seq-along-lane"
        )
        packed_heads = _host_pool(
            TOKEN_MAJOR_PAGE, dtype=torch.float8_e4m3fn, kv_pack_heads=4
        )

        self.assertEqual(
            base.storage_format_tag, "tpu-token-major-hp1-p4-float8_e4m3fn-64x4x4x128"
        )
        self.assertEqual(
            len(
                {
                    base.storage_format_tag,
                    other_layout.storage_format_tag,
                    packed_heads.storage_format_tag,
                }
            ),
            3,
        )
        # The tag is fixed by __init__ (here: its helper), not by a class
        # default, so a pool never reports a layout it was not built with.
        self.assertIsNone(TpuFusedMHATokenToKVPoolHost.storage_format_tag)


class _NativeBytePool:
    """Only the native memory boundary is replaced; page packing stays real."""

    def __init__(self, tensors, **kwargs):
        self.blocks = [
            [
                bytearray(t[0].nbytes // t[0].shape[0])
                for _ in range(kwargs["host_blocks_to_allocate"])
            ]
            for t in tensors
        ]

    def read_block_bytes(self, layer_idx, block_id):
        return bytes(self.blocks[layer_idx][block_id])

    def write_block_bytes(self, layer_idx, block_id, payload):
        block = self.blocks[layer_idx][block_id]
        if len(payload) != len(block):
            raise ValueError("wrong native block size")
        block[:] = payload


def _dma_host_pool(
    *,
    dtype=torch.float8_e4m3fn,
    layer_num=2,
    start_layer=0,
    page_size=4,
    layout="token-major",
    host_ratio=2,
    tensor_shapes=None,
):
    tensors = [
        torch.zeros(shape, dtype=dtype)
        for shape in (tensor_shapes or [(2, 4, 1, 1, 4)] * layer_num)
    ]
    device = SimpleNamespace(
        store_dtype=dtype,
        size=8,
        start_layer=start_layer,
        end_layer=start_layer + layer_num,
        layer_num=layer_num,
        page_buffers=lambda: tensors,
        kv_layout_tag=lambda: f"{layout}-hp1-p4",
    )
    native_module = ModuleType("tpu_sync.api.torch.kv_cache_manager")
    native_module.KVCacheManager = _NativeBytePool
    with (
        patch.dict(sys.modules, {native_module.__name__: native_module}),
        patch.dict(
            os.environ, {"SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM": "0"}
        ),
        host_memory_budget_scope(1 << 40),
    ):
        return TpuDMAHostKVPool(device, host_ratio, 0, page_size, "page_first_fused")


class TestTpuDMAStoragePages(CustomTestCase):
    def test_fp8_snapshot_round_trips_to_another_engine(self):
        writer, reader = _dma_host_pool(), _dma_host_pool(host_ratio=3)
        native = writer.transfer._mgr
        native.write_block_bytes(0, 1, bytes(range(16)))
        native.write_block_bytes(1, 1, bytes(range(16, 32)))
        snapshot = writer.get_data_page(4)
        self.assertEqual(snapshot.dtype, torch.uint8)
        self.assertEqual(snapshot.tolist(), list(range(32)))
        native.write_block_bytes(0, 1, bytes(16))
        # The storage worker owns an independent buffer until native I/O returns.
        self.assertEqual(snapshot.tolist(), list(range(32)))
        with tempfile.TemporaryDirectory() as tmp:
            source = _file_backend(
                tmp, storage_model_name("org/model", writer, writer.dtype)
            )
            target = _file_backend(
                tmp, storage_model_name("org/model", reader, reader.dtype)
            )
            self.assertTrue(source.set("page", snapshot))
            fetched = target.get("page", reader.get_dummy_flat_data_page())
            self.assertIsNotNone(fetched)
            reader.set_from_flat_data_page(8, fetched)
        self.assertEqual(reader.transfer._mgr.read_block_bytes(0, 2), bytes(range(16)))
        self.assertEqual(
            reader.transfer._mgr.read_block_bytes(1, 2), bytes(range(16, 32))
        )
        self.assertEqual(reader.transfer._mgr.read_block_bytes(0, 0), bytes(16))

    def test_page_restore_splits_unequal_native_blocks_in_registration_order(self):
        pool = _dma_host_pool(tensor_shapes=[(2, 4, 1, 1, 4), (2, 4, 1, 1, 8)])
        payload = torch.arange(48, dtype=torch.uint8)
        pool.set_from_flat_data_page(4, payload)
        self.assertEqual(pool.transfer._mgr.read_block_bytes(0, 1), bytes(range(16)))
        self.assertEqual(
            pool.transfer._mgr.read_block_bytes(1, 1), bytes(range(16, 48))
        )
        self.assertTrue(torch.equal(pool.get_data_page(4), payload))

    def test_wrong_size_restore_cannot_modify_any_layer(self):
        pool = _dma_host_pool()
        for size in (31, 33):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    pool.set_from_flat_data_page(0, torch.ones(size, dtype=torch.uint8))
                self.assertEqual(pool.transfer._mgr.read_block_bytes(0, 0), bytes(16))
                self.assertEqual(pool.transfer._mgr.read_block_bytes(1, 0), bytes(16))

    def test_a_stage_without_page_tensors_has_empty_pages_and_no_direct_target(self):
        # A pipeline stage with no full-attention layers registers no tensors.
        pool = _dma_host_pool(layer_num=0)
        self.assertIsNone(pool.transfer._mgr)
        page = pool.get_data_page(0)
        self.assertEqual((page.dtype, page.numel()), (torch.uint8, 0))
        self.assertEqual(pool.get_dummy_flat_data_page().numel(), 0)
        pool.set_from_flat_data_page(0, page)
        self.assertIsNone(pool.direct_read_target([0]))

    def test_storage_namespace_rejects_incompatible_pools(self):
        writer = _dma_host_pool()
        incompatible = (
            _dma_host_pool(layer_num=1),
            _dma_host_pool(start_layer=2),
            _dma_host_pool(page_size=2),
            _dma_host_pool(dtype=torch.bfloat16),
            _dma_host_pool(layout="seq-along-lane"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = _file_backend(
                tmp, storage_model_name("org/model", writer, writer.dtype)
            )
            self.assertTrue(store.set("page", writer.get_dummy_flat_data_page()))
            for pool in incompatible:
                with self.subTest(tag=pool.storage_format_tag):
                    reader = _file_backend(
                        tmp, storage_model_name("org/model", pool, pool.dtype)
                    )
                    self.assertFalse(reader.exists("page"))


class TestStorageFormatTagFromRealPools(CustomTestCase):
    """Builds the real device pools on CPU and the host pool through its own
    __init__, so the tag is checked against the live layout attributes rather
    than the fake device pool above."""

    @staticmethod
    def _pools(pool_cls, dtype):
        from sglang_tpu.kv_pool_host import TpuFusedMHATokenToKVPoolHost

        # The seq-along-lane pool asks Pallas for the chip's sublane count,
        # which needs a TPU; stand in tpu7x's 8 sublanes so the pool builds on
        # CPU. The expected tag below is read back from the live buffer anyway.
        def _head_dim_without_tpu(*, head_dim, kv_packing):
            tile = 8 * kv_packing
            return -(-head_dim // tile) * tile

        with patch(
            "sglang_tpu.kv_pool._seq_along_lane_head_dim", _head_dim_without_tpu
        ):
            dev = pool_cls(
                size=4 * PAGE_SIZE,
                page_size=PAGE_SIZE,
                dtype=dtype,
                head_num=2,
                head_dim=128,
                layer_num=LAYER_NUM,
                device="cpu",
                enable_memory_saver=False,
            )
        host = TpuFusedMHATokenToKVPoolHost(
            dev,
            host_to_device_ratio=1.0,
            host_size=0,
            page_size=PAGE_SIZE,
            layout="page_first_fused",
            device="cpu",
        )
        return dev, host

    def test_tag_names_the_live_layout_dtype_and_dims(self):
        from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool, TpuSeqAlongLaneKVPool

        cases = (
            (TpuFusedMHATokenToKVPool, "token-major"),
            (TpuSeqAlongLaneKVPool, "seq-along-lane"),
        )
        tags = set()
        for pool_cls, layout in cases:
            for dtype in (torch.bfloat16, torch.float8_e4m3fn):
                with self.subTest(pool=pool_cls.__name__, dtype=dtype):
                    dev, host = self._pools(pool_cls, dtype)
                    dims = "x".join(
                        str(d) for d in dev.get_fused_kv_buffer(0).shape[1:]
                    )
                    dtype_tag = str(dtype).removeprefix("torch.")
                    expected = (
                        f"tpu-{layout}-hp{dev.kv_pack_heads}-p{dev.kv_packing}"
                        f"-{dtype_tag}-{dims}"
                    )
                    self.assertEqual(host.storage_format_tag, expected)
                    # bf16 packs 2 elements per 32-bit lane, fp8 packs 4.
                    self.assertEqual(dev.kv_packing, 4 // dtype.itemsize)
                    self.assertEqual(
                        host.kv_buffer.shape[2:],
                        tuple(dev.get_fused_kv_buffer(0).shape[1:]),
                    )
                    tags.add(host.storage_format_tag)
                    host.destroy()
        self.assertEqual(len(tags), 4)


if __name__ == "__main__":
    unittest.main()
