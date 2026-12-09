"""L3 pages read in place into a page-major host pool (no staging copy)."""

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import test_gcs_storage_backend as gcs_tests
import torch

from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.kv_pool_host import TpuDMAHostKVPool
from sglang_tpu.raiden_transfer import RaidenKVTransfer

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_SIZE = 4
SIZES = [3, 5]  # bytes per layer block; an object is 8 bytes
PAGES = 4


class LayeredStore(gcs_tests.ObjectStore):
    def batch_read_into_pages(self, keys, page_ids, bases, sizes, num_blocks):
        self.page_read_calls = getattr(self, "page_read_calls", 0) + 1
        self.read_calls += 1
        flags = []
        for key, page in zip(keys, page_ids):
            raw = self.objects.get(key)
            ok = raw is not None and len(raw) == sum(sizes) and page < num_blocks
            if ok:
                at = 0
                for base, size in zip(bases, sizes):
                    ctypes.memmove(base + page * size, raw[at : at + size], size)
                    at += size
            flags.append(ok)
        return flags


class LayeredPool(gcs_tests.HostPool):
    data_page_is_writable_view = False

    def __init__(self):
        super().__init__()
        self.layers = [torch.zeros(PAGES * s, dtype=torch.uint8) for s in SIZES]
        self.size = PAGES * PAGE_SIZE

    def direct_read_target(self, offsets):
        ids = [o // PAGE_SIZE for o in offsets]
        if len(set(ids)) != len(ids):
            return None
        bases = [t.data_ptr() for t in self.layers]
        return ids, (bases, SIZES, PAGES)

    def get_dummy_flat_data_page(self):
        return torch.zeros(sum(SIZES), dtype=torch.uint8)

    def page(self, p):
        return b"".join(
            bytes(t[p * s : (p + 1) * s].tolist()) for t, s in zip(self.layers, SIZES)
        )


class TestDirectHostRead(CustomTestCase):
    def setUp(self):
        fixture = gcs_tests.TestGCSHiCache("test_prefixes_have_separate_namespaces")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.client = self.client = LayeredStore()
        self.store_, _, _ = fixture.store()
        self.pool = LayeredPool()
        self.store_.registered_pools[PoolName.KV] = self.pool
        self.pool.storage_format_tag = "layout-a"

    def put(self, name, data):
        self.put_raw(name, data)

    def put_raw(self, name, data):
        key = self.store_._gcs_object_key(self.store_._get_suffixed_key(name))
        self.client.objects[key] = bytes(data)

    def read(self, keys, pages):
        offsets = torch.tensor([p * PAGE_SIZE + i for p in pages for i in range(4)])
        return self.store_.batch_get_direct(self.pool, keys, offsets)

    def test_pages_land_in_their_layer_blocks_only(self):
        self.put("a", range(1, 9))
        self.put("b", range(11, 19))
        self.assertEqual(self.read(["a", "b"], [2, 0]), [True, True])
        self.assertEqual(self.pool.page(2), bytes(range(1, 9)))
        self.assertEqual(self.pool.page(0), bytes(range(11, 19)))
        self.assertEqual(self.pool.page(1), bytes(8))
        self.assertEqual(self.pool.page(3), bytes(8))

    def test_a_pool_that_declines_keeps_the_staged_copy(self):
        self.put("a", range(1, 9))
        self.assertIsNone(self.read(["a", "a"], [4, 4]))  # one page twice
        self.pool.direct_read_target = lambda offsets: None  # e.g. layout probe failed
        self.assertIsNone(self.read(["a"], [0]))
        plain = SimpleNamespace(page_size=PAGE_SIZE)
        self.assertIsNone(self.store_.batch_get_direct(plain, ["a"], torch.arange(4)))
        # Indices that are not whole pages are never read in place.
        self.pool = LayeredPool()
        self.assertIsNone(
            self.store_.batch_get_direct(self.pool, ["a"], torch.arange(3))
        )

    def test_a_sidecar_pool_with_a_direct_target_is_read_in_place(self):
        sidecar = LayeredPool()
        sidecar.storage_format_tag = "layout-a"
        self.store_.registered_pools[PoolName.SWA] = sidecar
        self.put_raw(self.store_._pool_page_key(PoolName.SWA, "s"), range(21, 29))
        transfer = PoolTransfer(
            name=PoolName.SWA,
            keys=["s"],
            host_indices=torch.arange(8, 12),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        pending = []
        results = self.store_._gcs_batch_io_v2([transfer], write=False, pending=pending)
        self.assertEqual(results, {PoolName.SWA: [True]})
        self.assertEqual(pending, [])  # nothing staged, nothing to install later
        self.assertEqual(sidecar.page(2), bytes(range(21, 29)))
        self.assertEqual(self.pool.page(2), bytes(8))  # the FULL pool is untouched


class TestHostLayoutProbe(CustomTestCase):
    def transfer(self, **spec):
        t = RaidenKVTransfer.__new__(RaidenKVTransfer)
        t._page_tensor_bytes = SIZES
        t.num_host_pages = PAGES
        m = MagicMock()
        m._impl.num_shards = 1
        m._impl.num_layers = 2
        m._impl.has_explicit_pools.return_value = False
        m._impl.pool_staging_summary_native.return_value = {"mode": "full"}
        m.num_pools.return_value = 2
        base = [1 << 20, 1 << 30]

        def pool_spec(layer):
            out = dict(
                num_blocks=PAGES,
                storage_index=layer,
                base_offset_bytes=0,
                block_stride_bytes=SIZES[layer],
                regions=[{}],
            )
            out.update(spec)
            return out

        def ref(layer, block):
            return dict(
                ptr=base[layer] + block * SIZES[layer],
                pool_idx=layer,
                shard_idx=0,
                block_id=block,
                block_stride_bytes=SIZES[layer],
            )

        m.pool_spec.side_effect = pool_spec
        m.get_block_ref.side_effect = ref
        t._mgr = m
        return t, base

    def test_layout_is_per_tensor_base_and_block_size(self):
        t, base = self.transfer()
        self.assertEqual(t.host_page_layout(), (base, SIZES, PAGES))

    def test_a_renamed_raiden_attribute_disables_direct_read_cleanly(self):
        # The probe reads raiden attributes that are not a stable API: a rename must make
        # it return None (staged copy), never raise.
        for path in (
            "_impl",
            "_impl.num_shards",
            "_impl.num_layers",
            "_impl.has_explicit_pools",
            "_impl.pool_staging_summary_native",
            "num_pools",
            "pool_spec",
            "get_block_ref",
        ):
            with self.subTest(missing=path):
                t, _ = self.transfer()
                owner = t._mgr
                *parents, leaf = path.split(".")
                for name in parents:
                    owner = getattr(owner, name)
                delattr(owner, leaf)
                self.assertIsNone(t.host_page_layout())

    def test_unexpected_geometry_keeps_the_staged_copy(self):
        for spec in (
            dict(block_stride_bytes=64),
            dict(num_blocks=PAGES + 1),
            dict(base_offset_bytes=8),
            dict(regions=[{}, {}]),
        ):
            with self.subTest(spec=spec):
                t, _ = self.transfer(**spec)
                self.assertIsNone(t.host_page_layout())
        t, _ = self.transfer()
        wrong_refs = (
            (
                "last block not contiguous",
                lambda r, layer, block: r.update(ptr=r["ptr"] + 1) if block else None,
            ),
            ("wrong pool_idx", lambda r, layer, block: r.update(pool_idx=layer + 1)),
            ("wrong shard_idx", lambda r, layer, block: r.update(shard_idx=1)),
            ("wrong block_id", lambda r, layer, block: r.update(block_id=block + 1)),
        )
        for name, corrupt in wrong_refs:
            with self.subTest(ref=name):
                t, _ = self.transfer()
                real = t._mgr.get_block_ref.side_effect

                def bad(layer, block, real=real, corrupt=corrupt):
                    ref = real(layer, block)
                    corrupt(ref, layer, block)
                    return ref

                t._mgr.get_block_ref.side_effect = bad
                self.assertIsNone(t.host_page_layout())
        t, _ = self.transfer()
        t._mgr._impl.num_shards = 2
        self.assertIsNone(t.host_page_layout())
        t, _ = self.transfer()
        del t._mgr.get_block_ref  # an older raiden without the pool API
        t._mgr.get_block_ref = MagicMock(side_effect=AttributeError)
        self.assertIsNone(t.host_page_layout())


class TestPoolDirectTarget(CustomTestCase):
    def pool(self):
        p = TpuDMAHostKVPool.__new__(TpuDMAHostKVPool)
        p.page_size = PAGE_SIZE
        p.size = PAGES * PAGE_SIZE
        p.size_per_token = 2  # 4 tokens x 2 bytes = the 8-byte object
        p._host_page_translator = None
        p.transfer = SimpleNamespace(host_page_layout=lambda: ([1, 2], SIZES, PAGES))
        return p

    def test_duplicate_or_mismatched_pages_decline(self):
        self.assertIsNone(self.pool().direct_read_target([4, 4]))
        p = self.pool()
        p.size_per_token = 3
        self.assertIsNone(p.direct_read_target([0]))
        p = self.pool()
        p.transfer = SimpleNamespace(host_page_layout=lambda: None)
        self.assertIsNone(p.direct_read_target([0]))
        p = self.pool()
        p._host_page_translator = lambda ids: ids
        self.assertIsNone(p.direct_read_target([0]))


if __name__ == "__main__":
    unittest.main()
