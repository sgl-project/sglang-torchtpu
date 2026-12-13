"""Build `HiCacheGCS` test stores with an in-memory object store and a host pool."""

import ctypes
import hashlib
import threading
import zlib
from types import SimpleNamespace
from unittest.mock import patch

import torch
from typing_extensions import override

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.hicache.gcs.backend import HiCacheGCS
from sglang_tpu.hicache.gcs.config import GcsConfig
from sglang_tpu.hicache.gcs.gc import GcsGCWorker
from sglang_tpu.hicache.gcs.layout import GcsStorageLayout
from sglang_tpu.hicache.gcs.page_access import PageAccessLog

_HOUR = 3600
_I = 300
_T0 = 1_800_000_000.0  # 2027-01-15 08:00:00 UTC
_JOIN_SECS = 20
_ROOT = "shared"
REAL_START_WORKERS = HiCacheGCS._start_workers

register_cpu_ci(est_time=0, suite="base-a-test-cpu", disabled="GCS test helper")


def page_hash(name):
    """A 64-hex page hash for a test page name (the GC records it as is)."""
    return hashlib.sha256(name.encode()).hexdigest()


class ObjectStore:
    LIST_ENTRY_FIELDS = ("name", "size", "create_time_us")

    # The native client's constructor parameters, which the extension check looks for.
    def __init__(self, bucket=None, num_channels=0, *, appendable=False):
        self.objects = {}
        self.created_us = {}
        self.clock = lambda: _T0  # tests move it to age objects
        self.read_calls = self.write_calls = self.exists_calls = self.list_calls = 0

    def batch_exists(self, keys):
        self.exists_calls += 1
        return [key in self.objects for key in keys]

    def list_objects(self, prefix):
        self.list_calls += 1
        return [
            (k, len(v), self.created_us.get(k, 0))
            for k, v in self.objects.items()
            if k.startswith(prefix)
        ]

    def put_bytes(self, key, data):
        self.write_calls += 1
        self.objects[key] = data
        self._stamp(key)
        return True

    def get_bytes(self, key, size):
        self.read_calls += 1
        data = self.objects.get(key)
        return data if data is not None and len(data) == size else None

    def batch_read_into_ptrs(self, keys, ptrs, sizes):
        self.read_calls += 1
        flags = []
        for key, ptr, size in zip(keys, ptrs, sizes):
            raw = self.objects.get(key)
            ok = raw is not None and len(raw) == size
            if ok:
                ctypes.memmove(ptr, raw, size)
            flags.append(ok)
        return flags

    def batch_read_into_page_groups(self, keys, groups):
        raise NotImplementedError("grouped reads require the layered fake")

    def batch_read_into_pages(self, keys, page_ids, bases, sizes, num_blocks):
        raise NotImplementedError("direct host reads use the fake in that test file")

    def batch_write_from_ptrs(self, keys, ptrs, sizes):
        self.write_calls += 1
        for key, ptr, size in zip(keys, ptrs, sizes):
            self.objects[key] = ctypes.string_at(ptr, size)
            self._stamp(key)
        return [True] * len(keys)

    def create_if_absent(self, key):
        if key in self.objects:
            return False
        self.objects[key] = b""
        self._stamp(key)
        return True

    def batch_delete(self, names):
        # Like the native client, an object that is already gone counts as deleted.
        for n in names:
            self.objects.pop(n, None)
            self.created_us.pop(n, None)
        return len(names), None

    def stats(self):
        return {}

    def _stamp(self, key):
        self.created_us[key] = int(self.clock() * 1e6)


# Stands in for the loaded `sglang_gcs_client` module.
FAKE_EXTENSION = SimpleNamespace(GcsClient=ObjectStore)


class HostPool:
    page_size = 4

    def __init__(self, tag="layout-a"):
        self.storage_format_tag = tag
        self.rows = torch.zeros((4, 12), dtype=torch.uint8)

    def get_data_page(self, token_index, flat=True):
        return self.rows[token_index // self.page_size].view(-1)

    def get_dummy_flat_data_page(self):
        return torch.empty_like(self.rows[0])

    def set_from_flat_data_page(self, token_index, data):
        self.get_data_page(token_index).copy_(data)


def _storage_config(rank=0, mla=False, config=None, **extra):
    defaults = dict(
        tp_rank=rank,
        tp_size=16,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        model_name="muse-revision-layout",
        is_mla_model=mla,
        enable_storage_metrics=False,
        is_page_first_layout=False,
        extra_config={"gcs_uri": "gs://unit-test/shared", "gcs_max_gb": 12, **extra},
    )
    return HiCacheStorageConfig(**{**defaults, **(config or {})})


def gc_layout():
    return GcsStorageLayout(
        root=_ROOT,
        num_shards=GcsConfig.DEFAULT_NUM_SHARDS,
        storage_config=_storage_config(config={"tp_size": 1}),
        pools={PoolName.KV: HostPool(), PoolName.SWA: HostPool()},
    )


class GcsStoreFixture:
    """Mixin for test cases that need a HiCacheGCS over an in-memory object store."""

    def setUp(self):
        # Only lifecycle tests start threads and register a signal handler.
        patcher = patch.object(HiCacheGCS, "_start_workers")
        self.start_workers = patcher.start()
        self.addCleanup(patcher.stop)
        self.client = ObjectStore()
        self.now = _T0

    def store(
        self,
        rank=0,
        pool_tag="layout-a",
        mla=False,
        config=None,
        **extra,
    ):
        cfg = _storage_config(rank, mla, config, **extra)
        with patch(
            "sglang_tpu.hicache.gcs.backend.get_gcs_client", return_value=self.client
        ) as self.get_client:
            store = HiCacheGCS(cfg)
        pool, swa = HostPool(), HostPool(pool_tag)
        store.register_mem_host_pool_v2(pool, PoolName.KV)
        if not mla:  # MLA stores register no sidecar pool
            store.register_mem_host_pool_v2(swa, PoolName.SWA)
        self.client.clock = lambda: self.now
        return store, pool, swa


def _in_shard(n, shard="01", *, prefix="page"):
    """n distinct full page hashes of one shard."""
    layout = gc_layout()
    assert shard in layout.shard_names
    out, i = [], 0
    while len(out) < n:
        h = page_hash(f"{prefix}-{shard}-{i}")
        i += 1
        if layout.shard_name(h) == shard:
            out.append(h)
    return out


def _value(pool, key):
    """The bytes of one page: distinct per pool and key, so a wrong page is visible."""
    return torch.full(
        (12,), zlib.crc32(f"{pool}/{key}".encode()) % 251, dtype=torch.uint8
    )


class _HitBase(GcsStoreFixture):
    def fresh(self):
        self.client = ObjectStore()

    def writer(self, rank=0):
        return self.store(rank=rank)[0]

    @staticmethod
    def tail(key):
        return PoolTransfer(
            name=PoolName.SWA, keys=[key], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )

    def assert_reads(self, store, keys, pool=PoolName.KV):
        """Every page reads back with the bytes written for it."""
        for key in keys:
            buf = torch.zeros(12, dtype=torch.uint8)
            got = store._io.read([(key, pool)], [buf])[0]
            self.assertIsNotNone(
                got, f"{pool} page {key} is stored but the read missed"
            )
            self.assertTrue(
                torch.equal(buf, _value(pool, key)), f"wrong bytes for {key}"
            )

    def read_flags(self, store, keys, pool=PoolName.KV):
        bufs = [torch.zeros(12, dtype=torch.uint8) for _ in keys]
        got = store._io.read([(k, pool) for k in keys], bufs)
        for key, buf, r in zip(keys, bufs, got):
            if r is not None:
                self.assertTrue(torch.equal(buf, _value(pool, key)))
        return [r is not None for r in got]

    def write(self, store, keys, at, pool=PoolName.KV):
        self.now = at
        self.client.clock = lambda: self.now
        pages = [(k, pool) for k in keys]
        flags = store._io.write(pages, [_value(pool, k) for k in keys])
        self.assertTrue(all(flags))

    def drop(self, store, key, pool=PoolName.KV):
        """Deletes the stored page, as a failed write or an eviction leaves it."""
        name = "/" + store._layout.page_path(key, pool).rsplit("/", 1)[-1]
        for obj in [o for o in self.client.objects if o.endswith(name)]:
            del self.client.objects[obj]


class HookedStore(ObjectStore):
    """Thread-safe object store; `before_read(key)` runs before each object of a
    batch, outside the lock, so a test can pause a batch between pages."""

    def __init__(self):
        super().__init__()
        self.lock = threading.RLock()
        self.before_read = lambda key: None

    @override
    def batch_exists(self, keys):
        with self.lock:
            return super().batch_exists(keys)

    @override
    def list_objects(self, prefix):
        with self.lock:
            return super().list_objects(prefix)

    @override
    def put_bytes(self, key, data):
        with self.lock:
            return super().put_bytes(key, data)

    @override
    def get_bytes(self, key, size):
        self.before_read(key)
        with self.lock:
            return super().get_bytes(key, size)

    @override
    def batch_read_into_ptrs(self, keys, ptrs, sizes):
        flags = []
        for key, ptr, size in zip(keys, ptrs, sizes):
            self.before_read(key)
            with self.lock:
                flags += super().batch_read_into_ptrs([key], [ptr], [size])
        return flags

    @override
    def batch_write_from_ptrs(self, keys, ptrs, sizes):
        with self.lock:
            return super().batch_write_from_ptrs(keys, ptrs, sizes)

    @override
    def create_if_absent(self, key):
        with self.lock:
            return super().create_if_absent(key)

    @override
    def batch_delete(self, names):
        with self.lock:
            return super().batch_delete(names)


class _RaceBase(GcsStoreFixture):
    @override
    def setUp(self):
        super().setUp()
        self.client = HookedStore()
        self.client.clock = lambda: self.now

    def node(self, rank=0):
        store, _, _ = self.store(rank=rank)
        return store

    @staticmethod
    def keys(prefix, n):
        """Keep all keys in the same shard for the sweep."""
        return _in_shard(n, prefix=prefix)

    @staticmethod
    def tail(key):
        return PoolTransfer(
            name=PoolName.SWA, keys=[key], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )

    def read(self, store, keys, pool=PoolName.KV):
        """Read flags; every page reported read must hold exactly its own bytes."""
        bufs = [torch.zeros(12, dtype=torch.uint8) for _ in keys]
        got = store._io.read([(k, pool) for k in keys], bufs)
        for key, buf, r in zip(keys, bufs, got):
            if r is not None:
                self.assertTrue(
                    torch.equal(buf, _value(pool, key)), f"wrong bytes for {key}"
                )
        return [r is not None for r in got]

    def write(self, store, keys, pool=PoolName.KV):
        return store._io.write(
            [(k, pool) for k in keys], [_value(pool, k) for k in keys]
        )

    def record(self, keys, at):
        """Logs the keys as used at time `at` (the log object's creation time)."""
        self.now = at
        recorder = PageAccessLog(
            self.client, gc_layout(), interval=_I, writer_id="t", now=lambda: at
        )
        recorder.record((h, PoolName.KV) for h in keys)
        self.assertTrue(recorder._flush(before=float("inf")))

    def sweeper(self, node=None, shard_bytes=1):
        """A GC that sweeps every shard of this store with `shard_bytes` of capacity per
        shard, at the fake clock; `._sweep_window(self.now)` is one sweep."""
        node = node or self.node()
        worker = GcsGCWorker(
            client=self.client,
            layout=node._layout,
            access_log=PageAccessLog(
                self.client,
                node._layout,
                interval=_I,
                writer_id="t",
                now=lambda: self.now,
            ),
            interval=_I,
            max_bytes=shard_bytes * len(node._layout.shard_names),
            stats=node._stats,
            now=lambda: self.now,
        )
        worker._wait_until = lambda when: False  # Manual sweeps use a frozen clock.
        return worker

    def run_threads(self, *fns):
        errors = []

        def wrap(fn):
            try:
                fn()
            except BaseException as exc:  # surfaced in the main thread
                errors.append(exc)

        threads = [threading.Thread(target=wrap, args=(fn,)) for fn in fns]
        for t in threads:
            t.start()
        for t in threads:
            t.join(_JOIN_SECS)
            self.assertFalse(t.is_alive(), "a racing operation hung")
        if errors:
            raise errors[0]

    def pause_at(self, hook, key_part):
        """Makes `hook` block at the first object whose name contains `key_part`; returns
        (reached, resume) events."""
        reached, resume = threading.Event(), threading.Event()

        def gate(key):
            if key_part in key and not reached.is_set():
                reached.set()
                resume.wait(_JOIN_SECS)

        setattr(self.client, hook, gate)
        return reached, resume
