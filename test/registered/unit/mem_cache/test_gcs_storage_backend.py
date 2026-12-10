"""GCS HiCache contract tests with real CPU buffers and an in-memory transport."""

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs as shared_envs
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.unified_cache.components.base import CacheTransferPhase
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hicache.gcs.reaper import time_bucket_name
from sglang_tpu.hicache.gcs.storage_backend import HiCacheGCS
from sglang_tpu.hooks.hicache_gcs import trim_swa_backup

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class ObjectStore:
    def __init__(self):
        self.objects = {}
        self.read_calls = self.write_calls = self.exists_calls = 0

    def batch_write_from_ptrs(self, keys, ptrs, sizes):
        self.write_calls += 1
        for key, ptr, size in zip(keys, ptrs, sizes):
            self.objects[key] = ctypes.string_at(ptr, size)
        return [True] * len(keys)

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

    def batch_exists(self, keys):
        self.exists_calls += 1
        return [key in self.objects for key in keys]

    def list_dirs(self, prefix):
        return sorted(
            {
                prefix + k[len(prefix) :].split("/")[0] + "/"
                for k in self.objects
                if k.startswith(prefix) and "/" in k[len(prefix) :]
            }
        )

    def list_objects(self, prefix):
        raise AssertionError(
            "prefix lookup must check requested keys, not list the bucket"
        )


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


class TestGCSHiCache(CustomTestCase):
    def test_prefixes_have_separate_namespaces(self):
        page = torch.ones(12, dtype=torch.uint8)
        self.assertTrue(self.store()[0].set("a", page))
        self.assertEqual(self.store()[0].batch_exists(["a"]), 1)
        other = self.store(gcs_uri="gs://unit-test/other")[0]
        self.assertEqual(other.batch_exists(["a"]), 0)

    def test_max_gb_is_the_total_across_per_rank_prefixes(self):
        shared = self.store(max_gb=16)[0]
        per_rank = self.store(max_gb=16, gcs_uri="gs://unit-test/shared/{tp_rank}")[0]
        self.assertEqual(shared._reaper._max_bytes, 16 * 2**30)
        self.assertEqual(per_rank._reaper._max_bytes, 16 * 2**30 // 16)

    def setUp(self):
        self.client = ObjectStore()
        self.now = 1_800_000_000.0  # 2027-01-15 08:00:00 UTC

    def store(self, rank=0, pool_tag="layout-a", mla=False, max_gb=12, **extra):
        cfg = HiCacheStorageConfig(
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
            extra_config={
                "gcs_uri": "gs://unit-test/shared",
                **extra,
            },
        )
        with (
            patch(
                "sglang_tpu.hicache.gcs.client.load_gcs_client_extension",
                return_value=object(),
            ),
            patch(
                "sglang_tpu.hicache.gcs.client.get_gcs_client",
                return_value=self.client,
            ),
            tpu_envs.SGLANG_TPU_HICACHE_GCS_MAX_GB.override(max_gb),
        ):
            store = HiCacheGCS(cfg)
        pool, swa = HostPool(), HostPool(pool_tag)
        store.register_mem_host_pool_v2(pool, PoolName.KV)
        store.register_mem_host_pool_v2(swa, PoolName.SWA)
        store._now = lambda: self.now
        return store, pool, swa

    def test_factory_builds_the_gcs_backend_by_name(self):
        from sglang.srt.mem_cache.storage.backend_factory import StorageBackendFactory
        from sglang_tpu.hooks.hicache_gcs import register_gcs_hicache

        register_gcs_hicache()
        registered = StorageBackendFactory._registry["gcs"]
        self.assertIs(registered["loader"](), HiCacheGCS)

    def test_trailing_lookup_checks_endpoint_and_preserves_partial_hits(self):
        store, _, _ = self.store()
        keys = [f"page-{i}" for i in range(12)]
        window = PoolTransfer(
            name=PoolName.SWA, keys=keys[-2:], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )

        def names(pool):
            return [store._get_component_key(k, pool) for k in keys]

        newest = time_bucket_name(self.now)
        recent = [time_bucket_name(self.now - i * 3600) for i in range(3)]

        def spread(suffixed):
            return [store._gcs_object_key(k, b) for k in suffixed for b in recent]

        full, swa = names(PoolName.KV), names(PoolName.SWA)
        for full_end, sidecars, expected in (
            (12, [10, 11], 12),
            (12, [3, 4, 10], 5),
            (7, [5, 6, 10, 11], 7),
            (1, [0], 1),
            (0, [10, 11], 0),
        ):
            with self.subTest(full_end=full_end, sidecars=sidecars):
                self.client.objects = dict.fromkeys(
                    store._gcs_object_key(k, newest)
                    for k in full[:full_end] + [swa[i] for i in sidecars]
                )
                with patch.object(
                    self.client, "batch_exists", wraps=self.client.batch_exists
                ) as lookups:
                    result = store.batch_exists_v2(keys, [window])
                self.assertEqual(result.kv_hit_pages, expected)
                self.assertEqual(
                    result.extra_pool_hit_pages.get(PoolName.KV, 0), full_end
                )
                self.assertEqual(
                    result.extra_pool_hit_pages.get(PoolName.SWA, 0), expected
                )
                batches = [c.args[0] for c in lookups.call_args_list]
                # A full hit is settled by the first and last page and the SWA tail
                # alone, in the recent buckets.
                self.assertEqual(batches[0], spread(full[:1] + full[-1:] + swa[-2:]))
                if expected == len(keys):
                    self.assertEqual(len(batches), 1)
                    continue
                if full_end == 0:
                    # No first page: a miss after the recent buckets and one search
                    # for page 0 in the older ones, without probing every page.
                    self.assertEqual(len(batches), 2)
                    self.assertNotIn(spread(full + swa[-2:]), batches)
                    continue
                self.assertIn(spread(full + swa[-2:]), batches)

    def test_kv_only_lookup_stops_at_a_hole_before_the_last_page(self):
        """A failed page inside a write batch can leave later pages stored. P/D
        decode commits to the reported length before reading, so reporting past
        the hole fails the request instead of falling back."""
        store, _, _ = self.store()
        keys = [f"page-{i}" for i in range(6)]
        names = [
            store._gcs_object_key(store._get_component_key(k, PoolName.KV))
            for k in keys
        ]
        self.client.objects = dict.fromkeys(names[:2] + names[3:])
        self.assertEqual(store.batch_exists(keys), 2)

    def test_a_partial_hit_reports_each_restorable_length_and_a_full_hit_none(self):
        """Core intersects the restorable lengths of all ranks. A partial hit has probed
        every window up to its last stored page, so it reports exactly the lengths it
        can restore. A full hit probed only its last window and reports none, which
        core reads as every shorter length."""
        store, _, _ = self.store()
        keys = [f"page-{i}" for i in range(8)]
        window = PoolTransfer(
            name=PoolName.SWA, keys=keys[-2:], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        newest = time_bucket_name(self.now)

        def lookup(full_pages, swa_pages):
            self.client.objects = dict.fromkeys(
                store._gcs_object_key(store._get_component_key(keys[i], pool), newest)
                for pool, pages in (
                    (PoolName.KV, range(full_pages)),
                    (PoolName.SWA, swa_pages),
                )
                for i in pages
            )
            return store.batch_exists_v2(keys, [window])

        # Windows end at pages 3, 6 and 7; the ones that would end at 4 and 5 have a hole.
        partial = lookup(7, [1, 2, 4, 5, 6])
        self.assertEqual(partial.kv_hit_pages, 7)
        self.assertEqual(partial.restorable_prefix_pages, [3, 6, 7])
        full = lookup(8, [6, 7])
        self.assertEqual(full.kv_hit_pages, 8)
        self.assertIsNone(full.restorable_prefix_pages)

    def test_a_lookup_gives_up_once_the_bucket_has_not_answered_for_its_budget(self):
        """A stalled bucket answers each probe call only at the client's deadline, and
        one lookup makes several calls in a row. After its budget the lookup is a miss
        without further calls, so a stalled bucket cannot hold the prefetch thread
        for long."""
        store, _, _ = self.store()
        keys = [f"page-{i}" for i in range(12)]
        window = PoolTransfer(
            name=PoolName.SWA, keys=keys[-2:], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        clock = [0.0]
        store._monotonic = lambda: clock[0]

        def stalled(names):
            clock[0] += 11.0  # the call returned at its deadline
            return [False] * len(names)

        with patch.object(self.client, "batch_exists", side_effect=stalled) as probes:
            self.assertEqual(store.batch_exists_v2(keys, [window]).kv_hit_pages, 0)
            self.assertEqual(probes.call_count, 1)
            self.assertEqual(store.batch_exists(keys), 0)
            self.assertEqual(probes.call_count, 2)

    def test_only_the_last_swa_window_of_a_node_is_written(self):
        """Every page of a node used to get an SWA object though a restore reads
        only the window at the node end. With SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP
        the plugin hook trims each node's SWA transfer to one window; a hit then ends at a
        node end, a prefix that stops inside a node recomputes, and no window has a
        hole."""
        store, _, _ = self.store()
        component = SimpleNamespace(
            full_window_pages=2, cache=SimpleNamespace(buffer_pipeline=None)
        )
        for node in (["a0", "a1", "a2", "a3"], ["b0", "b1", "b2", "b3"]):
            swa = PoolTransfer(
                name=PoolName.SWA,
                keys=node,
                host_indices=torch.arange(16),
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
            with patch.object(
                shared_envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP,
                "get",
                return_value=True,
            ):
                (swa,) = trim_swa_backup(
                    lambda *args, **kwargs: [swa],
                    component,
                    None,
                    CacheTransferPhase.BACKUP_STORAGE,
                )
            self.assertEqual(swa.keys, node[-2:])
            self.assertEqual(swa.host_indices.tolist(), list(range(8, 16)))
            kv = PoolTransfer(
                name=PoolName.KV, keys=node, host_indices=torch.arange(16)
            )
            store.batch_set_v2([kv, swa])
        stored_swa = [k for k in self.client.objects if f".{PoolName.SWA}." in k]
        self.assertEqual(len(stored_swa), 4)

        def hit(keys):
            window = PoolTransfer(
                name=PoolName.SWA,
                keys=keys[-2:],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
            return store.batch_exists_v2(keys, [window]).kv_hit_pages

        a, b = ["a0", "a1", "a2", "a3"], ["b0", "b1", "b2", "b3"]
        self.assertEqual(hit(a + b), 8)  # the prompt end
        self.assertEqual(hit(a + b + ["c0", "c1"]), 8)  # longer prompt, same turn 1
        self.assertEqual(hit(a + ["c0", "c1", "c2"]), 4)  # shares node a's end
        self.assertEqual(hit(a[:3] + ["c0", "c1"]), 0)  # ends inside a node

    def test_the_swa_trim_leaves_every_other_transfer_as_it_is(self):
        """Only a storage backup longer than one window is cut, and only with the
        tail-only switch on and no buffer pipeline (which tracks every page)."""

        def trim(
            keys, phase=CacheTransferPhase.BACKUP_STORAGE, tail_only=True, **cache
        ):
            cache.setdefault("buffer_pipeline", None)
            component = SimpleNamespace(
                full_window_pages=2, cache=SimpleNamespace(**cache)
            )
            made = keys and [
                PoolTransfer(
                    name=PoolName.SWA,
                    keys=list(keys),
                    host_indices=torch.arange(4 * len(keys)),
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]
            with patch.object(
                shared_envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP,
                "get",
                return_value=tail_only,
            ):
                got = trim_swa_backup(lambda *a, **k: made, component, None, phase)
            return made, got

        for case in (
            {"keys": "a"},  # shorter than the window
            {"keys": "ab"},  # exactly the window
            {"keys": "abc", "tail_only": False},
            {"keys": "abc", "phase": CacheTransferPhase.PREFETCH},
            {"keys": "abc", "phase": CacheTransferPhase.BACKUP_HOST},
            {"keys": "abc", "buffer_pipeline": object()},
            {"keys": None},  # the component has nothing to back up
            {"keys": []},
        ):
            with self.subTest(**case):
                made, got = trim(**case)
                if not made:
                    self.assertIs(got, made)
                else:
                    self.assertEqual(len(got), 1)
                    self.assertIs(got[0], made[0])
        made, (cut,) = trim("abc")
        self.assertEqual(cut.keys, ["b", "c"])
        self.assertEqual(cut.host_indices.tolist(), list(range(4, 12)))
        # The transfer the tree built is not modified in place.
        self.assertEqual(made[0].keys, ["a", "b", "c"])

    @staticmethod
    def transfers():
        return [
            PoolTransfer(name=name, keys=["a", "b"], host_indices=torch.arange(8))
            for name in (PoolName.KV, PoolName.SWA)
        ]

    def test_v2_batches_all_pages_and_fresh_instance_reads_them(self):
        writer, full, swa = self.store()
        full.rows[:2] = torch.arange(24).reshape(2, 12)
        swa.rows[:2] = 100 + torch.arange(24).reshape(2, 12)
        self.assertTrue(
            all(all(v) for v in writer.batch_set_v2(self.transfers()).values())
        )
        self.assertEqual(self.client.write_calls, 1)
        reader, full_b, swa_b = self.store()
        self.assertEqual(
            reader.batch_exists_v2(["a", "b"], self.transfers()).kv_hit_pages, 2
        )
        self.assertTrue(
            all(all(v) for v in reader.batch_get_v2(self.transfers()).values())
        )
        self.assertEqual(self.client.read_calls, 1)
        self.assertTrue(torch.equal(full.rows[:2], full_b.rows[:2]))
        self.assertTrue(torch.equal(swa.rows[:2], swa_b.rows[:2]))

    def test_sidecar_layout_and_rank_are_isolated(self):
        writer, _, _ = self.store()
        writer.batch_set_v2(self.transfers())
        wrong_layout, _, _ = self.store(pool_tag="layout-b")
        self.assertEqual(
            wrong_layout.batch_exists_v2(["a", "b"], self.transfers()).kv_hit_pages, 0
        )
        wrong_rank, _, _ = self.store(rank=1)
        self.assertEqual(
            wrong_rank.batch_exists_v2(["a", "b"], self.transfers()).kv_hit_pages, 0
        )

    def test_invalid_cpu_pointer_inputs_are_rejected(self):
        store, _, _ = self.store()
        with self.assertRaises(ValueError):
            store.batch_set(["a", "b"], [torch.zeros(4)])
        with self.assertRaises(ValueError):
            store.batch_get(["a"], [torch.empty(4, device="meta")])

    def test_transport_exception_is_a_miss_not_a_prefetch_thread_crash(self):
        store, _, _ = self.store()
        with patch.object(
            self.client, "batch_read_into_ptrs", side_effect=RuntimeError("unavailable")
        ):
            self.assertEqual(store.batch_get(["x"], [torch.zeros(4)]), [None])

    def object_name(self, store, key, pool=PoolName.KV):
        return store._gcs_object_key(store._get_component_key(key, pool))

    def test_pages_keep_their_bytes_between_any_host_slots(self):
        """A page is stored from the slot its host indices name and restored into the
        slot the reader names. No other row of either pool changes."""
        writer, full, _ = self.store()
        full.rows[:] = torch.arange(48, dtype=torch.uint8).reshape(4, 12)
        out = PoolTransfer(
            name=PoolName.KV,
            keys=["a", "b"],
            host_indices=torch.cat([torch.arange(12, 16), torch.arange(0, 4)]),
        )
        self.assertEqual(writer.batch_set_v2([out]), {PoolName.KV: [True, True]})
        self.assertEqual(
            self.client.objects,
            {
                self.object_name(writer, "a"): bytes(full.rows[3].tolist()),
                self.object_name(writer, "b"): bytes(full.rows[0].tolist()),
            },
        )
        reader, full_b, _ = self.store()
        full_b.rows[:] = 255
        back = PoolTransfer(
            name=PoolName.KV, keys=["a", "b"], host_indices=torch.arange(4, 12)
        )
        self.assertEqual(reader.batch_get_v2([back]), {PoolName.KV: [True, True]})
        self.assertEqual(full_b.rows[1].tolist(), full.rows[3].tolist())
        self.assertEqual(full_b.rows[2].tolist(), full.rows[0].tolist())
        self.assertTrue((full_b.rows[[0, 3]] == 255).all())

    def test_a_wrong_sized_or_absent_object_is_a_miss_that_leaves_its_row_alone(self):
        store, full, _ = self.store()
        self.client.objects = {
            self.object_name(store, "short"): b"x" * 11,
            self.object_name(store, "long"): b"x" * 13,
            self.object_name(store, "ok"): bytes(range(12)),
        }
        full.rows[:] = 7
        transfer = PoolTransfer(
            name=PoolName.KV,
            keys=["short", "long", "ok", "absent"],
            host_indices=torch.arange(16),
        )
        self.assertEqual(
            store.batch_get_v2([transfer]), {PoolName.KV: [False, False, True, False]}
        )
        self.assertEqual(full.rows[2].tolist(), list(range(12)))
        self.assertTrue((full.rows[[0, 1, 3]] == 7).all())

    def test_host_indices_that_are_not_whole_pages_store_nothing(self):
        store, _, _ = self.store()
        misaligned, negative, short = (
            torch.arange(1, 5),
            torch.arange(-4, 0),
            torch.arange(3),
        )
        for indices in (misaligned, negative, short):
            with self.subTest(indices=indices.tolist()):
                transfer = PoolTransfer(
                    name=PoolName.KV, keys=["a"], host_indices=indices
                )
                self.assertEqual(store.batch_set_v2([transfer]), {PoolName.KV: [False]})
                self.assertEqual(store.batch_get_v2([transfer]), {PoolName.KV: [False]})
        self.assertEqual(self.client.objects, {})
        self.assertEqual(self.client.write_calls + self.client.read_calls, 0)
        # A bad page beside a good one: only the good one is stored.
        mixed = PoolTransfer(
            name=PoolName.KV,
            keys=["good", "bad"],
            host_indices=torch.cat([torch.arange(4), misaligned + 4]),
        )
        self.assertEqual(store.batch_set_v2([mixed]), {PoolName.KV: [True, False]})
        self.assertEqual(list(self.client.objects), [self.object_name(store, "good")])

    def test_a_write_reports_each_page_and_a_broken_answer_claims_none(self):
        store, full, _ = self.store()
        kv = PoolTransfer(
            name=PoolName.KV, keys=["a", "b", "c"], host_indices=torch.arange(12)
        )
        pages = [full.rows[i] for i in range(3)]
        with patch.object(
            self.client, "batch_write_from_ptrs", return_value=[True, False, True]
        ):
            self.assertEqual(
                store.batch_set_v2([kv]), {PoolName.KV: [True, False, True]}
            )
            # The page-list call is all or nothing, which is what ends a backup.
            self.assertFalse(store.batch_set(["a", "b", "c"], pages))
        for broken in (
            {"return_value": [True, True]},
            {"side_effect": RuntimeError("stream reset")},
        ):
            with self.subTest(**broken):
                with patch.object(self.client, "batch_write_from_ptrs", **broken):
                    self.assertEqual(
                        store.batch_set_v2([kv]), {PoolName.KV: [False, False, False]}
                    )
                    self.assertFalse(store.batch_set(["a", "b", "c"], pages))

    def test_a_short_read_answer_is_a_miss_for_every_page(self):
        store, _, _ = self.store()
        store.batch_set(["a", "b"], [torch.ones(12, dtype=torch.uint8)] * 2)
        targets = [torch.zeros(12, dtype=torch.uint8) for _ in range(2)]
        with patch.object(self.client, "batch_read_into_ptrs", return_value=[True]):
            self.assertEqual(store.batch_get(["a", "b"], targets), [None, None])

    def test_a_strided_page_is_stored_and_restored_as_its_logical_bytes(self):
        store, _, _ = self.store()
        source = torch.arange(24, dtype=torch.uint8)[::2]
        self.assertFalse(source.is_contiguous())
        self.assertTrue(store.set("strided", source))
        self.assertEqual(
            self.client.objects[self.object_name(store, "strided")],
            bytes(source.tolist()),
        )
        backing = torch.zeros(24, dtype=torch.uint8)
        target = backing[::2]
        self.assertIs(store.get("strided", target), target)
        self.assertEqual(target.tolist(), source.tolist())
        self.assertTrue((backing[1::2] == 0).all())

    def test_empty_batches_make_no_transport_calls(self):
        store, _, _ = self.store()
        self.assertTrue(store.batch_set([], []))
        self.assertEqual(store.batch_get([], []), [])
        self.assertEqual(store.batch_exists([]), 0)
        empty = PoolTransfer(name=PoolName.KV, keys=[], host_indices=torch.arange(0))
        self.assertEqual(store.batch_set_v2([empty]), {PoolName.KV: []})
        self.assertEqual(store.batch_get_v2([empty]), {PoolName.KV: []})
        self.assertEqual(
            self.client.write_calls + self.client.read_calls + self.client.exists_calls,
            0,
        )

    def test_a_rewritten_page_is_one_object_per_hour_and_reads_take_the_newest(self):
        """Writing a stored page again replaces its object within the hour. In a later
        hour it is a second object, which the reaper removes with the old hour."""
        store, _, _ = self.store()
        old = torch.arange(12, dtype=torch.uint8)
        self.assertTrue(store.set("a", old))
        self.assertTrue(store.set("a", old))
        self.assertEqual(len(self.client.objects), 1)
        self.now += 3600
        new = old + 100
        self.assertTrue(store.set("a", new))
        self.assertEqual(len(self.client.objects), 2)
        for reader in (store, self.store()[0]):  # remembered hour, then a fresh lookup
            self.assertEqual(reader.batch_exists(["a"]), 1)
            got = torch.zeros(12, dtype=torch.uint8)
            self.assertIsNotNone(reader.get("a", got))
            self.assertEqual(got.tolist(), new.tolist())

    def test_a_restore_writes_nothing(self):
        writer, _, _ = self.store()
        writer.batch_set_v2(self.transfers())
        writes, objects = self.client.write_calls, dict(self.client.objects)
        reader, _, _ = self.store()
        reader.batch_exists_v2(["a", "b"], self.transfers())
        reader.batch_get_v2(self.transfers())
        self.assertEqual(self.client.write_calls, writes)
        self.assertEqual(self.client.objects, objects)


if __name__ == "__main__":
    unittest.main()
