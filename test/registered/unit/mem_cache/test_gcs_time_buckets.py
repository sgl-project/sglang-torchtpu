"""GCS time-bucketed keys, the bucketed lookup and the bucket reaper, on a fake clock."""

import unittest
from unittest.mock import patch

import test_gcs_storage_backend as fixtures
import torch

import sglang_tpu.hicache.gcs.storage_backend as storage_backend
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hicache.gcs.reaper import (
    SHARD_NAMES,
    GcsReaper,
    bucket_start,
    time_bucket_name,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HOUR = 3600
T0 = 1_800_000_000.0  # 2027-01-15 08:00:00 UTC


class TestBucketedLookup(CustomTestCase):
    setUp = fixtures.TestGCSHiCache.setUp
    store = fixtures.TestGCSHiCache.store

    def write_at(self, store, age_hours, key="a"):
        self.now = T0 - age_hours * HOUR
        self.assertTrue(store.set(key, torch.ones(12, dtype=torch.uint8)))
        self.now = T0

    def test_key_has_the_time_bucket_first_and_writes_go_to_the_current_bucket(self):
        store, _, _ = self.store()
        self.write_at(store, 0)
        (name,) = self.client.objects
        self.assertRegex(name, r"^shared/\d\d/011508/")
        self.assertEqual(time_bucket_name(T0 + 59 * 60), "011508")

    def test_bucket_width_and_recent_count_are_configurable(self):
        store, _, _ = self.store(time_bucket_secs=2 * HOUR, lookup_recent_hours=2)
        self.write_at(store, 0)
        (name,) = self.client.objects
        self.assertRegex(name, r"^shared/\d\d/011508/")
        self.write_at(store, 3, "old")
        store._time_bucket_by_key.clear()
        with patch.object(
            self.client, "batch_exists", wraps=self.client.batch_exists
        ) as c:
            self.assertEqual(store.batch_exists(["old"]), 1)
        self.assertEqual(c.call_args_list[0].args[0].__len__(), 1)
        with self.assertRaises(ValueError):
            self.store(time_bucket_secs=1800)

    def test_reaper_limit_comes_from_the_env_and_unset_fails_startup(self):
        with patch("sglang_tpu.hicache.gcs.reaper.GcsReaper.start") as start:
            store, _, _ = self.store(max_gb=12)
            self.assertEqual(store._reaper._max_bytes, 12 * 2**30)
            start.assert_called_once()
            off, _, _ = self.store(max_gb=0)
            self.assertIsNone(off._reaper)
            with self.assertRaisesRegex(ValueError, "SGLANG_TPU_HICACHE_GCS_MAX_GB"):
                self.store(max_gb=-1)

    def test_recent_probe_and_fallback_find_older_pages_and_retention_ends_the_search(
        self,
    ):
        """Pages written 2, 10 and 49 hours ago: the first two are found and read from
        their own bucket, the third is past the 48 h retention and is a miss."""
        store, _, _ = self.store()
        for age, key in ((2, "p2"), (10, "p10"), (49, "p49")):
            self.write_at(store, age, key)
        store._time_bucket_by_key.clear()
        for key, hit in (("p2", 1), ("p10", 1), ("p49", 0)):
            self.assertEqual(store.batch_exists([key]), hit, key)
        for key in ("p2", "p10"):
            target = torch.zeros(12, dtype=torch.uint8)
            self.assertIsNotNone(store.get(key, target))
            self.assertTrue(bool((target == 1).all()))
        # p2 is inside the 3 recent buckets: no fallback probe over older buckets.
        with patch.object(
            self.client, "batch_exists", wraps=self.client.batch_exists
        ) as c:
            store._time_bucket_by_key.clear()
            store.batch_exists(["p2"])
        self.assertEqual([len(x.args[0]) for x in c.call_args_list], [3])

    def test_last_page_shortcut_reads_every_page_from_the_bucket_it_found(self):
        """A fresh server finds a prompt written hours ago by probing only its last
        page and SWA tail; the earlier pages must be read from that bucket too."""
        writer, full, swa = self.store()
        full.rows[:2] = torch.arange(24).reshape(2, 12)
        swa.rows[:2] = 100 + torch.arange(24).reshape(2, 12)
        pools = [
            PoolTransfer(name=name, keys=["a", "b"], host_indices=torch.arange(8))
            for name in (PoolName.KV, PoolName.SWA)
        ]
        self.now = T0 - 5 * HOUR
        self.assertTrue(all(all(v) for v in writer.batch_set_v2(pools).values()))
        self.now = T0
        reader, full_b, _ = self.store()
        tail = PoolTransfer(
            name=PoolName.SWA, keys=["b"], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        self.assertEqual(reader.batch_exists_v2(["a", "b"], [tail]).kv_hit_pages, 2)
        restore = [
            pools[0],
            PoolTransfer(
                name=PoolName.SWA, keys=["b"], host_indices=torch.arange(4, 8)
            ),
        ]
        self.assertTrue(all(all(v) for v in reader.batch_get_v2(restore).values()))
        self.assertTrue(torch.equal(full.rows[:2], full_b.rows[:2]))

    def test_sparse_window_keys_are_found_in_older_buckets(self):
        """SWA windows exist only at node ends, so the first requested key is absent
        while later ones are stored hours ago; they must still be found."""
        store, _, _ = self.store()
        self.write_at(store, 10, "w1")
        keys = [store._get_suffixed_key(k) for k in ("w0", "w1")]
        self.assertEqual(store._existing_gcs_components(keys), set())
        self.assertEqual(store._existing_gcs_components(keys, sparse=True), {keys[1]})

    def test_prompt_written_across_an_hour_boundary_is_read_from_each_pages_bucket(
        self,
    ):
        """Page a was written an hour before page b and its SWA tail: the last-page
        shortcut must not read page a from b's bucket."""
        writer, full, swa = self.store()
        full.rows[:2] = torch.arange(24).reshape(2, 12)
        swa.rows[:2] = 100 + torch.arange(24).reshape(2, 12)

        def pools(keys, rows):
            return [
                PoolTransfer(name=name, keys=keys, host_indices=rows)
                for name in (PoolName.KV, PoolName.SWA)
            ]

        self.now = T0 - 5 * HOUR
        writer.batch_set_v2(pools(["a"], torch.arange(4)))
        self.now = T0 - 4 * HOUR
        writer.batch_set_v2(pools(["b"], torch.arange(4, 8)))
        self.now = T0
        reader, full_b, _ = self.store()
        tail = PoolTransfer(
            name=PoolName.SWA, keys=["b"], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        self.assertEqual(reader.batch_exists_v2(["a", "b"], [tail]).kv_hit_pages, 2)
        kv = PoolTransfer(
            name=PoolName.KV, keys=["a", "b"], host_indices=torch.arange(8)
        )
        self.assertTrue(all(all(v) for v in reader.batch_get_v2([kv]).values()))
        self.assertTrue(torch.equal(full.rows[:2], full_b.rows[:2]))

    def test_a_full_remembered_bucket_map_cannot_break_the_shortcut(self):
        writer, _, _ = self.store()
        pools = [
            PoolTransfer(name=name, keys=["a", "b"], host_indices=torch.arange(8))
            for name in (PoolName.KV, PoolName.SWA)
        ]
        writer.batch_set_v2(pools)
        tail = PoolTransfer(
            name=PoolName.SWA, keys=["b"], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        for cap in range(1, 6):
            reader, _, _ = self.store()
            with patch.object(storage_backend, "_MAX_REMEMBERED_KEYS", cap):
                result = reader.batch_exists_v2(["a", "b"], [tail])
            self.assertEqual(result.kv_hit_pages, 2, cap)

    def test_sparse_lookup_skips_buckets_older_than_the_page_it_belongs_to(self):
        """A follow-up of a fresh prompt asks for the SWA key of every earlier page;
        none can be older than its FULL page, so no older bucket is probed."""
        store, _, _ = self.store()
        keys = [f"p{i}" for i in range(40)]
        for key in keys:
            self.write_at(store, 0, key)
        store._time_bucket_by_key.clear()
        swa = PoolTransfer(
            name=PoolName.SWA, keys=["x", "y"], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        with patch.object(
            self.client, "batch_exists", wraps=self.client.batch_exists
        ) as c:
            store.batch_exists_v2(keys + ["new"], [swa])
        probed = [name for call in c.call_args_list for name in call.args[0]]
        recent = {time_bucket_name(T0 - i * HOUR) for i in range(3)}
        older = [n for n in probed if n.split("/")[2] not in recent]
        # Only the one absent FULL page is searched for in older buckets.
        self.assertEqual([n for n in older if "/new." not in n], [])

    def test_a_window_stored_in_the_hour_before_its_full_pages_is_still_found(self):
        """The controller writes a node's SWA window just before its FULL pages. When
        the hour changes in between, the window sits one bucket earlier. Once both
        buckets are older than the recent ones, a follow-up must still hit that node
        end."""
        store, _, _ = self.store()
        keys = [f"p{i}" for i in range(4)]
        self.now = T0 - 11 * HOUR
        window = PoolTransfer(
            name=PoolName.SWA,
            keys=keys[-2:],
            host_indices=torch.arange(8, 16),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        self.assertEqual(store.batch_set_v2([window]), {PoolName.SWA: [True, True]})
        for key in keys:
            self.write_at(store, 10, key)
        store._time_bucket_by_key.clear()
        ask = PoolTransfer(
            name=PoolName.SWA, keys=["x", "y"], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        result = store.batch_exists_v2(keys + ["q0", "q1", "q2"], [ask])
        self.assertEqual(result.kv_hit_pages, 4)
        self.assertEqual(result.restorable_prefix_pages, [4])


class TestBucketNames(CustomTestCase):
    def test_names_without_a_year_sort_by_age_across_new_year(self):
        new_year = 1_798_765_200.0  # 2027-01-01 01:00:00 UTC
        self.assertEqual(time_bucket_name(new_year), "010101")
        self.assertLess(
            bucket_start("123123", new_year), bucket_start("010100", new_year)
        )
        self.assertEqual(bucket_start("010101", new_year), int(new_year))

    def test_a_leap_day_name_resolves_to_the_last_leap_year(self):
        mar_2027 = 1_803_000_000.0
        self.assertLess(bucket_start("022912", mar_2027), mar_2027 - 360 * 86400)


class FakeBucket:
    def __init__(self):
        self.objects = {}

    def list_dirs(self, prefix):
        return sorted(
            {
                prefix + k[len(prefix) :].split("/")[0] + "/"
                for k in self.objects
                if k.startswith(prefix) and "/" in k[len(prefix) :]
            }
        )

    def list_object_sizes(self, prefix):
        return [(k, v) for k, v in self.objects.items() if k.startswith(prefix)]

    def batch_delete(self, names):
        return sum(self.objects.pop(n, None) is not None for n in names)

    def create_if_absent(self, key):
        if key in self.objects:
            return False
        self.objects[key] = 0
        return True


class TestReaper(CustomTestCase):
    def setUp(self):
        self.bucket = FakeBucket()
        self.now = T0
        # 5 hour buckets of 10 bytes each spread over two shards, the newest is the
        # current one, plus data that is not a time bucket and data of a sibling root.
        for hour in range(5):
            name = time_bucket_name(T0 - hour * HOUR)
            for i in range(2):
                self.bucket.objects[f"root/{SHARD_NAMES[i]}/{name}/{i}.bin"] = 5
        self.outside = {
            "root/notes/x.bin": 100,
            "root/00/notes/x.bin": 100,
            "other/00/011508/x.bin": 100,
        }
        self.bucket.objects.update(self.outside)

    def reaper(self, max_bytes):
        return GcsReaper(
            client=self.bucket,
            root="root",
            max_bytes=max_bytes,
            now=lambda: self.now,
        )

    def test_deletes_whole_oldest_buckets_until_under_80_percent(self):
        # 50 bytes in buckets; limit is 80% of 40 = 32 -> the 2 oldest buckets go (30 left).
        deleted = self.reaper(40).sweep_once()
        self.assertEqual(deleted, [time_bucket_name(T0 - h * HOUR) for h in (4, 3)])
        left = {
            k.split("/")[2]
            for k in self.bucket.objects
            if k.startswith("root/0") and k.split("/")[2].isdigit()
        }
        self.assertEqual(left, {time_bucket_name(T0 - h * HOUR) for h in (2, 1, 0)})
        self.assertTrue(self.outside.items() <= self.bucket.objects.items())

    def test_does_nothing_under_the_mark_and_never_deletes_the_current_bucket(self):
        before = dict(self.bucket.objects)
        self.assertEqual(self.reaper(63).sweep_once(), [])
        self.assertEqual(
            {k: v for k, v in self.bucket.objects.items() if "_reaper" not in k}, before
        )
        self.now += 300  # a new slot
        with self.assertLogs("sglang_tpu.hicache.gcs.reaper", "WARNING"):
            deleted = self.reaper(1).sweep_once()
        self.assertEqual(len(deleted), 4)
        self.assertTrue(any("011508" in k for k in self.bucket.objects))

    def test_only_one_of_two_sweepers_claims_the_slot(self):
        winner, loser = self.reaper(10_000), self.reaper(40)
        self.assertEqual(winner.sweep_once(), [])
        self.assertEqual(loser.sweep_once(), [])  # same slot: it has work but skips
        self.now += 300
        self.assertEqual(len(loser.sweep_once()), 2)

    def test_a_failed_claim_does_nothing_and_old_slots_are_removed(self):
        reaper = self.reaper(40)
        with patch.object(
            self.bucket, "create_if_absent", side_effect=RuntimeError("x")
        ):
            self.assertEqual(reaper.sweep_once(), [])
        self.assertEqual(len(self.bucket.objects), 13)
        self.bucket.objects[f"root/_reaper/{int(T0 - 2 * 86400) // 300:012d}"] = 0
        reaper.sweep_once()
        self.assertEqual(
            [k for k in self.bucket.objects if "_reaper" in k][0][-12:],
            f"{int(T0) // 300:012d}",
        )

    def test_deletion_under_pressure_uses_fresh_sizes_of_closed_buckets(self):
        reaper = self.reaper(100)
        self.assertEqual(reaper.sweep_once(), [])  # caches the closed bucket sizes
        for hour in (3, 4):  # emptied by the clear endpoint
            for k in [
                k
                for k in self.bucket.objects
                if time_bucket_name(T0 - hour * HOUR) in k
            ]:
                self.bucket.objects[k] = 0
        self.bucket.objects["root/00/011508/new.bin"] = 50
        self.now += 300
        # 80 bytes are stored and the limit is 80: nothing may go.
        self.assertEqual(reaper.sweep_once(), [])


if __name__ == "__main__":
    unittest.main()
