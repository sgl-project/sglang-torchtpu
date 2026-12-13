"""Test GCS eviction with an in-memory store and a fake clock.

Cover page paths, capacity estimates and eviction plans, then exercise
shard claims, deletion and the GC worker with late or damaged logs.
"""

import signal
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import gcs_test_utils as gcs_utils
import torch
from gcs_test_utils import _I, _ROOT, _T0, _in_shard
from gcs_test_utils import page_hash as _H
from typing_extensions import override

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hicache.gcs.config import GcsConfig
from sglang_tpu.hicache.gcs.gc import (
    GcsGCWorker,
    _plan_sweep,
    _retirable,
    _sweep_shard,
)
from sglang_tpu.hicache.gcs.layout import (
    PoolBytes,
    page_hash_of,
    parse_window,
    window_name,
    window_start,
)
from sglang_tpu.hicache.gcs.page_access import AccessLogFormat, Log, PageAccessLog
from sglang_tpu.hicache.gcs.stats import GcsStats
from sglang_tpu.hooks.hicache_gcs import (
    _record_prefix_hit,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


_LAYOUT = gcs_utils.gc_layout()


def _window(k):
    """The start of the window k intervals after _T0's."""
    return int(_T0) + k * _I


def _log(window_k, hashes, created=None, name=None):
    start = _window(window_k)
    return Log(
        name or f"log-{window_k}-{len(hashes)}",
        _T0 - 10_000 if created is None else created,
        start,
        dict.fromkeys(hashes, 1),
    )


class TestNames(gcs_utils.GcsStoreFixture, CustomTestCase):
    def test_every_part_of_a_page_belongs_to_one_page_hash_and_shard(self):
        """FULL and SWA parts of all ranks, with a dotted model name, share the page hash."""
        h = _H("a")
        names = set()
        for rank in (0, 1):
            store, _, _ = self.store(
                rank=rank, config=dict(model_name="Qwen3-0.6B.v1", tp_size=2)
            )
            for pool in (PoolName.KV, PoolName.SWA):
                path = store._layout.page_path(h, pool)
                names.add(page_hash_of(path.rsplit("/", 1)[-1]))
                self.assertEqual(path.split("/")[1:3], [_LAYOUT.shard_name(h), "kv"])
        self.assertEqual(names, {h})

    def test_foreign_names_are_not_page_hashes(self):
        for name in ("notes.bin", "x" * 64 + ".bin", "0115-0800", "A" * 64, ""):
            self.assertIsNone(page_hash_of(name))
        self.assertEqual(_LAYOUT.shard_name("page-1"), "00")

    def test_custom_shard_count_routes_pages_logs_and_claims_together(self):
        store, _, _ = self.store(gcs_num_shards=10)
        layout = store._layout
        h = "ab" * 32
        self.assertEqual(layout.shard_name(h), "03")
        self.assertEqual(layout.shard_name(h + ".swa"), "03")
        self.assertTrue(layout.page_path(h).startswith("shared/03/kv/"))
        store._access_log.record([(h, PoolName.KV)])
        store._access_log._flush(before=float("inf"))
        self.assertTrue(any("/03/access/" in k for k in self.client.objects))
        self.assertEqual(store._gc_worker._target, 12 * 2**30 / 10)
        store._gc_worker._now = lambda: self.now
        with mock.patch.object(store._gc_worker, "_wait_until", return_value=False):
            store._gc_worker._sweep_window(self.now)
        claims = {k.split("/")[1] for k in self.client.objects if "/gc/claim/" in k}
        self.assertEqual(claims, {f"{i:02d}" for i in range(10)})

    def test_window_names_round_trip_in_utc(self):
        start = window_start(_T0 + 123, _I)
        self.assertEqual(start, int(_T0))
        self.assertEqual(window_name(start), "20270115_080000")
        self.assertEqual(parse_window(window_name(start)), start)
        self.assertIsNone(parse_window("claim"))
        self.assertEqual(
            _LAYOUT.access_path("01", start, "w1"),
            "shared/01/access/20270115_080000/w1",
        )
        self.assertEqual(
            _LAYOUT.claim_path("01", start), "shared/01/gc/claim/20270115_080000"
        )


class TestConfig(CustomTestCase):
    def test_invalid_shard_counts_are_rejected(self):
        for bad in (0, -1, 101, True, 1.5, "16"):
            with self.subTest(count=bad):
                with self.assertRaisesRegex(ValueError, "gcs_num_shards"):
                    GcsConfig.from_extra_config(
                        {"gcs_uri": "gs://b/p", "gcs_num_shards": bad}
                    )

    def test_unknown_options_and_a_bad_interval_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown GCS option"):
            GcsConfig.from_extra_config({"gcs_uri": "gs://b/p", "gcs_typo": 1})
        for bad in (0, -5, 1.5, "900", True):
            with self.subTest(interval=bad):
                with self.assertRaisesRegex(ValueError, "gcs_gc_interval_sec"):
                    GcsConfig.from_extra_config(
                        {"gcs_uri": "gs://b/p", "gcs_gc_interval_sec": bad}
                    )


class TestPrefixHook(CustomTestCase):
    def test_a_match_records_the_whole_chain_once_per_window(self):
        client = gcs_utils.ObjectStore()
        recorder = PageAccessLog(client, _LAYOUT, interval=_I, writer_id="pp0")
        chain = [_H(f"p{i}") for i in range(4)]
        cache = SimpleNamespace(
            get_last_hash_value=lambda n: chain[-1],
            get_prefix_hash_values=lambda n: chain[:2],
            tree_core=SimpleNamespace(get_hash_values=lambda n: chain[2:]),
        )
        from sglang_tpu.hicache.gcs.backend import HiCacheGCS

        backend = HiCacheGCS.__new__(HiCacheGCS)
        backend._access_log = recorder
        cache.cache_controller = SimpleNamespace(storage_backend=backend)
        result = SimpleNamespace(last_host_node=7)
        _record_prefix_hit(result, cache)
        _record_prefix_hit(result, cache)
        recorded = set().union(*recorder._pending.values())
        self.assertEqual(recorded, set(chain))
        # A cache without GCS, or a failing tree, never breaks a request.
        _record_prefix_hit(result, SimpleNamespace(cache_controller=None))
        cache.get_last_hash_value = lambda n: 1 / 0
        _record_prefix_hit(result, cache)


class TestPlan(CustomTestCase):
    """The pure policy: which windows are kept, which hashes go, which logs retire."""

    def plan(self, logs, target, now=_T0, bytes_per_hash=1):
        return _plan_sweep(
            logs,
            now=now,
            interval=_I,
            target_bytes=target,
            pool_bytes=PoolBytes(bytes_per_hash),
        )

    def test_charge_older_swa_at_latest_full_hit_and_keep_its_log(self):
        recent = _log(-4, "AB")
        older = _log(-5, "AC")._replace(masks={"A": 2, "C": 1})
        plan = _plan_sweep(
            [recent, older],
            now=_T0,
            interval=_I,
            target_bytes=90,
            pool_bytes=PoolBytes(25, 40),
        )
        self.assertEqual(plan.kept_bytes, 90)
        self.assertEqual(plan.victims, ["C"])
        self.assertEqual(_retirable(plan.pending, plan.retained, {"C"}), [])
        self.assertEqual(_retirable(plan.pending, {"A": 3}, {"C"}), [older])

    def test_newer_full_only_hit_cannot_retire_swa_evidence(self):
        older = _log(-5, "A")._replace(masks={"A": 3})
        recent = _log(-4, "A")
        self.assertEqual(self.plan([recent, older], target=10).retire_now, [])
        swa = _log(-4, "A", name="other")._replace(masks={"A": 2})
        self.assertEqual(self.plan([recent, swa, older], target=10).retire_now, [older])

    def test_the_example_keeps_recent_windows_and_deletes_the_oldest(self):
        logs = [
            _log(-4, "ABC"),  # 10:15 in the example
            _log(-5, "BDE"),
            _log(-6, "AF"),
            _log(-7, "AGH"),
        ]
        plan = self.plan(logs, target=6)
        self.assertEqual(sorted(plan.victims), ["G", "H"])
        self.assertEqual(plan.retained, dict.fromkeys("ABCDEF", 1))
        self.assertEqual([log.window for log in plan.pending], [_window(-7)])
        self.assertEqual(plan.retire_now, [])
        # The oldest log goes once its pages are deleted, not before.
        self.assertEqual(_retirable(plan.pending, plan.retained, set()), [])
        self.assertEqual(
            _retirable(plan.pending, plan.retained, {"G", "H"}), plan.pending
        )

    def test_late_upload_expires_one_interval_after_creation(self):
        log = _log(-2, "A", created=_T0)
        self.assertEqual(self.plan([log], target=0, now=_T0 + _I - 1).victims, [])
        self.assertEqual(self.plan([log], target=0, now=_T0 + _I).victims, ["A"])

    def test_a_recently_uploaded_log_in_an_old_window_is_protected(self):
        late = _log(-9, "XY", created=_T0 - 100, name="late")
        plan = self.plan([_log(-4, "AB"), late], target=1)
        self.assertEqual(plan.victims, ["A", "B"])
        self.assertTrue({"X", "Y"} <= plan.retained.keys())
        self.assertNotIn(late, plan.pending)

    def test_a_page_used_in_a_kept_window_survives_its_old_use(self):
        plan = self.plan([_log(-4, "A"), _log(-9, "AB")], target=1)
        self.assertEqual(plan.victims, ["B"])

    def test_history_covered_by_newer_logs_is_retired_without_eviction(self):
        newer, older, other = _log(-4, "AB"), _log(-5, "A"), _log(-6, "AC")
        plan = self.plan([newer, older, other], target=100)
        self.assertEqual(plan.victims, [])
        self.assertEqual(plan.retire_now, [older])

    def test_only_a_strictly_newer_kept_log_retires_a_log(self):
        newer = _log(-4, "A")
        late_old = _log(-9, "A", created=_T0 - 100, name="late")  # protected by its age
        plan = self.plan([newer, late_old], target=100)
        self.assertEqual(plan.retire_now, [])


class _Store(gcs_utils.ObjectStore):
    """Records delete batches and can fail or intercept calls."""

    def __init__(self):
        super().__init__()
        self.deleted_batches = []
        self.fail_substring = None
        self.on_second_access_listing = None
        self._access_listings = 0

    @override
    def list_objects(self, prefix):
        if "/access/" in prefix:
            self._access_listings += 1
            if self._access_listings == 2 and self.on_second_access_listing:
                self.on_second_access_listing()
        return super().list_objects(prefix)

    @override
    def batch_delete(self, names):
        self.deleted_batches.append(list(names))
        if self.fail_substring and any(self.fail_substring in n for n in names):
            for n in names[:-1]:
                self.objects.pop(n, None)
            return len(names) - 1, "boom"
        return super().batch_delete(names)


_names = _LAYOUT.page_names


class _SweepBase(CustomTestCase):
    @override
    def setUp(self):
        self.client = _Store()
        self.client.clock = lambda: _T0 - 10_000  # logs are old unless a test says
        self.now = _T0
        self.shard = "01"

    def pages_left(self, hashes):
        return {
            h
            for h in hashes
            if any(n in self.client.objects for n in sum(_names(h), []))
        }

    def logs(self):
        return sorted(k for k in self.client.objects if "/access/" in k)

    def put_pages(self, hashes):
        for h in hashes:
            for name in sum(_names(h), []):
                self.client.objects[name] = b"x" * 10
                self.client._stamp(name)

    def put_log(self, window_k, hashes, writer="w", created=None):
        name = _LAYOUT.access_path(self.shard, _window(window_k), writer)
        data = AccessLogFormat.encode(dict.fromkeys(hashes, 1))
        self.client.objects[name] = data
        if created is not None:
            self.client.clock = lambda: created
        self.client._stamp(name)
        self.client.clock = lambda: _T0 - 10_000
        return name

    def sweep(self, target=20, bytes_per_hash=10, deadline=None, now=None):
        return _sweep_shard(
            self.client,
            PageAccessLog(self.client, _LAYOUT, interval=_I, writer_id="sweep"),
            self.shard,
            page_names=_names,
            now=lambda: self.now if now is None else now,
            interval=_I,
            target_bytes=target,
            pool_bytes=PoolBytes(bytes_per_hash),
            deadline=_T0 + _I if deadline is None else deadline,
        )[0]


class TestSweep(_SweepBase):
    def test_pages_used_only_in_old_windows_are_deleted_and_their_log_retired(self):
        keep, old = _in_shard(2), _in_shard(4)[2:]
        self.put_pages(keep + old)
        self.put_log(-4, keep)
        self.put_log(-9, old)
        with self.assertLogs("sglang_tpu.hicache.gcs.gc", "INFO") as logs:
            deleted = self.sweep(target=2_500_000_000, bytes_per_hash=1_250_000_000)
        self.assertEqual(deleted, len(old))
        self.assertIn(f"evict_before_utc={window_name(_window(-8))}", logs.output[-1])
        self.assertIn("candidate_hashes=2 deleted_hashes=2", logs.output[-1])
        self.assertIn("estimated_deleted_gb=2.500", logs.output[-1])
        self.assertEqual(self.pages_left(keep + old), set(keep))
        self.assertEqual(len(self.logs()), 1)

    def test_sidecar_pages_are_deleted_before_full_pages(self):
        keep, old = _in_shard(2), _in_shard(4)[2:]
        self.put_pages(keep + old)
        self.put_log(-4, keep)
        self.put_log(-9, old)
        self.sweep()
        order = [
            ("swa" if ".swa." in b[0] else "full")
            for b in self.client.deleted_batches
            if ".bin" in b[0]
        ]
        self.assertEqual(order, ["swa", "full"])

    def test_a_failed_delete_keeps_the_pages_and_the_log_for_the_next_window(self):
        keep, old = _in_shard(2), _in_shard(4)[2:]
        self.put_pages(keep + old)
        self.put_log(-4, keep)
        log = self.put_log(-9, old)
        sidecar, full = _names(old[0])
        for failing in (full[0], sidecar[0]):
            with self.subTest(failing=failing):
                self.client.fail_substring = failing
                self.client.deleted_batches.clear()
                self.assertEqual(self.sweep(), 0)
                self.assertIn(log, self.client.objects)
                if failing == sidecar[0]:
                    # A FULL page must never be deleted while its SWA page survives.
                    self.assertNotIn(full[0], self.client.deleted_batches[-1])
                    self.assertIn(full[0], self.client.objects)
                self.client.fail_substring = None
                self.assertEqual(self.sweep(), len(old))
                self.assertNotIn(log, self.client.objects)
                self.put_pages(old)
                log = self.put_log(-9, old)

    def test_a_sweep_past_its_deadline_deletes_nothing(self):
        keep, old = _in_shard(2), _in_shard(4)[2:]
        self.put_pages(keep + old)
        self.put_log(-4, keep)
        log = self.put_log(-9, old)
        self.assertEqual(self.sweep(deadline=_T0), 0)
        self.assertEqual(self.pages_left(old), set(old))
        self.assertIn(log, self.client.objects)

    def test_an_unreadable_or_damaged_log_aborts_before_any_delete(self):
        keep, old = _in_shard(2), _in_shard(4)[2:]
        self.put_pages(keep + old)
        self.put_log(-4, keep)
        self.put_log(-9, old)
        bad = _LAYOUT.access_path("01", _window(-5), "w")
        self.client.objects[bad] = b"junk" * 20
        self.client._stamp(bad)
        with self.assertRaisesRegex(RuntimeError, "cannot read access log"):
            self.sweep()
        self.assertEqual(self.pages_left(keep + old), set(keep + old))
        self.assertEqual(self.client.deleted_batches, [])

    def test_upload_window_protects_hashes_without_consuming_the_budget(self):
        a, b, c, d = _in_shard(4)
        self.put_pages([a, b, c, d])
        self.put_log(-1, [b, d])
        self.put_log(-4, [a])
        self.put_log(-9, [b, c])
        self.assertEqual(self.sweep(target=10), 1)
        self.assertEqual(self.pages_left([a, b, c, d]), {a, b, d})

    def test_a_log_that_arrives_during_the_sweep_keeps_its_pages(self):
        keep, old = _in_shard(2), _in_shard(4)[2:]
        self.put_pages(keep + old)
        self.put_log(-4, keep)
        self.put_log(-9, old)
        self.client.on_second_access_listing = lambda: self.put_log(
            -1, old[:1], writer="late"
        )
        deleted = self.sweep()
        self.assertEqual(deleted, len(old[1:]))
        self.assertEqual(self.pages_left(old), set(old[:1]))

    def test_objects_that_are_not_ours_are_never_touched(self):
        keep, old = _in_shard(2), _in_shard(4)[2:]
        self.put_pages(keep + old)
        self.put_log(-4, keep)
        self.put_log(-9, old)
        foreign = [
            f"{_ROOT}/01/access/notes.txt",
            f"{_ROOT}/01/access/x/y/z",
            f"{_ROOT}/01/kv/readme",
        ]
        for name in foreign:
            self.client.objects[name] = b"keep"
            self.client._stamp(name)
        self.sweep()
        for name in foreign:
            self.assertIn(name, self.client.objects)


class TestGCWorker(_SweepBase):
    def gc_worker(self, max_bytes=None, access_log=None):
        if max_bytes is None:
            max_bytes = 2 * _LAYOUT.pool_bytes().full * len(_LAYOUT.shard_names)
        worker = GcsGCWorker(
            client=self.client,
            layout=_LAYOUT,
            access_log=access_log
            or PageAccessLog(
                self.client, _LAYOUT, interval=_I, writer_id="pp0", now=lambda: self.now
            ),
            interval=_I,
            max_bytes=max_bytes,
            stats=GcsStats(),
            now=lambda: self.now,
        )
        worker._wait_until = mock.Mock(return_value=False)
        return worker

    def test_active_previous_sweep_blocks_a_new_owner_until_marker_expires(self):
        active = _LAYOUT.claim_path(self.shard, _window(-1)) + ".active"
        self.client.create_if_absent(active)
        worker = self.gc_worker()
        with mock.patch.object(
            worker._access_log, "list_logs", return_value=[]
        ) as listing:
            worker._claim_and_sweep(self.shard, _window(0), _window(1))
            listing.assert_not_called()
            self.now = _window(3)
            worker._claim_and_sweep(self.shard, _window(3), _window(4))
            listing.assert_called_once_with(self.shard)
        self.assertNotIn(active, self.client.objects)

    def test_a_window_is_claimed_once_per_shard_across_servers(self):
        keep, old = _in_shard(2), _in_shard(4)[2:]
        self.put_pages(keep + old)
        self.put_log(-4, keep)
        self.put_log(-9, old)
        servers = [self.gc_worker() for _ in range(3)]
        threads = [
            threading.Thread(target=s._sweep_window, args=(self.now,)) for s in servers
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        claims = [k for k in self.client.objects if "/gc/claim/" in k]
        self.assertEqual(len(claims), len(_LAYOUT.shard_names))
        self.assertEqual(self.pages_left(old), set())
        self.assertEqual(self.pages_left(keep), set(keep))

    def test_a_failed_claim_or_sweep_skips_the_shard_and_nothing_else(self):
        self.client.create_if_absent = lambda key: 1 / 0
        self.gc_worker()._sweep_window(self.now)  # logs and returns


class TestBackendNames(gcs_utils.GcsStoreFixture, CustomTestCase):
    def names_written_by(self, store, key):
        return {
            store._layout.page_path(key, pool) for pool in (PoolName.KV, PoolName.SWA)
        }

    def test_the_gc_names_cover_what_every_rank_writes(self):
        h = _H("page")
        for config in (
            dict(tp_size=4),
            dict(tp_size=2, attn_cp_size=2),
        ):
            cfg = dict(config)
            with self.subTest(config=cfg):
                gc_store, _, _ = self.store(rank=0, config=cfg)
                sidecar, full = gc_store._layout.page_names(h)
                known = set(sidecar) | set(full)
                written = set()
                for tp in range(cfg.get("tp_size", 16)):
                    for pp in (0,):
                        for cp in range(cfg.get("attn_cp_size", 1)):
                            store, _, _ = self.store(
                                rank=tp,
                                config={**cfg, "pp_rank": pp, "attn_cp_rank": cp},
                            )
                            written |= self.names_written_by(store, h)
                self.assertEqual(known, written)
                self.assertEqual(len(sidecar), len(full))

    def test_a_replicated_kv_has_one_name_per_pool_and_sidecars_come_first(self):
        store, _, _ = self.store(rank=0, mla=True)
        sidecar, full = store._layout.page_names(_H("page"))
        self.assertEqual((len(sidecar), len(full)), (0, 1))
        store, _, _ = self.store(rank=0, config=dict(tp_size=2))
        sidecar, full = store._layout.page_names(_H("page"))
        self.assertTrue(all(".swa." in n for n in sidecar))
        self.assertTrue(all(".swa." not in n for n in full))

    def test_bytes_per_hash_counts_all_pools_and_distinct_ranks_before_writes(self):
        store, _, _ = self.store(rank=0, config=dict(tp_size=2))
        self.assertEqual(store._layout.pool_bytes(), PoolBytes(24, 24))
        replicated, _, _ = self.store(rank=0, mla=True)
        self.assertEqual(replicated._layout.pool_bytes(), PoolBytes(12))


class TestLifecycle(gcs_utils.GcsStoreFixture, CustomTestCase):
    def test_shared_capacity_requires_a_positive_integer_in_gib(self):
        store, _, _ = self.store(gcs_max_gb=24)
        self.assertEqual(
            store._gc_worker._target, 24 * 2**30 / len(_LAYOUT.shard_names)
        )
        self.start_workers.assert_called_once()
        for bad in (None, -1, 0, True, 1.5, "12"):
            with self.subTest(max_gb=bad):
                with self.assertRaisesRegex(ValueError, "gcs_max_gb"):
                    self.store(gcs_max_gb=bad)

    def test_pipeline_parallelism_is_refused(self):
        with self.assertRaises(ValueError):
            self.store(config=dict(pp_size=2))

    def test_an_empty_bucket_is_not_a_gcs_uri(self):
        with self.assertRaisesRegex(ValueError, "gs://"):
            GcsConfig.from_extra_config({"gcs_uri": "gs:///prefix"})

    def test_close_stops_both_workers_and_flushes(self):
        store, _, _ = self.store()
        gcs_utils.REAL_START_WORKERS(store)
        self.addCleanup(store.close)
        threads = [store._access_log._thread, store._gc_worker._thread]
        self.assertTrue(all(thread.is_alive() for thread in threads))
        store._record_access([(_H("a"), PoolName.KV)])
        store.close()
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(len([k for k in self.client.objects if "/access/" in k]), 1)

    def test_sigterm_flushes_the_open_window_then_chains_to_the_previous_handler(self):
        calls = []
        old = signal.signal(signal.SIGTERM, lambda *a: calls.append(a))
        self.addCleanup(signal.signal, signal.SIGTERM, old)
        store, _, _ = self.store()
        gcs_utils.REAL_START_WORKERS(store)
        self.addCleanup(store.close)
        store._record_access([(_H("a"), PoolName.KV)])
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        self.assertEqual(len([k for k in self.client.objects if "/access/" in k]), 1)
        self.assertEqual(len(calls), 1)

    def test_a_failed_write_is_still_recorded_for_the_other_ranks_objects(self):
        store, _, _ = self.store()
        key = _H("a")
        self.client.batch_write_from_ptrs = lambda *a: [False]
        store.set(key, torch.ones(12, dtype=torch.uint8))
        self.assertEqual(set().union(*store._access_log._pending.values()), {key})

    def test_only_the_recording_rank_keeps_access(self):
        zero, _, _ = self.store(rank=0)
        other, _, _ = self.store(rank=1)
        zero._record_access([(_H("a"), PoolName.KV)])
        other._record_access([(_H("a"), PoolName.KV)])
        self.assertEqual(sum(len(v) for v in zero._access_log._pending.values()), 1)
        self.assertIsNotNone(zero._gc_worker)
        self.assertIsNone(other._access_log)
        self.assertIsNone(other._gc_worker)

    def test_reads_and_writes_record_their_pages(self):
        store, _, _ = self.store()
        key = _H("a")
        store.set(key, torch.ones(12, dtype=torch.uint8))
        recorded = lambda: set().union(*store._access_log._pending.values())
        self.assertEqual(recorded(), {key})
        store._access_log._flush(before=float("inf"))
        self.assertEqual(recorded(), set())
        store.batch_get([key], [torch.zeros(12, dtype=torch.uint8)])
        self.assertEqual(recorded(), {key})


if __name__ == "__main__":
    unittest.main()
