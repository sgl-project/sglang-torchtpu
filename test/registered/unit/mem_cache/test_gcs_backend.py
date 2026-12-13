"""GCS HiCache contract tests with real CPU buffers and an in-memory transport."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gcs_test_utils as gcs_utils
import torch

from sglang.srt.environ import envs as shared_envs
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.unified_cache.components.base import CacheTransferPhase
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hicache.gcs.backend import HiCacheGCS
from sglang_tpu.hooks.hicache_gcs import _buffer_swa_tail_pages, _trim_swa_backup

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGCSHiCache(gcs_utils.GcsStoreFixture, CustomTestCase):
    @staticmethod
    def swa_component(backend):
        controller = SimpleNamespace(storage_backend=backend)
        return SimpleNamespace(
            full_window_pages=2,
            cache=SimpleNamespace(buffer_pipeline=None, cache_controller=controller),
        )

    @staticmethod
    def trimmed(component, swa, env=None):
        flag = shared_envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP
        with (
            patch.object(flag, "is_set", return_value=env is not None),
            patch.object(flag, "get", return_value=bool(env)),
        ):
            return _trim_swa_backup(
                lambda *args, **kwargs: [swa],
                component,
                None,
                CacheTransferPhase.BACKUP_STORAGE,
            )

    @staticmethod
    def transfers():
        return [
            PoolTransfer(name=name, keys=["a", "b"], host_indices=torch.arange(8))
            for name in (PoolName.KV, PoolName.SWA)
        ]

    def test_a_bad_configuration_is_rejected_at_construction(self):
        """Require a dedicated prefix so deployments do not share GC paths by accident."""
        for extra, message in [
            ({"gcs_uri": "gs://unit-test"}, "dedicated prefix"),
            ({"gcs_uri": "file:///x"}, "gs://"),
            ({"gcs_uri": "gs://unit-test/shared/{tp_rank}"}, "placeholders"),
            ({"gcs_mode": "regional"}, "gcs_mode"),
        ]:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                self.store(**extra)

    def test_argument_resolution_rejects_a_bad_configuration_before_any_load(self):
        """The same mistakes used to surface in every rank after the weights loaded."""
        from unittest.mock import Mock

        from sglang_tpu.hooks import hicache_gcs

        def resolve(extra_json, mode="prefill"):
            previous = Mock()
            view = SimpleNamespace(
                hicache_storage_backend="gcs",
                disaggregation_mode=mode,
                hicache_storage_backend_extra_config=extra_json,
            )
            with (
                patch.object(hicache_gcs, "resolving_view", return_value=view),
                patch(
                    "sglang_tpu.hicache.gcs.rust_extension.load_gcs_client_extension",
                    return_value=gcs_utils.FAKE_EXTENSION,
                ),
                patch.dict(os.environ),
            ):
                os.environ.pop("SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP", None)
                hicache_gcs._resolve_server_args(None, previous)
                self.assertNotIn(
                    "SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP", os.environ
                )
            return previous

        resolve(
            '{"gcs_uri": "gs://b/p", "gcs_max_gb": 12, "prefetch_threshold": 1}'
        ).assert_called_once()
        with self.assertRaisesRegex(ValueError, "dedicated prefix"):
            resolve('{"gcs_uri": "gs://b"}')
        with self.assertRaisesRegex(ValueError, "decode server"):
            resolve('{"gcs_uri": "gs://b/p"}', mode="decode")
        with self.assertRaisesRegex(ValueError, "gcs_max_gb"):
            resolve('{"gcs_uri": "gs://b/p"}')

    def test_page_keys_carry_the_dcp_shard_and_follow_rank_replication(self):
        """Same suffix rule as the file backend: DCP shards never share a key, and only
        rank-replicated KV shares one key across TP ranks."""

        def key(rank, **config):
            return self.store(rank=rank, mla=True, config=config)[0]._layout.page_path(
                "a"
            )

        dcp = dict(dcp_size=2, logical_page_size=256)
        self.assertNotEqual(key(0, dcp_rank=0, **dcp), key(1, dcp_rank=1, **dcp))
        self.assertEqual(key(0, dcp_rank=0, **dcp), key(2, dcp_rank=0, **dcp))
        self.assertTrue(key(1, dcp_rank=1, **dcp).endswith("_tp16_dcp1_2_page256.bin"))
        self.assertEqual(key(0), key(1))
        self.assertNotEqual(
            key(0, rank_replicated=False), key(1, rank_replicated=False)
        )
        with self.assertRaises(ValueError):
            self.store(config=dict(unified_suffixes=["c0"]))

    def test_both_pools_store_each_page_separately(self):
        store, full, swa = self.store()
        full.rows[:] = torch.arange(48).reshape(4, 12)
        swa.rows[:] = 100 + torch.arange(48).reshape(4, 12)
        store.batch_set_v2(
            [
                PoolTransfer(name=n, keys=["a", "b"], host_indices=torch.arange(8))
                for n in (PoolName.KV, PoolName.SWA)
            ]
        )
        self.assertEqual(len(self.client.objects), 4)
        for name, pool in [(PoolName.KV, full), (PoolName.SWA, swa)]:
            for i, key in enumerate(["a", "b"]):
                path = store._layout.page_path(key, name)
                self.assertEqual(
                    self.client.objects[path], bytes(pool.rows[i].tolist())
                )

    def test_exists_future_reuses_only_matching_keys_and_pool_policies(self):
        store = self.store()[0]
        keys = ["a", "b"]
        pools = [PoolTransfer(name=PoolName.SWA)]
        for key in keys:
            for pool in (PoolName.KV, PoolName.SWA):
                self.client.objects[store._layout.page_path(key, pool)] = b""

        self.addCleanup(store.close)
        future = store.batch_exists_async(lambda: keys, pools)
        future.result(timeout=5)
        self.client.objects.clear()
        self.assertEqual(
            store.batch_exists_v2(keys, pools, exists_future=future).kv_hit_pages, 2
        )
        self.assertEqual(self.client.exists_calls, 1)
        self.assertEqual(store.stats()["exists_hits"], 4)

        tail = [
            PoolTransfer(name=PoolName.SWA, hit_policy=PoolHitPolicy.TRAILING_PAGES)
        ]
        for query, transfers in ((keys[:1], pools), (keys, tail)):
            self.assertEqual(
                store.batch_exists_v2(
                    query, transfers, exists_future=future
                ).kv_hit_pages,
                0,
            )
        self.assertEqual(self.client.exists_calls, 3)
        self.assertIsNone(store.batch_exists_async(lambda: keys, None))

    def test_trailing_existence_check_verifies_endpoint_and_preserves_partial_hits(
        self,
    ):
        store, _, _ = self.store()
        keys = [f"page-{i}" for i in range(12)]
        window = PoolTransfer(
            name=PoolName.SWA, keys=keys[-2:], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )

        def names(pool):
            return [store._layout.page_path(k, pool) for k in keys]

        full, swa = names(PoolName.KV), names(PoolName.SWA)
        for full_end, sidecars, expected, restorable in (
            (12, [10, 11], 12, [12]),
            (12, [3, 4, 10], 5, [5]),
            (7, [5, 6, 10, 11], 7, [7]),
            (1, [0], 1, [1]),
            (0, [10, 11], 0, []),
            # Tails at two node ends: both lengths are restorable, not every shorter one.
            (6, [1, 2, 4, 5], 6, [3, 6]),
        ):
            with self.subTest(full_end=full_end, sidecars=sidecars):
                self.client.objects = dict.fromkeys(
                    full[:full_end] + [swa[i] for i in sidecars]
                )
                with patch.object(
                    self.client, "batch_exists", wraps=self.client.batch_exists
                ) as checks:
                    result = store.batch_exists_v2(keys, [window])
                self.assertEqual(result.kv_hit_pages, expected)
                self.assertEqual(result.restorable_prefix_pages, restorable)
                self.assertEqual(
                    result.extra_pool_hit_pages.get(PoolName.KV, 0), full_end
                )
                self.assertEqual(
                    result.extra_pool_hit_pages.get(PoolName.SWA, 0), expected
                )
                batches = [c.args[0] for c in checks.call_args_list]
                # One batch holds the KV key and the SWA key of every page (a hole ends the
                # hit, and any page may end a node); no additional checks follow.
                self.assertEqual(len(batches), 1)
                self.assertEqual(batches[0], full + swa)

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

    def test_buffer_tail_policy_follows_backend_switch_and_explicit_override(self):
        flag = shared_envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP
        component = self.swa_component(None)
        component.pool_name = PoolName.SWA
        pipeline = SimpleNamespace(
            _cache=component.cache, _swa_components=lambda: [component]
        )
        for override in (None, False, True):
            with (
                patch.object(flag, "is_set", return_value=override is not None),
                patch.object(flag, "get", return_value=bool(override)),
            ):
                for backend in (None, HiCacheGCS.__new__(HiCacheGCS), None):
                    component.cache.cache_controller.storage_backend = backend
                    pages = _buffer_swa_tail_pages(lambda *_: 0, pipeline, PoolName.SWA)
                    enabled = backend is not None if override is None else override
                    self.assertEqual(pages, 2 if enabled else 0)

    def test_tail_only_backup_defaults_on_for_the_gcs_backend_alone(self):
        """The default used to be a process-wide env flipped on attach and never
        reset, so a file backend attached after a detached GCS stored one window
        per node too."""
        store, _, _ = self.store()
        swa = PoolTransfer(
            name=PoolName.SWA,
            keys=["a0", "a1", "a2", "a3"],
            host_indices=torch.arange(16),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        other = SimpleNamespace()
        for backend, env, expected in [
            (store, None, 2),  # GCS default
            (other, None, 4),  # another backend keeps every page
            (store, False, 4),  # an explicit =0 wins
            (other, True, 2),  # an explicit =1 applies to any backend
        ]:
            (out,) = self.trimmed(self.swa_component(backend), swa, env)
            self.assertEqual(len(out.keys), expected, (type(backend), env))

    def test_only_the_last_swa_window_of_a_node_is_written(self):
        """Every page of a node used to get an SWA object though a restore reads
        only the window at the node end. With SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP
        the plugin hook trims each node's SWA transfer to one window; a hit then ends at a
        node end, a prefix that stops inside a node recomputes, and no window has a
        hole."""
        store, _, _ = self.store()
        component = self.swa_component(store)
        for node in (["a0", "a1", "a2", "a3"], ["b0", "b1", "b2", "b3"]):
            swa = PoolTransfer(
                name=PoolName.SWA,
                keys=node,
                host_indices=torch.arange(16),
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
            (swa,) = self.trimmed(component, swa)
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

    def test_transport_exception_is_a_miss_not_a_prefetch_thread_crash(self):
        store, _, _ = self.store()
        with patch.object(
            self.client, "batch_read_into_ptrs", side_effect=RuntimeError("unavailable")
        ):
            self.assertEqual(store.batch_get(["x"], [torch.zeros(4)]), [None])

    def test_prometheus_counters_survive_reattachment(self):
        from prometheus_client import CollectorRegistry

        from sglang_tpu.hicache.gcs import metrics

        registry = CollectorRegistry()
        ranks = dict(tp_rank="0", dp_rank="0", pp_rank="0", attn_cp_rank="0")

        def sample(metric, **labels):
            return registry.get_sample_value(
                "sglang:hicache_gcs_" + metric, {**ranks, **labels}
            )

        with (
            patch.object(metrics, "_collectors", None),
            patch("prometheus_client.REGISTRY", registry),
        ):
            disabled, _, _ = self.store()
            disabled.close()
            self.assertIsNone(metrics._collectors)
            for _ in range(2):
                store, _, _ = self.store(config={"enable_storage_metrics": True})
                pages = [("a", PoolName.KV), ("b", PoolName.SWA)]
                stats = store._stats
                stats.record_exists(pages, [True, None])
                stats.record_read(pages, [False, True])
                stats.record_write(pages, [True, False])
                stats.record_failure("read", OSError(), pages)
                stats.record_skipped_backup(4)
                stats.record_dropped_hashes(3)
                stats.record_gc_run(1.5)
                self.assertEqual(store.stats()["read_hits"], 1)
                store.close()

        self.assertEqual(sample("exists_total", pool="full", result="hit"), 2)
        self.assertEqual(sample("exists_total", pool="swa", result="failure"), 2)
        self.assertEqual(sample("read_total", pool="full", result="miss"), 2)
        self.assertEqual(sample("read_total", pool="swa", result="hit"), 2)
        self.assertEqual(sample("read_total", pool="full", result="failure"), 2)
        self.assertEqual(sample("write_total", pool="swa", result="failure"), 2)
        self.assertEqual(sample("skipped_backup_total"), 2)
        self.assertEqual(sample("access_log_dropped_total"), 6)
        self.assertEqual(sample("gc_duration_seconds_count"), 2)
        self.assertEqual(sample("gc_duration_seconds_sum"), 3)

    def test_failures_that_look_like_misses_are_counted(self):
        store, _, _ = self.store()
        empty = dict(
            read_hits=0,
            read_misses=0,
            read_failures=0,
            exists_hits=0,
            exists_misses=0,
            exists_failures=0,
            write_successes=0,
            write_failures=0,
        )
        self.assertEqual(
            store.stats(),
            dict(
                full=empty,
                swa=empty,
                **empty,
                skipped_backup_failures=0,
                access_log_dropped=0,
                gc_run_durations_sec=[],
            ),
        )
        with patch.object(
            self.client, "batch_exists", return_value=[True, False, None]
        ):
            self.assertEqual(store.batch_exists(["a", "b", "c"]), 1)
        with patch.object(
            self.client, "batch_read_into_ptrs", return_value=[True, False]
        ):
            store.batch_get(["a", "b"], [torch.zeros(4), torch.zeros(4)])
        boom = RuntimeError("unavailable")
        with patch.object(self.client, "batch_read_into_ptrs", side_effect=boom):
            store.batch_get(["x"], [torch.zeros(4)])
        with patch.object(self.client, "batch_exists", side_effect=boom):
            self.assertEqual(store.batch_exists(["x"]), 0)
        with patch.object(self.client, "batch_write_from_ptrs", side_effect=boom):
            store.batch_set(["a", "b"], [torch.zeros(4), torch.zeros(4)])
        with patch.object(
            self.client, "batch_write_from_ptrs", return_value=[True, False]
        ):
            store.batch_set(["a", "b"], [torch.zeros(4), torch.zeros(4)])
        stats = store.stats()
        self.assertEqual(
            (stats["read_failures"], stats["exists_failures"], stats["write_failures"]),
            (1, 2, 3),
        )
        self.assertEqual((stats["exists_hits"], stats["exists_misses"]), (1, 1))
        self.assertEqual((stats["read_hits"], stats["read_misses"]), (1, 1))
        self.assertEqual(stats["write_successes"], 1)
        self.assertEqual(stats["swa"], empty)


if __name__ == "__main__":
    unittest.main()
