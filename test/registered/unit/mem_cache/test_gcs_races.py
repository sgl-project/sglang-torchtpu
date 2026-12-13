"""Pause reads and writes between pages to exercise concurrent restores and GC.

An object can disappear after a metadata hit. A successful read must still
return the bytes written for that page.
"""

import random
import unittest

from gcs_test_utils import _HOUR, _JOIN_SECS, _T0, _RaceBase

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


class TestGcVersusRestore(_RaceBase, CustomTestCase):
    def test_a_page_evicted_in_the_middle_of_a_read(self):
        """The GC evicts the pages after 3 of 6 were read: those 3 keep their bytes, the
        rest miss, and the next existence check reports a miss."""
        keys = self.keys("r", 6)
        self.now = _T0 - 5 * _HOUR
        self.write(self.node(), keys)
        self.record(keys, _T0 - 5 * _HOUR)
        self.now = _T0
        reader = self.node()
        gc = self.sweeper()
        self.assertEqual(reader.batch_exists(keys), 6)
        reached, resume = self.pause_at("before_read", keys[3])
        flags = []

        def sweep():
            reached.wait(_JOIN_SECS)
            gc._sweep_window(self.now)
            resume.set()

        self.run_threads(lambda: flags.extend(self.read(reader, keys)), sweep)
        self.assertEqual(flags, [True] * 3 + [False] * 3)
        self.assertEqual(reader.batch_exists(keys), 0)

    def test_eviction_between_exists_check_and_read(self):
        """GC deletes the pages after the existence check. A stale hit must yield a read miss."""
        keys = self.keys("q", 5)
        self.now = _T0 - 5 * _HOUR
        writer = self.node()
        self.write(writer, keys[-1:], PoolName.SWA)
        self.write(writer, keys)
        self.record(keys, _T0 - 5 * _HOUR)
        self.now = _T0
        reader = self.node()
        gc = self.sweeper()
        real = self.client.batch_exists
        swept = []

        def exists_then_sweep(names):
            flags = real(names)
            if not swept:
                swept.append(True)
                gc._sweep_window(self.now)
            return flags

        self.client.batch_exists = exists_then_sweep
        result = reader.batch_exists_v2(keys, [self.tail(keys[-1])])
        self.assertEqual(result.kv_hit_pages, len(keys))
        self.client.batch_exists = real
        self.assertEqual(self.read(reader, keys), [False] * 5)
        self.assertEqual(self.read(reader, keys[-1:], PoolName.SWA), [False])

    def test_recorded_use_keeps_a_hot_prefix_and_evicts_the_cold_one(self):
        """Used pages are recent in the history: with room for one prefix the cold one goes."""
        hot, cold = self.keys("hot", 3), self.keys("cold", 3)
        self.now = _T0 - 5 * _HOUR
        writer = self.node()
        self.write(writer, hot + cold)
        self.record(hot + cold, _T0 - 5 * _HOUR)
        self.record(hot, _T0 - 1000)
        self.now = _T0
        gc = self.sweeper(writer, shard_bytes=3 * writer._layout.pool_bytes().full)
        gc._sweep_window(self.now)
        reader = self.node()
        self.assertEqual(reader.batch_exists(hot), 3)
        self.assertEqual(reader.batch_exists(cold), 0)

    def test_tails_and_full_pages_of_a_page_go_together_and_the_hit_falls_back(self):
        """Nodes end at pages 3 and 6. The cold pages 4-6 are evicted with the tail of 6, so
        the hit falls back to the node end at 3, whose pages stay hot."""
        keys = self.keys("d", 6)
        self.now = _T0 - 5 * _HOUR
        w = self.node()
        self.write(w, keys[2:3], PoolName.SWA)
        self.write(w, keys[-1:], PoolName.SWA)
        self.write(w, keys)
        self.record(keys, _T0 - 5 * _HOUR)
        self.record(keys[:3], _T0 - 1000)
        self.now = _T0
        self.sweeper(w, shard_bytes=3 * w._layout.pool_bytes().full)._sweep_window(
            self.now
        )
        reader = self.node()
        self.assertEqual(
            reader.batch_exists_v2(keys, [self.tail(keys[-1])]).kv_hit_pages, 3
        )
        self.assertEqual(self.read(reader, keys[2:3], PoolName.SWA), [True])
        self.assertEqual(self.read(reader, keys[-1:], PoolName.SWA), [False])


class TestConcurrentRequests(_RaceBase, CustomTestCase):
    def stress(self, n, seed, reap):
        """`n` readers restore overlapping prefixes of one 10-page prompt (one of them gives
        up after a random page, as an aborted request) while a writer rewrites pages and,
        with `reap`, sweeps run. Every page read holds its own bytes; without sweeps every
        page an existence check reported reads back."""
        rng = random.Random(seed)
        keys = self.keys("c", 10)
        self.now = _T0 - 3 * _HOUR
        self.write(self.node(), keys[-1:], PoolName.SWA)
        self.write(self.node(), keys)
        self.now = _T0
        gc = None
        if reap:
            self.record(keys, _T0 - 3 * _HOUR)
            gc = self.sweeper()
        lengths = [rng.randint(1, 10) for _ in range(n)]
        aborted = rng.randrange(n)
        # Built before the threads: node() patches the shared client factory.
        stores, writer_store = [self.node() for _ in range(n)], self.node()

        def reader(i):
            store = stores[i]
            q = lengths[i]
            hit = store.batch_exists(keys[:q])
            want = keys[:hit]
            if i == aborted:
                want = want[: rng.randint(0, len(want))]
            flags = self.read(store, want)
            if not reap:
                self.assertEqual(flags, [True] * len(want))

        def writer():
            self.write(writer_store, rng.sample(keys, 4))

        def sweeper():
            gc._sweep_window(self.now)

        fns = [lambda i=i: reader(i) for i in range(n)] + [writer]
        if reap:
            fns.append(sweeper)
        self.run_threads(*fns)


if __name__ == "__main__":
    unittest.main()
