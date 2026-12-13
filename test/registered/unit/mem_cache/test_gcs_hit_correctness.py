"""Check prefix lengths, SWA boundaries and page contents on an in-memory store."""

import os
import random
import subprocess
import sys
import unittest

import torch
from gcs_test_utils import _HOUR, _T0, _HitBase, _value
from typing_extensions import override

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class TestExistenceCheckCompleteness(_HitBase, CustomTestCase):
    def test_a_failed_check_ends_the_prefix_and_the_next_exists_hits(self):
        self.fresh()
        w = self.writer()
        self.write(w, ["a", "b"], _T0)
        reader = self.writer()
        real = self.client.batch_exists
        calls = []

        def first_check_of_b_fails(keys):
            flags = real(keys)
            if not calls:
                calls.append(1)
                return [None if "/b." in k else f for k, f in zip(keys, flags)]
            return flags

        self.client.batch_exists = first_check_of_b_fails
        self.assertEqual(reader.batch_exists(["a", "b"]), 1)
        self.assertEqual(reader.batch_exists(["a", "b"]), 2)

    def test_a_hole_in_the_middle_keeps_the_prefix_before_it(self):
        """Nodes end at pages 16 and 32 and a middle KV page of the second node is gone.
        The existence check reports the end before the hole, not the end behind it: a hit at 32 would
        fail at the read of the hole and recompute the whole prompt."""
        self.fresh()
        keys = [f"m{i}" for i in range(32)]
        w = self.writer()
        for end in (15, 31):
            self.write(w, [keys[end]], _T0 - 12 * _HOUR, PoolName.SWA)
        self.write(w, keys, _T0 - 12 * _HOUR)
        self.client.objects.pop(w._layout.page_path(keys[20], PoolName.KV))
        self.now = _T0
        reader = self.writer()
        result = reader.batch_exists_v2(keys, [self.tail(keys[-1])])
        self.assertEqual(result.kv_hit_pages, 16)
        self.assertEqual(result.restorable_prefix_pages, [16])
        self.assert_reads(reader, keys[:16])

    def test_a_hole_never_turns_into_a_hit_on_the_kv_only_exists_check(self):
        self.fresh()
        keys = [f"h{i}" for i in range(8)]
        self.write(self.writer(), keys, _T0 - 2 * _HOUR)
        for hole in range(8):
            with self.subTest(hole=hole):
                saved = dict(self.client.objects)
                self.drop(self.writer(), keys[hole])
                self.now = _T0
                self.assertEqual(self.writer().batch_exists(keys), hole)
                self.client.objects = saved


class TestTailOnlySwa(_HitBase, CustomTestCase):
    def build(self, rng, n):
        """Writes n pages as nodes; each node writes its SWA tail, then its FULL pages a
        few seconds later. Returns node ends."""
        keys = [f"p{i}" for i in range(n)]
        cuts = sorted(rng.sample(range(1, n), rng.randint(0, n - 1))) if n > 1 else []
        ends = cuts + [n]
        t = _T0 - rng.uniform(1, 20) * _HOUR
        start = 0
        for end in ends:
            w = self.writer()
            self.write(w, [keys[end - 1]], t, PoolName.SWA)
            t += rng.uniform(0, 5)
            self.write(w, keys[start:end], t)
            t += rng.uniform(0, 1800)
            start = end
        self.now = _T0
        return keys, ends, self.writer()

    def check(self, keys, ends, reader, q):
        result = reader.batch_exists_v2(keys[:q], [self.tail(keys[q - 1])])
        true = [e for e in ends if e <= q]
        self.assertEqual(result.kv_hit_pages, max(true, default=0))
        self.assertLessEqual(set(result.restorable_prefix_pages), set(true))
        hit = result.kv_hit_pages
        self.assert_reads(reader, keys[:hit])
        if hit:
            self.assert_reads(reader, keys[hit - 1 : hit], PoolName.SWA)

    def test_random_prompts_hit_the_longest_stored_node_end(self):
        for seed in range(60):
            with self.subTest(seed=seed):
                self.fresh()
                rng = random.Random(seed)
                keys, ends, reader = self.build(rng, rng.randint(1, 10))
                self.check(keys, ends, reader, rng.randint(1, len(keys)))

    def test_prompt_end_positions(self):
        """Nodes end at pages 3 and 6. A prompt ending at a node end, inside a node, at a
        page boundary inside a node and one page past a node end hits the last node end
        it covers (a token past a page boundary adds no page key)."""
        self.fresh()
        keys = [f"p{i}" for i in range(7)]
        w = self.writer()
        for start, end in ((0, 3), (3, 6), (6, 7)):
            self.write(w, [keys[end - 1]], _T0 - 3 * _HOUR, PoolName.SWA)
            self.write(w, keys[start:end], _T0 - 3 * _HOUR)
        self.drop(w, keys[6], PoolName.SWA)  # the last node's tail never landed
        self.now = _T0
        reader = self.writer()
        for q, expected in ((3, 3), (6, 6), (5, 3), (4, 3), (7, 6), (1, 0)):
            with self.subTest(q=q):
                self.assertEqual(
                    reader.batch_exists_v2(
                        keys[:q], [self.tail(keys[q - 1])]
                    ).kv_hit_pages,
                    expected,
                )

    def test_ranks_agree_on_an_earlier_node_when_one_tail_is_missing(self):
        """Rank zero has both node ends. Rank one can restore only the first."""
        self.fresh()
        keys = [f"p{i}" for i in range(6)]
        restorable = []
        for rank in (0, 1):
            w = self.writer(rank)
            for start, end in ((0, 3), (3, 6)):
                self.write(w, [keys[end - 1]], _T0 - 3 * _HOUR, PoolName.SWA)
                self.write(w, keys[start:end], _T0 - 3 * _HOUR)
            if rank == 1:
                self.drop(w, keys[5], PoolName.SWA)
            self.now = _T0
            reader = self.writer(rank)
            result = reader.batch_exists_v2(keys, [self.tail(keys[-1])])
            restorable.append(set(result.restorable_prefix_pages))
        self.assertEqual(restorable[0], {3, 6})
        self.assertEqual(restorable[1], {3})
        self.assertEqual(max(restorable[0] & restorable[1], default=0), 3)


WINDOW = 16  # SWA tail pages of a node


class TestRankSkewOnLongNodes(_HitBase, CustomTestCase):
    """Both ranks stored nodes ending at pages 16 and 32 plus one long last node; the
    last tail never landed on rank 1. Both can restore page 32, so the request must hit it
    however long the last node is."""

    def agreed(self, n):
        keys = [f"p{i}" for i in range(n)]
        common = None
        for rank in (0, 1):
            w = self.writer(rank)
            for end in (16, 32, n):
                if rank == 1 and end == n:
                    continue
                self.write(w, keys[end - WINDOW : end], _T0 - 3 * _HOUR, PoolName.SWA)
            self.write(w, keys, _T0 - 3 * _HOUR)
            self.now = _T0
            tail = PoolTransfer(
                name=PoolName.SWA,
                keys=keys[-WINDOW:],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
            got = set(
                self.writer(rank).batch_exists_v2(keys, [tail]).restorable_prefix_pages
            )
            common = got if common is None else common & got
        return max(common, default=0)

    def test_the_previous_node_end_survives_a_lost_last_tail(self):
        for n in (48, 64, 65, 80, 128, 1000):
            with self.subTest(n=n):
                self.fresh()
                self.assertEqual(self.agreed(n), 32)


class TestSidecarName(_HitBase, CustomTestCase):
    def test_a_model_name_containing_the_pool_tag_does_not_make_full_pages_sidecars(
        self,
    ):
        store = self.store(config=dict(model_name="muse.swa.v2"))[0]
        sidecar, full = store._layout.page_names("a" * 64)
        self.assertEqual((len(sidecar), len(full)), (16, 16))
        self.assertTrue(all("a" * 64 + ".swa." in n for n in sidecar))
        self.assertFalse(any("a" * 64 + ".swa." in n for n in full))


class TestRestorePath(_HitBase, CustomTestCase):
    @override
    def setUp(self):
        super().setUp()
        self.keys = [f"r{i}" for i in range(6)]
        self.write(self.writer(), self.keys, _T0 - 5 * _HOUR)
        self.now = _T0
        self.reader = self.writer()
        self.assertEqual(self.reader.batch_exists(self.keys), 6)

    def test_a_short_or_corrupt_page_among_many_fails_only_that_page(self):
        bad = self.reader._layout.page_path("r3")
        for raw in (self.client.objects[bad][:-1], self.client.objects[bad] + b"x"):
            with self.subTest(size=len(raw)):
                self.client.objects[bad] = raw
                self.assertEqual(
                    self.read_flags(self.reader, self.keys),
                    [True] * 3 + [False] + [True] * 2,
                )

    def test_a_failed_page_never_lands_in_the_host_pool(self):
        _, full, _ = self.store()
        reader = self.reader
        reader.registered_pools[PoolName.KV] = full
        full.rows.fill_(7)
        bad = reader._layout.page_path("r1")
        self.client.objects[bad] = self.client.objects[bad][:-1]
        kv = PoolTransfer(
            name=PoolName.KV, keys=self.keys[:4], host_indices=torch.arange(16)
        )
        flags = reader.batch_get_v2([kv])[PoolName.KV]
        self.assertEqual(flags, [True, False, True, True])
        self.assertTrue(bool((full.rows[1] == 7).all()))
        self.assertTrue(torch.equal(full.rows[0], _value(PoolName.KV, "r0")))


class TestWriteThroughRaces(_HitBase, CustomTestCase):
    def test_an_exists_check_between_page_writes_never_reports_an_unwritten_page(self):
        """The native client writes a batch's pages in parallel, so page c can land before
        b. The existence check sees the hole at b and reports no hit (a has no SWA tail); the read of
        b misses without returning any bytes."""
        self.fresh()
        w = self.writer()
        self.write(w, ["a", "c"], _T0)
        self.write(w, ["c"], _T0, PoolName.SWA)
        reader = self.writer()
        self.assertEqual(reader.batch_exists(["a", "b", "c"]), 1)
        result = reader.batch_exists_v2(["a", "b", "c"], [self.tail("c")])
        self.assertEqual(result.kv_hit_pages, 0)
        self.assertEqual(self.read_flags(reader, ["a", "b", "c"]), [True, False, True])
        self.write(w, ["b"], _T0)
        self.assertEqual(self.read_flags(reader, ["a", "b", "c"]), [True, True, True])


class TestKeyStability(_HitBase, CustomTestCase):
    _HASH = "ab" * 32

    def path(self, store, pool=PoolName.KV):
        return store._layout.page_path(self._HASH, pool)

    def test_object_paths_are_identical_across_processes_and_hash_seeds(self):
        here = os.path.dirname(os.path.abspath(__file__))
        code = (
            "import sys, unittest; sys.path.insert(0, %r)\n"
            "import gcs_test_utils as u\n"
            "class T(u.GcsStoreFixture, unittest.TestCase):\n"
            "    def runTest(self): pass\n"
            "t = T(); t.setUp(); s = t.store()[0]\n"
            "print(s._layout.page_path(%r, 'kv'))\n"
            "print(s._layout.page_path(%r, 'swa'))\n"
        ) % (here, self._HASH, self._HASH)
        outs = set()
        for seed in ("0", "1", "12345"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            outs.add(
                subprocess.run(
                    [sys.executable, "-c", code],
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
            )
        self.assertEqual(len(outs), 1)
        (out,) = outs
        store = self.store()[0]
        self.assertEqual(
            out.split(), [self.path(store), self.path(store, pool=PoolName.SWA)]
        )
        # Pin the default layout so changes that orphan stored pages are visible.
        self.assertEqual(len(store._layout.shard_names), 16)
        self.assertEqual(store._layout.shard_name(self._HASH), "15")

    def test_a_stored_page_has_a_fixed_object_path_and_bytes(self):
        """Literal paths and payloads: a change here orphans every page already stored."""
        store, full, swa = self.store()
        full.rows[:] = torch.arange(48).reshape(4, 12)
        swa.rows[:] = 100 + torch.arange(48).reshape(4, 12)
        store.batch_set_v2(
            [
                PoolTransfer(name=n, keys=[self._HASH], host_indices=torch.arange(4))
                for n in (PoolName.KV, PoolName.SWA)
            ]
        )
        tag = "layout-a_muse-revision-layout_0_16"
        self.assertEqual(
            self.client.objects,
            {
                f"shared/15/kv/{self._HASH}.{tag}.bin": bytes(range(12)),
                f"shared/15/kv/{self._HASH}.swa.{tag.split('_')[0]}.{tag}.bin": bytes(
                    range(100, 112)
                ),
            },
        )

    def test_the_key_changes_with_every_identity_factor(self):
        base = self.path(self.store()[0])
        variants = {
            "rank": self.store(rank=1),
            "model": self.store(config=dict(model_name="muse-other")),
            "tp size": self.store(config=dict(tp_size=8)),
            "cp": self.store(config=dict(attn_cp_size=2, attn_cp_rank=1)),
        }
        for name, (store, _, _) in variants.items():
            with self.subTest(name):
                self.assertNotEqual(self.path(store), base)
        # The KV format tag carries the page shape (page size) and dtype.
        store, full, _ = self.store()
        full.storage_format_tag = "layout-b"
        self.assertNotEqual(self.path(store), base)
        swa_base = self.path(self.store()[0], pool=PoolName.SWA)
        self.assertNotEqual(
            self.path(self.store(pool_tag="layout-b")[0], pool=PoolName.SWA), swa_base
        )
        dcp = [
            self.path(
                self.store(
                    rank=1,
                    mla=True,
                    config=dict(dcp_size=2, dcp_rank=1, logical_page_size=p),
                )[0]
            )
            for p in (256, 512)
        ]
        self.assertNotEqual(*dcp)
        # A restart (new instance) writes to the same path.
        self.assertEqual(self.path(self.store()[0]), base)


class TestSwaRankAgreement(_HitBase, CustomTestCase):
    """Two TP ranks store the same nodes; some SWA tails never land on one rank. The
    controller keeps the lengths every rank reports, so each rank must report every node
    end it can restore, not only its longest."""

    def write_rank(self, rank, keys, ends, lost, tail_at, full_at):
        w = self.writer(rank)
        start = 0
        for end in ends:
            if end not in lost:
                self.write(w, [keys[end - 1]], tail_at(end), PoolName.SWA)
            self.write(w, keys[start:end], full_at(end))
            start = end

    def agreed(self, keys):
        self.now = _T0
        common = None
        for rank in (0, 1):
            result = self.writer(rank).batch_exists_v2(keys, [self.tail(keys[-1])])
            got = set(result.restorable_prefix_pages)
            common = got if common is None else common & got
        return max(common, default=0)


if __name__ == "__main__":
    unittest.main()
