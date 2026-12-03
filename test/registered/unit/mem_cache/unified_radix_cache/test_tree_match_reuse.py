"""SGLANG_OPT_TREE_MATCH_REUSE: a request matched again while the tree is unchanged
reuses its last match. Scheduling the same replayed queue with the flag on and off
must give the same matches, the same priority order and the same tree (node ids,
keys, access times, access-time counter)."""

import contextlib
import random
import unittest
from array import array
from unittest import mock

from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.match_memo import invalidate_match_memo
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components import base as component_base
from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
    UnifiedTreeCore,
    UnifiedTreeNode,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

PAGE = 4


@contextlib.contextmanager
def _reuse(cache, on):
    """The tree core reads SGLANG_OPT_TREE_MATCH_REUSE once at init; set both the
    env (the scheduler side reads it per call) and the core's cached flag."""
    core = cache.tree_core
    prev = core._match_reuse
    with envs.SGLANG_OPT_TREE_MATCH_REUSE.override(on):
        core._match_reuse = on
        try:
            yield
        finally:
            core._match_reuse = prev


def _device_or_cpu():
    from sglang.srt.utils import get_device

    try:
        return get_device()
    except RuntimeError:
        return "cpu"


class TestTreeMatchReuse(UnifiedRadixCacheFixtures, CustomTestCase):
    CONFIGS = [
        CacheConfig(page_size=PAGE, components=(ComponentType.FULL,), kv_size=4096),
        CacheConfig(
            page_size=PAGE,
            components=(ComponentType.FULL, ComponentType.SWA),
            sliding_window_size=4,
            kv_size=4096,
        ),
    ]

    def _run(self, cfg, seed, reuse):
        self.cfg = cfg
        id0 = UnifiedTreeNode.counter
        component_base._LAST_ACCESS_TIME_COUNTER_FLOAT = component_base.float64(1.0)
        with mock.patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            side_effect=_device_or_cpu,
        ):
            cache, allocator, req_to_token_pool = build_fixture(cfg)
        rng = random.Random(seed)
        stems = [
            [rng.randrange(5) for _ in range(rng.randrange(8, 48))] for _ in range(5)
        ]

        def insert(toks):
            n = len(toks) - len(toks) % PAGE
            if n and allocator.available_size() > n + 8 * PAGE:
                self._insert(cache, allocator, req_to_token_pool, toks[:n])

        for stem in stems:
            insert(stem)
        queue = []
        for i in range(8):
            toks = rng.choice(stems) + [
                rng.randrange(5) for _ in range(rng.randrange(0, 20))
            ]
            r = Req(f"r{i}", "", array("q", toks), SamplingParams())
            r.full_untruncated_fill_ids = r.origin_input_ids
            r.time_stats.wait_queue_entry_time = float(i)
            queue.append(r)
        policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=cache,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        trace = []
        held = []
        with _reuse(cache, reuse):
            for rnd in range(25):
                if rng.random() < 0.5:
                    insert(
                        rng.choice(stems)
                        + [rng.randrange(5) for _ in range(rng.randrange(0, 24))]
                    )
                if rng.random() < 0.25:
                    cache.evict(EvictParams(num_tokens=rng.choice([PAGE, 4 * PAGE])))
                order = policy.calc_priority(list(queue))
                trace.append(("order", rnd, [r.rid for r in order]))
                for r in order[: rng.randrange(1, len(order) + 1)]:
                    r.init_next_round_input(cache)
                    trace.append(
                        (rnd, r.rid, r.prefix_len, r.last_node - id0, r.host_hit_length)
                    )
                    if rng.random() < 0.3:
                        held.append((r.last_node, cache.inc_lock_ref(r.last_node)))
                while held and rng.random() < 0.5:
                    node_id, receipt = held.pop(0)
                    cache.dec_lock_ref(node_id, receipt.to_dec_params())
        nodes = sorted(
            (
                n.id - id0,
                None if n.parent is None else n.parent.id - id0,
                None if n.key is None else tuple(n.key.token_ids),
                float(n.last_access_time),
            )
            for n in cache.tree_core._node_arena.values()
        )
        lru_orders = []
        for lru in cache.tree_core.lru_lists.values():
            order, node = [], lru.head.lru_next[lru._pt]
            while node is not lru.tail:
                order.append(node.id - id0)
                node = node.lru_next[lru._pt]
            lru_orders.append(order)
        return (
            trace,
            nodes,
            lru_orders,
            float(component_base._LAST_ACCESS_TIME_COUNTER_FLOAT),
        )

    def test_same_scheduling_and_tree(self):
        for cfg in self.CONFIGS:
            for seed in range(4):
                with self.subTest(cfg=cfg, seed=seed):
                    self.assertEqual(
                        self._run(cfg, seed, True), self._run(cfg, seed, False)
                    )

    def test_reuse_engages_and_mutations_end_it(self):
        reused = []
        real = UnifiedTreeCore._touch_match_path

        def count(self, node):
            reused.append(node)
            return real(self, node)

        with (
            mock.patch.object(UnifiedTreeCore, "_touch_match_path", count),
            mock.patch.object(
                UnifiedTreeCore,
                "_match_prefix_helper",
                wraps=UnifiedTreeCore._match_prefix_helper,
                autospec=True,
            ) as walk,
        ):
            self._run(self.CONFIGS[1], 0, True)
        # Every match touches; only the walks that ran called the helper.
        self.assertGreater(len(reused), walk.call_count)

    def test_engagement_line(self):
        from sglang.srt.mem_cache.unified_cache import unified_tree_core as utc

        with (
            mock.patch.object(utc, "_REUSE_LOG_EVERY", 1),
            self.assertLogs(utc.logger.name, level="INFO") as logs,
        ):
            self._run(self.CONFIGS[0], 0, True)
        self.assertTrue(
            any(
                "site=tree_match_reuse reused=" in line and "used=True" in line
                for line in logs.output
            )
        )

    def test_what_invalidates_a_held_match(self):
        """The walk reruns exactly when an entry it read changed: a component record
        on the path, the parent's child entry, or the child entry past the last node;
        an insert elsewhere keeps the held match."""
        cfg = self.CONFIGS[1]
        self.cfg = cfg
        with mock.patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            side_effect=_device_or_cpu,
        ):
            cache, allocator, req_to_token_pool = build_fixture(cfg)
        base = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        self._insert(cache, allocator, req_to_token_pool, base[:8])
        self._insert(cache, allocator, req_to_token_pool, base)  # path: [0:8] -> [8:12]
        req = Req("r", "", array("q", base + [13, 14, 15, 16, 1]), SamplingParams())
        req.full_untruncated_fill_ids = req.origin_input_ids
        core = cache.tree_core
        walks = []
        real = UnifiedTreeCore._match_prefix_helper

        def counted(self, *args, **kwargs):
            walks.append(1)
            return real(self, *args, **kwargs)

        def match():
            walks.clear()
            req.init_next_round_input(cache)
            return len(walks)

        with (
            _reuse(cache, True),
            mock.patch.object(UnifiedTreeCore, "_match_prefix_helper", counted),
        ):
            self.assertEqual(match(), 1)
            self.assertEqual(match(), 0)  # unchanged: reused
            self._insert(cache, allocator, req_to_token_pool, [4, 4, 4, 4, 2, 2, 2, 2])
            self.assertEqual(match(), 0)  # another branch: still reused
            held = next(iter(req._tree_match_reuse.values()))
            mid = held.steps[0][2]
            cd = next(c for c in mid.component_data if c.value is not None)
            cd.value = cd.value.clone()  # a component record on the path changed
            self.assertEqual(match(), 1)
            parent, child_key, child = next(iter(req._tree_match_reuse.values())).steps[
                -1
            ][:3]
            parent.children.pop(child_key)  # the parent's child entry changed
            self.assertEqual(match(), 1)
            parent.children[child_key] = child
            self.assertEqual(match(), 1)
            self._insert(cache, allocator, req_to_token_pool, base + [13, 14, 15, 16])
            self.assertEqual(match(), 1)  # a child past the last node: longer match
            self.assertEqual(match(), 0)
            cache.reset()  # a flushed cache keeps no held match alive
            self.assertEqual(match(), 1)
            self.assertEqual(req.prefix_len, 0)
            # A request leaving the queue drops its holds; a finished one holds none.
            invalidate_match_memo(req)
            self.assertIsNone(req._tree_match_reuse)
            with mock.patch.object(Req, "finished", return_value=True):
                self.assertEqual(match(), 1)
            self.assertIsNone(req._tree_match_reuse)

    def test_identity_check_same_scheduling_and_tree(self):
        """SGLANG_OPT_TREE_MATCH_REUSE_IDENTITY_CHECK changes only how a held step is
        validated: the replay (inserts, evictions, splits, locks) must still schedule
        and leave the tree exactly as without reuse."""
        with envs.SGLANG_OPT_TREE_MATCH_REUSE_IDENTITY_CHECK.override(True):
            for cfg in self.CONFIGS:
                for seed in range(4):
                    with self.subTest(cfg=cfg, seed=seed):
                        self.assertEqual(
                            self._run(cfg, seed, True), self._run(cfg, seed, False)
                        )

    def test_identity_check_engagement_line(self):
        from sglang.srt.mem_cache.unified_cache import unified_tree_core as utc

        with (
            envs.SGLANG_OPT_TREE_MATCH_REUSE_IDENTITY_CHECK.override(True),
            mock.patch.object(utc, "_REUSE_LOG_EVERY", 1),
            self.assertLogs(utc.logger.name, level="INFO") as logs,
        ):
            self._run(self.CONFIGS[0], 0, True)
        self.assertTrue(
            any(
                "site=tree_match_reuse_identity checks=" in line and "used=True" in line
                for line in logs.output
            )
        )

    def test_identity_check_sees_splits_and_removals(self):
        """With the identity check, the tree's real mutations of a held path still
        rerun the walk: a split inside a path node (the old child is re-parented) and
        a leaf removal by eviction (the node is unregistered); an insert on another
        branch keeps the held match, and every result equals a fresh walk."""
        cfg = self.CONFIGS[0]  # FULL only: the 8-token node stays one node
        self.cfg = cfg
        with mock.patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            side_effect=_device_or_cpu,
        ):
            cache, allocator, req_to_token_pool = build_fixture(cfg)
        base = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        self._insert(cache, allocator, req_to_token_pool, base[:8])
        self._insert(cache, allocator, req_to_token_pool, base)  # path: [0:8] -> [8:12]
        req = Req("r", "", array("q", base + [13, 14, 15, 16, 1]), SamplingParams())
        req.full_untruncated_fill_ids = req.origin_input_ids
        walks = []
        real = UnifiedTreeCore._match_prefix_helper

        def counted(self, *args, **kwargs):
            walks.append(1)
            return real(self, *args, **kwargs)

        def match():
            walks.clear()
            req.init_next_round_input(cache)
            got, n_walks = (req.prefix_len, req.last_node), len(walks)
            with _reuse(cache, False):
                fresh = Req("f", "", req.origin_input_ids, SamplingParams())
                fresh.full_untruncated_fill_ids = fresh.origin_input_ids
                fresh.init_next_round_input(cache)
            self.assertEqual(got, (fresh.prefix_len, fresh.last_node))
            return n_walks

        with (
            _reuse(cache, True),
            envs.SGLANG_OPT_TREE_MATCH_REUSE_IDENTITY_CHECK.override(True),
            mock.patch.object(UnifiedTreeCore, "_match_prefix_helper", counted),
        ):
            self.assertEqual(match(), 1)
            self.assertEqual(match(), 0)  # unchanged: reused
            self._insert(cache, allocator, req_to_token_pool, [4, 4, 4, 4, 2, 2, 2, 2])
            self.assertEqual(match(), 0)  # another branch: still reused
            # Diverges after one page of the [0:8] node: _split_node re-parents it.
            self._insert(cache, allocator, req_to_token_pool, base[:4] + [0, 0, 0, 0])
            self.assertEqual(match(), 1)
            self.assertEqual(match(), 0)
            # Evicting everything removes the path leaves through _remove_leaf_from_parent.
            cache.evict(EvictParams(num_tokens=4096))
            self.assertEqual(match(), 1)
            self.assertEqual(req.prefix_len, 0)

    def test_reuse_flag_read_once_at_core_init(self):
        """match_prefix no longer reads the env per call: the core caches it."""
        cfg = self.CONFIGS[0]
        self.cfg = cfg
        with mock.patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            side_effect=_device_or_cpu,
        ):
            with envs.SGLANG_OPT_TREE_MATCH_REUSE.override(True):
                cache, allocator, req_to_token_pool = build_fixture(cfg)
        self.assertTrue(cache.tree_core._match_reuse)
        base = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        self._insert(cache, allocator, req_to_token_pool, base[:8])
        self._insert(cache, allocator, req_to_token_pool, base)
        req = Req("r", "", array("q", base + [13, 14, 15, 16, 1]), SamplingParams())
        req.full_untruncated_fill_ids = req.origin_input_ids
        walks = []
        real = UnifiedTreeCore._match_prefix_helper

        def counted(self, *args, **kwargs):
            walks.append(1)
            return real(self, *args, **kwargs)

        reuse_env = envs.SGLANG_OPT_TREE_MATCH_REUSE
        self.assertIs(reuse_env, envs.SGLANG_OPT_TREE_MATCH_REUSE)
        # Any read of the env raises, yet the core keeps reusing: the match
        # path uses only the value cached at init.
        with (
            mock.patch.object(
                reuse_env, "get", side_effect=AssertionError("env read per match")
            ),
            mock.patch.object(UnifiedTreeCore, "_match_prefix_helper", counted),
        ):
            req.init_next_round_input(cache)
            req.init_next_round_input(cache)
        self.assertEqual(len(walks), 1)  # second match reused the held one


if __name__ == "__main__":
    unittest.main()
