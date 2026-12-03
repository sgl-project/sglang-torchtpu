"""SGLANG_OPT_RADIX_MATCH_MEMO: the memoized token comparisons give the same
answers as RadixKey, and a scheduling-like trace with the memo on leaves the
tree (topology, node ids, access times, evictions) and every match result
identical to the same trace with it off."""

import random
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from sglang.srt.mem_cache.match_memo import (
    MatchMemo,
    get_match_memo,
    invalidate_match_memo,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components import base as component_base
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class _FakeReq(SimpleNamespace):
    """The Req fields the memo reads; weak-referenceable like Req."""


def _fake_req(tokens, output=(), extra_key=None):
    return _FakeReq(
        origin_input_ids=array("q", tokens),
        output_ids=array("q", output),
        extra_key=extra_key,
        cache_salt=None,
        multimodal_inputs=None,
    )


# A memo signature for direct MatchMemo tests: no namespace.
_SIG = (None, 0, None, 0, None, None)


def _device_or_cpu():
    from sglang.srt.utils import get_device

    try:
        return get_device()
    except RuntimeError:
        return "cpu"


class TestMatchMemoComparisons(CustomTestCase):
    def test_match_at_and_child_key_agree_with_radix_key(self):
        rng = random.Random(0)
        for trial in range(300):
            page = rng.choice([1, 2, 4, 16])
            bigram = rng.random() < 0.3
            base = [rng.randrange(5) for _ in range(rng.randrange(1, 200))]
            req = _fake_req(base)
            memo = MatchMemo(_SIG, verify=False)
            edges = {}
            for call in range(8):
                offset = rng.randrange(0, max(1, len(base) - 1))
                # Edge: a copy of a stretch of base, sometimes with a mismatch.
                stretch = list(base[offset : offset + rng.randrange(1, 64)])
                if stretch and rng.random() < 0.5:
                    stretch[rng.randrange(len(stretch))] += 7
                node_id = rng.randrange(4)
                if node_id not in edges or rng.random() < 0.3:
                    # A new key object (as a split or insert would make).
                    edges[node_id] = RadixKey(array("q", stretch), is_bigram=bigram)
                edge = edges[node_id]
                limit = rng.choice([None, rng.randrange(0, len(base) + 1)])
                key = RadixKey(req.origin_input_ids, is_bigram=bigram, limit=limit)
                if offset > len(key):
                    continue
                expected = edge.match_at(key, offset, page_size=page)
                got = memo.match_at(node_id, edge, key, offset, page)
                self.assertEqual(got, expected, (trial, call, offset, limit))
                if offset + page <= len(key):
                    self.assertEqual(
                        memo.child_key_at(key, offset, page),
                        key.child_key_at(offset, page),
                    )

    def test_memo_resets_when_tokens_change(self):
        req = _fake_req([1, 2, 3, 4])
        with envs.SGLANG_OPT_RADIX_MATCH_MEMO.override(True):
            memo = get_match_memo(req)
            self.assertIs(get_match_memo(req), memo)
            req.output_ids.append(9)
            self.assertIsNot(get_match_memo(req), memo)
            memo = get_match_memo(req)
            req.origin_input_ids = array("q", [1, 2, 3, 4])
            self.assertIsNot(get_match_memo(req), memo)
            memo = get_match_memo(req)
            invalidate_match_memo(req)
            self.assertIsNot(get_match_memo(req), memo)
            req.multimodal_inputs = object()
            self.assertIsNone(get_match_memo(req))
        req.multimodal_inputs = None
        self.assertIsNone(get_match_memo(req))  # flag off


class TestMatchMemoInvariants(CustomTestCase):
    def test_memo_is_not_in_params_repr(self):
        # The rank-consensus checker compares MatchPrefixParams by repr; the
        # memo is rank-local.
        key = RadixKey(array("q", [1, 2, 3, 4]))
        with_memo = MatchPrefixParams(key=key, match_memo=MatchMemo(_SIG, False))
        self.assertEqual(repr(with_memo), repr(MatchPrefixParams(key=key)))
        self.assertEqual(with_memo, MatchPrefixParams(key=key))

    def test_stale_edges_are_dropped_each_round(self):
        tokens = array("q", range(64))
        req = _fake_req(tokens)
        key = RadixKey(req.origin_input_ids)
        with envs.SGLANG_OPT_RADIX_MATCH_MEMO.override(True):
            for rnd in range(50):
                memo = get_match_memo(req)
                # A fresh edge object each round (a node evicted and
                # reinserted under a new id).
                edge = RadixKey(array("q", range(16)))
                memo.match_at(1000 + rnd, edge, key, 0, 4)
                self.assertLessEqual(len(memo.edges), 2)

    def test_verify_catches_in_place_token_change(self):
        # The invariant the memo relies on; verify mode turns a violation into
        # an assertion instead of a silently different match.
        req = _fake_req(list(range(8)))
        edge = RadixKey(array("q", range(8)))
        with (
            envs.SGLANG_OPT_RADIX_MATCH_MEMO.override(True),
            envs.SGLANG_OPT_RADIX_MATCH_MEMO_VERIFY.override(True),
        ):
            memo = get_match_memo(req)
            self.assertEqual(
                memo.match_at(7, edge, RadixKey(req.origin_input_ids), 0, 4), 8
            )
            req.origin_input_ids[6] = 99
            memo = get_match_memo(req)
            with self.assertRaises(AssertionError):
                memo.match_at(7, edge, RadixKey(req.origin_input_ids), 0, 4)


class TestMatchMemoLifecycle(CustomTestCase):
    def test_policy_drops_memos_of_requests_that_left(self):
        import weakref

        from sglang.srt.managers.schedule_policy import SchedulePolicy

        policy = SchedulePolicy.__new__(SchedulePolicy)
        policy._match_memo_reqs = weakref.WeakValueDictionary()
        policy.tree_cache = SimpleNamespace(supports_match_memo=lambda: True)
        a, b = _fake_req([1, 2, 3, 4]), _fake_req([5, 6, 7, 8])
        with envs.SGLANG_OPT_RADIX_MATCH_MEMO.override(True):
            self.assertTrue(policy._sync_match_memos([a, b]))
            get_match_memo(a), get_match_memo(b)
            # b aborted / staged elsewhere: its memo goes on the next pass.
            self.assertTrue(policy._sync_match_memos([a]))
            self.assertIsNotNone(a._radix_match_memo)
            self.assertIsNone(b._radix_match_memo)
            policy.drop_match_memos()
            self.assertIsNone(a._radix_match_memo)
            # Tracking is weak: a request that is gone is not kept alive.
            self.assertTrue(policy._sync_match_memos([a, b]))
            del b
            import gc

            gc.collect()
            self.assertEqual(list(policy._match_memo_reqs.values()), [a])
            # A tree that ignores the memo never gets one.
            policy.tree_cache = SimpleNamespace(supports_match_memo=lambda: False)
            self.assertFalse(policy._sync_match_memos([a]))


class TestMatchMemoTreeTrace(UnifiedRadixCacheFixtures, CustomTestCase):
    """The same randomized scheduling trace (sessions growing turn by turn,
    every waiting request matched each round in queue order, insertions,
    evictions under pressure) with the memo off and on must produce identical
    match results and identical tree states, node ids and access times
    included (both relative to the run's start)."""

    CONFIGS = [
        CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=2048),
        CacheConfig(
            page_size=4,
            components=(ComponentType.FULL, ComponentType.SWA),
            sliding_window_size=4,
            kv_size=2048,
        ),
    ]

    def _snapshot(self, cache, id0, t0):
        core = cache.tree_core
        nodes = []
        for node in core._node_arena.values():
            key = node.key
            nodes.append(
                (
                    node.id - id0,
                    None if node.parent is None else node.parent.id - id0,
                    None if key is None else tuple(key.token_ids),
                    float(node.last_access_time) - t0,
                    node.evicted,
                    tuple(sorted(c.id - id0 for c in node.children.values())),
                )
            )
        return sorted(nodes, key=lambda n: n[0])

    def _run(self, cfg, seed, memo_on):
        self.cfg = cfg
        id0 = UnifiedTreeNode.counter
        # Both runs start the tree's time counter from the same value, so the
        # recorded access times compare exactly.
        component_base._LAST_ACCESS_TIME_COUNTER_FLOAT = component_base.float64(1.0)
        t0 = 0.0
        # The tree is device-agnostic; on a host without an accelerator, build
        # the pools on the CPU.
        with mock.patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            side_effect=_device_or_cpu,
        ):
            cache, allocator, req_to_token_pool = build_fixture(cfg)
        rng = random.Random(seed)
        self.memo_hits = getattr(self, "memo_hits", 0)
        self.memo_misses = getattr(self, "memo_misses", 0)
        page = cfg.page_size
        sessions = [
            [rng.randrange(50) for _ in range(page * rng.randrange(2, 6))]
            for _ in range(5)
        ]
        trace = []
        with (
            envs.SGLANG_OPT_RADIX_MATCH_MEMO.override(memo_on),
            envs.SGLANG_OPT_RADIX_MATCH_MEMO_VERIFY.override(memo_on),
        ):
            waiting = [_fake_req(s) for s in sessions]
            for rnd in range(40):
                # One priority pass: match every waiting request in queue order.
                for req in waiting:
                    tokens = req.origin_input_ids + req.output_ids
                    m = cache.match_prefix(
                        MatchPrefixParams(
                            key=RadixKey(tokens), match_memo=get_match_memo(req)
                        )
                    )
                    memo = getattr(req, "_radix_match_memo", None)
                    if memo is not None:
                        self.memo_hits += memo.hits
                        self.memo_misses += memo.misses
                        memo.hits = memo.misses = 0
                    trace.append(
                        (
                            rnd,
                            m.device_prefix_len,
                            m.host_hit_length,
                            m.last_device_node - id0,
                            m.best_match_node - id0,
                        )
                    )
                op = rng.random()
                if op < 0.5 and waiting:
                    # Admit one request: insert its prompt plus a reply, and
                    # requeue the next turn of its session (a new request).
                    req = waiting.pop(rng.randrange(len(waiting)))
                    tokens = list(req.origin_input_ids) + [
                        rng.randrange(50) for _ in range(page * rng.randrange(1, 4))
                    ]
                    if allocator.available_size() < len(tokens) + 2 * page:
                        cache.evict(EvictParams(num_tokens=len(tokens) + 2 * page))
                    if allocator.available_size() >= len(tokens) + 2 * page:
                        self._insert(cache, allocator, req_to_token_pool, tokens)
                    nxt = tokens + [rng.randrange(50) for _ in range(page)]
                    waiting.append(_fake_req(nxt))
                elif op < 0.7:
                    cache.evict(EvictParams(num_tokens=page * rng.randrange(1, 8)))
                elif op < 0.8 and waiting:
                    # A request whose prompt diverges inside an existing edge.
                    src = rng.choice(waiting)
                    cut = rng.randrange(1, len(src.origin_input_ids))
                    waiting.append(
                        _fake_req(
                            list(src.origin_input_ids[:cut])
                            + [rng.randrange(50, 60) for _ in range(page)]
                        )
                    )
                elif waiting:
                    rng.shuffle(waiting)
                trace.append(("tree", rnd, self._snapshot(cache, id0, t0)))
        cache.sanity_check()
        return trace

    def test_trace_identical_with_memo(self):
        self.memo_hits = self.memo_misses = 0
        for cfg in self.CONFIGS:
            for seed in range(6):
                with self.subTest(cfg=cfg.label, seed=seed):
                    saved = component_base._LAST_ACCESS_TIME_COUNTER_FLOAT
                    try:
                        off = self._run(cfg, seed, memo_on=False)
                        on = self._run(cfg, seed, memo_on=True)
                    finally:
                        # Keep the process-wide counter monotonic for later tests.
                        component_base._LAST_ACCESS_TIME_COUNTER_FLOAT = max(
                            saved, component_base._LAST_ACCESS_TIME_COUNTER_FLOAT
                        )
                    self.assertEqual(len(off), len(on))
                    for a, b in zip(off, on):
                        self.assertEqual(a, b)
        # The trace reuses most compares and recomputes after splits/new keys.
        self.assertGreater(self.memo_hits, self.memo_misses)
        self.assertGreater(self.memo_misses, 0)


if __name__ == "__main__":
    unittest.main()
