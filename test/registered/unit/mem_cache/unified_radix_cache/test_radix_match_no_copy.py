"""SGLANG_OPT_PREFIX_MATCH_NO_COPY on the unified tree: match_prefix page-aligns the
request key as a limit view instead of a sliced copy. The match walk must give the
same results and leave the same tree (node ids, keys, access times) as the copy."""

import random
import unittest
from array import array
from unittest import mock

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components import base as component_base
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _device_or_cpu():
    from sglang.srt.utils import get_device

    try:
        return get_device()
    except RuntimeError:
        return "cpu"


class TestMatchKeyView(CustomTestCase):
    def test_view_equals_slice(self):
        """page_aligned_view has the length, child keys and match results of the
        sliced page_aligned key, for plain and bigram keys, with and without a limit."""
        rng = random.Random(0)
        for trial in range(400):
            page = rng.choice([1, 2, 4, 16])
            bigram = rng.random() < 0.4
            toks = array("q", [rng.randrange(4) for _ in range(rng.randrange(0, 90))])
            limit = rng.choice([None, rng.randrange(0, len(toks) + 2)])
            ns = rng.choice([{}, {"extra_key": "lora-a"}, {"cache_salt": "s1"}])
            key = RadixKey(toks, is_bigram=bigram, limit=limit, **ns)
            view = key.page_aligned_view(page)
            self.assertEqual(key.limit, limit)  # the incoming key is untouched
            copy = key.page_aligned(page)
            self.assertEqual(len(view), len(copy), trial)
            self.assertEqual(list(view), list(copy), trial)
            self.assertEqual(
                (view.extra_key, view.cache_salt), (copy.extra_key, copy.cache_salt)
            )
            for off in range(0, len(copy) + 1, page):
                # An edge continuing the key from off (past the aligned end), so the
                # match runs into the view's limit rather than diverging early.
                edge = RadixKey(array("q", list(toks[off:])), is_bigram=bigram, **ns)
                self.assertEqual(
                    edge.match_at(view, off, page), edge.match_at(copy, off, page)
                )
                if off + page <= len(copy):
                    self.assertEqual(
                        view.child_key_at(off, page), copy.child_key_at(off, page)
                    )


class TestMatchNoCopyTreeTrace(UnifiedRadixCacheFixtures, CustomTestCase):
    CONFIGS = [
        CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=2048),
        CacheConfig(
            page_size=4,
            components=(ComponentType.FULL, ComponentType.SWA),
            sliding_window_size=4,
            kv_size=2048,
        ),
        CacheConfig(
            page_size=4, components=(ComponentType.FULL,), kv_size=2048, is_eagle=True
        ),
    ]

    def _run(self, cfg, seed, no_copy):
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
            [rng.randrange(6) for _ in range(rng.randrange(5, 40))] for _ in range(6)
        ]
        trace = []
        with envs.SGLANG_OPT_PREFIX_MATCH_NO_COPY.override(no_copy):
            for rnd in range(60):
                stem = rng.choice(stems)
                toks = stem + [rng.randrange(6) for _ in range(rng.randrange(0, 11))]
                if rng.random() < 0.4 and allocator.available_size() > len(toks) + 8:
                    self._insert(cache, allocator, req_to_token_pool, toks)
                limit = rng.choice([None, rng.randrange(0, len(toks) + 1)])
                m = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", toks), limit=limit))
                )
                trace.append(
                    (
                        rnd,
                        m.device_prefix_len,
                        m.host_hit_length,
                        m.best_match_node - id0,
                    )
                )
        nodes = sorted(
            (
                n.id - id0,
                None if n.parent is None else n.parent.id - id0,
                None if n.key is None else tuple(n.key.token_ids),
                float(n.last_access_time),
            )
            for n in cache.tree_core._node_arena.values()
        )
        return trace, nodes

    def test_same_matches_and_tree(self):
        for cfg in self.CONFIGS:
            for seed in range(3):
                with self.subTest(cfg=cfg, seed=seed):
                    self.assertEqual(
                        self._run(cfg, seed, True), self._run(cfg, seed, False)
                    )


if __name__ == "__main__":
    unittest.main()
