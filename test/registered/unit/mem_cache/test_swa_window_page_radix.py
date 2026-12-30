"""A window pool paged finer than the tree page under the radix cache.

Decode retires a request's window in window pages, so its cursor can stop inside
a tree page. Every insert must still read a cursor on a tree page, and the pools
must balance once the tree is evicted.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from unittest import mock

import torch
from parameterized import parameterized
from swa_cache_world import (
    PAGE,
    POISON,
    SWA,
    SWA_POOL,
    WINDOW,
    cpu_ci_tree_core_selection,
    kv_value,
)
from test_swa_keep_prefill_chunk_windows import (
    BIG_CHUNK,
    PrefillWorld,
    _bf16,
    _tokens,
)

from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
from sglang.srt.runtime_context import get_serving
from sglang.test.tree_slots import tree_slots_of

SWA_PAGE = PAGE // 4


def _world() -> PrefillWorld:
    return PrefillWorld(keep=False, swa_page_size=SWA_PAGE)


class TestSWAWindowPageRadix(unittest.TestCase):
    def test_finish_inside_a_tree_page_balances_the_pools(self):
        """A request that finishes with its window cursor inside a tree page
        inserts on a tree-page cursor and leaks no window row."""
        w = _world()
        full0 = w.allocator.full_available_size()
        swa0 = w.allocator.swa_available_size()
        reqs = [
            w.admit(_tokens(7, 300), BIG_CHUNK),
            w.admit(_tokens(7, 150) + _tokens(8, 250), BIG_CHUNK),
        ]
        final_cursors = [
            w.decode(r, 2 * WINDOW + steps, evict_every=1)[-1]
            for r, steps in zip(reqs, (5, 11))
        ]
        self.assertTrue(
            any(c % PAGE for c in final_cursors),
            f"no request finishes mid tree page: {final_cursors}",
        )
        w.cache.sanity_check()
        for r in reqs:
            w.finish(r)
            self.assertEqual(r.kv.get_evicted_seqlen(SWA_POOL) % PAGE, 0)
        w.cache.sanity_check()
        self.assertEqual(w.cache.tree_core.component_protected_size_[SWA], 0)
        w.evict(swa_tokens=10**6, full_tokens=10**6)
        self.assertEqual(w.allocator.full_available_size(), full0)
        self.assertEqual(w.allocator.swa_available_size(), swa0)

    def test_finished_leaf_keeps_no_unmatchable_window(self):
        """A finished request whose output leaf would keep fewer than a window
        of live rows past a retired gap frees them: a match cannot end there."""
        w = _world()
        for seed, steps in ((7, 5), (8, 11), (9, 40)):
            r = w.admit(_tokens(seed, 300), BIG_CHUNK)
            w.decode(r, 2 * WINDOW + steps, evict_every=1)
            w.finish(r)
        stack = [(w.cache.tree_core.root_node, 0)]
        while stack:
            node, run = stack.pop()
            live = node.component_data[SWA].value is not None
            run = run + len(node.key) if live else 0
            if live and not node.children:
                self.assertGreaterEqual(run, WINDOW, "an unmatchable live leaf")
            stack.extend((child, run) for child in node.children.values())
        w.cache.sanity_check()

    def test_prompt_prefix_hit_reads_the_cold_window(self):
        """A later request hits the finished request's prompt, and the window
        it reads holds the values the prefill wrote, never a freed row."""
        w = _world()
        base = _tokens(9, 2 * BIG_CHUNK)
        a = w.admit(base, BIG_CHUNK)
        w.decode(a, 2 * WINDOW + 5, evict_every=1)
        w.finish(a)
        w.poison_free_swa()
        want = [_bf16(kv_value(t, p)) for p, t in enumerate(base)]
        for k in (BIG_CHUNK, 2 * BIG_CHUNK):
            m = w.match(base[:k] + _tokens(60 + k, PAGE))
            n = m.device_prefix_len
            self.assertEqual(n, k, f"a hit ends at {k}")
            full = w.device_indices(m).to(torch.int64)
            lo = max(0, n - (WINDOW + 1))
            got = w.swa_values(full[lo:])
            self.assertEqual(got, want[lo:n], f"warm window at {k} == cold")
            self.assertNotIn(POISON, got)
        w.cache.sanity_check()

    @parameterized.expand(
        [
            # The prompt ends inside the last protected tree page.
            ("same_tree_page", None, 26, 10),
            # The prompt ends a whole tree page below the protected end.
            ("tree_page_below", None, 10, 26),
            ("tree_page_below_equal_pages", PAGE, 10, 26),
        ]
    )
    def test_strip_thinking_release_leaves_tree_rows(
        self, _name, swa_page_size, prompt_len, output_len
    ):
        """A strip-thinking retraction owns only the prompt, less than its
        re-prefill's checkpoint protected: the tail release must not free the
        tree's rows past the prompt."""
        w = PrefillWorld(keep=False, swa_page_size=swa_page_size or SWA_PAGE)
        full0 = w.allocator.full_available_size()
        swa0 = w.allocator.swa_available_size()
        prompt, outputs = _tokens(11, prompt_len), _tokens(12, output_len)
        with get_serving().override(strip_thinking_cache=True):
            req = w.admit(prompt, BIG_CHUNK, outputs=outputs)
            req.reasoning_tokens = len(outputs)
            protected = req.kv.cache_protected_len
            self.assertEqual(protected, 2 * PAGE)
            self.assertEqual(req.owned_kv_len(), len(prompt))
            with w._env():
                release_kv_cache(req, w.cache, checkpoint=False)
        w.poison_free_swa()
        seq = (prompt + outputs)[:protected]
        match = w.match(seq + _tokens(13, PAGE))
        self.assertEqual(match.device_prefix_len, protected)
        got = w.swa_values(w.device_indices(match).to(torch.int64))
        tail = range(max(0, protected - WINDOW), protected)
        self.assertEqual(
            [got[p] for p in tail], [_bf16(kv_value(seq[p], p)) for p in tail]
        )
        w.evict(swa_tokens=10**6, full_tokens=10**6)
        self.assertEqual(w.allocator.full_available_size(), full0)
        self.assertEqual(w.allocator.swa_available_size(), swa0)

    def test_recurrent_state_tree_is_refused(self):
        """Finish rounds the window cursor past a state checkpoint's window."""
        w = _world()
        slots = tree_slots_of(
            (ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
            window=WINDOW,
            checkpoint_interval=PAGE,
        )
        params = CacheInitParams(
            req_to_token_pool=w.req_to_token_pool,
            token_to_kv_pool_allocator=w.allocator,
            page_size=PAGE,
            disable=False,
            sliding_window_size=WINDOW,
            tree_slots=slots,
        )
        swa_slot = next(s for s in slots if s.window is not None)
        with self.assertRaisesRegex(ValueError, "recurrent states"):
            SWAComponent(mock.Mock(), params, swa_slot)

    def test_native_tree_core_falls_back_to_python(self):
        """Only the Python core aligns the window cursor; the default native
        core would assert on the first insert, so selection falls back."""
        rust = mock.Mock()
        with cpu_ci_tree_core_selection(rust):
            w = PrefillWorld(keep=False, swa_page_size=SWA_PAGE, pin_python=False)
        rust.assert_not_called()
        self.assertEqual(w.cache._tree_core_backend, "python")


if __name__ == "__main__":
    unittest.main()
