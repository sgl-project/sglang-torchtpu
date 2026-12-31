"""CPU checks of the hook that overlaps a large HiCache load-back with decode."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.plugins.hook_registry import HookType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs
from sglang_tpu.hooks import HOOKS, hicache_load_back_overlap
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MIN_TOKENS = 1000
SLICE_PAGES = 8
ANCHOR = 7


class _FakeController(TpuDMAHybridCacheController):
    def __init__(self):
        self.load_queue = []
        self.slice_pages = []

    def start_loading_in_slices(self, slice_pages):
        self.slice_pages.append(slice_pages)
        return 0


class _FakeCache(UnifiedRadixCache):
    """The load-back surface the hook drives; a load lands on ``land``."""

    def __init__(self, *, loadable: bool = True):
        self.cache_controller = _FakeController()
        self.buffer_pipeline = None
        self.linker = None
        self.ongoing_load_back = {}
        self.loadable = loadable
        self.loads = []

    def load_back(self, node_id, mem_quota=None, req=None):
        self.loads.append((node_id, req))
        if self.loadable:
            self.ongoing_load_back[node_id] = object()
        return self.loadable

    def land(self):
        self.ongoing_load_back.clear()


def _running(num_reqs: int):
    return SimpleNamespace(is_empty=lambda: num_reqs == 0)


def _req(host_hit_length: int, node=ANCHOR):
    return SimpleNamespace(
        host_hit_length=host_hit_length,
        best_match_node=node,
        full_untruncated_fill_ids=[0] * (host_hit_length + 300),
        prefix_len=100,
        window_host_hit_lengths={},
    )


class _FakeAdder:
    """The admission pricing the hook consults: everything fits under ``free``."""

    def __init__(self, cache, running, free=10**9):
        self.tree_cache = cache
        self.running_batch = running
        self.rem_chunk_tokens = 4096
        self.preempt_list = []
        self.free = free
        self.memory_budget = SimpleNamespace(state_slots_fit=lambda slots: True)
        self.priced = []

    def _prefill_charge(self, req):
        return len(req.full_untruncated_fill_ids) - req.prefix_len, 1

    def _check_prefill_budget(self, req, *, total_tokens, **pricing):
        self.priced.append(dict(total_tokens=total_tokens, **pricing))
        return total_tokens < self.free, None


class TestHicacheLoadBackOverlapHook(CustomTestCase):
    def setUp(self):
        for patcher in (
            envs.SGLANG_TPU_HICACHE_OVERLAP_LOAD_BACK_MIN_TOKENS.override(MIN_TOKENS),
            envs.SGLANG_TPU_HICACHE_OVERLAP_LOAD_BACK_SLICE_PAGES.override(SLICE_PAGES),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(pp_size=1),
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            mock.patch(
                "sglang.srt.distributed.parallel_state.get_tensor_model_parallel_rank",
                return_value=0,
            ),
        ):
            patcher.__enter__()
            self.addCleanup(patcher.__exit__, None, None, None)
        self.cache = _FakeCache()
        self.original = mock.Mock(return_value=False)

    def _defer(self, req, *, running=4, cache=None, free=10**9):
        self.adder = _FakeAdder(cache or self.cache, _running(running), free)
        return hicache_load_back_overlap.defer_admission_behind_load_back(
            self.original, self.adder, req
        )

    def test_registered_around_prefill_adder_should_defer(self):
        self.assertIn(
            (
                "sglang.srt.managers.schedule_policy.PrefillAdder.should_defer",
                hicache_load_back_overlap.defer_admission_behind_load_back,
                HookType.AROUND,
            ),
            HOOKS,
        )

    def test_large_host_hit_starts_a_requestless_load_and_defers(self):
        self.assertTrue(self._defer(_req(MIN_TOKENS)))
        self.assertEqual(self.cache.loads, [(ANCHOR, None)])
        self.assertEqual(self.cache.cache_controller.slice_pages, [SLICE_PAGES])

    def test_admits_nobody_until_the_load_lands(self):
        self.assertTrue(self._defer(_req(MIN_TOKENS)))
        # A device-hit request could match the loaded nodes before their pages land.
        self.assertTrue(self._defer(_req(0, node=3)))
        self.assertTrue(self._defer(_req(MIN_TOKENS)))
        self.assertEqual(len(self.cache.loads), 1)

        self.cache.land()
        # Once landed the head is a device hit and is admitted.
        self.assertFalse(self._defer(_req(0)))
        self.assertEqual(len(self.cache.loads), 1)

    def test_next_large_hit_after_landing_starts_its_own_load(self):
        self._defer(_req(MIN_TOKENS))
        self.cache.land()
        self.assertTrue(self._defer(_req(MIN_TOKENS, node=9)))
        self.assertEqual([node for node, _ in self.cache.loads], [ANCHOR, 9])

    def test_small_host_hit_loads_with_its_prefill(self):
        self.assertFalse(self._defer(_req(MIN_TOKENS - 1)))
        self.assertEqual(self.cache.loads, [])

    def test_priced_as_admission_prices_it(self):
        self._defer(_req(MIN_TOKENS))
        (pricing,) = self.adder.priced
        self.assertEqual(pricing["total_tokens"], MIN_TOKENS + 200)
        self.assertEqual(pricing["extend_input_len"], 200)
        self.assertEqual(pricing["host_hit_tokens"], MIN_TOKENS)
        self.assertEqual(pricing["chunk_limit"], 4096)

    def test_request_admission_would_refuse_is_not_loaded(self):
        self.assertFalse(self._defer(_req(MIN_TOKENS), free=MIN_TOKENS))
        self.assertEqual(self.cache.loads, [])

    def test_candidate_that_preempted_runners_loads_with_its_prefill(self):
        self.adder = _FakeAdder(self.cache, _running(4))
        self.adder.preempt_list.append(object())
        self.assertFalse(
            hicache_load_back_overlap.defer_admission_behind_load_back(
                self.original, self.adder, _req(MIN_TOKENS)
            )
        )
        self.assertEqual(self.cache.loads, [])

    def test_no_running_decode_loads_with_its_prefill(self):
        self.assertFalse(self._defer(_req(MIN_TOKENS), running=0))
        self.assertEqual(self.cache.loads, [])

    def test_load_queued_by_an_earlier_candidate_is_left_to_its_batch(self):
        self.cache.cache_controller.load_queue.append(object())
        self.assertFalse(self._defer(_req(MIN_TOKENS)))
        self.assertEqual(self.cache.loads, [])

    def test_unloadable_prefix_is_left_to_admission(self):
        cache = _FakeCache(loadable=False)
        self.assertFalse(self._defer(_req(MIN_TOKENS), cache=cache))
        self.assertEqual(cache.cache_controller.slice_pages, [])
        self.assertIsNone(
            getattr(cache, hicache_load_back_overlap._IN_FLIGHT_ATTR, None)
        )

    def test_disabled_by_a_nonpositive_threshold(self):
        with envs.SGLANG_TPU_HICACHE_OVERLAP_LOAD_BACK_MIN_TOKENS.override(0):
            self.assertFalse(self._defer(_req(MIN_TOKENS)))
        self.assertEqual(self.cache.loads, [])

    def test_pipeline_or_disaggregated_servers_keep_their_path(self):
        with mock.patch(
            "sglang.srt.runtime_context.get_disagg",
            return_value=SimpleNamespace(disaggregation_mode="prefill"),
        ):
            self.assertFalse(self._defer(_req(MIN_TOKENS)))
        with mock.patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(pp_size=2),
        ):
            self.assertFalse(self._defer(_req(MIN_TOKENS)))
        self.assertEqual(self.cache.loads, [])

    def test_other_caches_are_untouched(self):
        cache = SimpleNamespace(cache_controller=object())
        self.assertFalse(self._defer(_req(MIN_TOKENS), cache=cache))

    def test_original_deferral_wins(self):
        self.original.return_value = True
        self.assertTrue(self._defer(_req(MIN_TOKENS)))
        self.assertEqual(self.cache.loads, [])


if __name__ == "__main__":
    unittest.main()
