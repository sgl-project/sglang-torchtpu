import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import hicache_async_ready_counts as mod

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Work:
    def __init__(self):
        self.waited = False

    def wait(self):
        self.waited = True


class _Cache:
    pass


def _cache(*, acks):
    cc = SimpleNamespace(
        ack_write_queue=[object() for _ in range(acks)],
        ack_load_queue=[object() for _ in range(acks)],
    )
    cache = _Cache()
    cache.cache_controller = cc
    cache.enable_storage = False
    cache.host_memory_mode = "cache"
    cache.tp_world_size = 8
    cache.pp_size = 1
    cache.attn_cp_group = None
    cache.attn_tp_group = None
    cache.tp_group = object()
    cache.tree_core = SimpleNamespace(write_back_duplicate_reclaim_digest=7)
    cache._count_ready_acks = len
    return cache


class TestDeferredReadyCounts(CustomTestCase):
    def test_a_step_returns_the_counts_reduced_one_step_earlier(self):
        """The reduce is issued async and consumed next step; nothing blocks the step
        that issues it."""
        works = []

        def all_reduce(tensor, op, group, async_op):
            works.append(_Work())
            return works[-1]

        cache = _cache(acks=3)
        with patch.object(torch.distributed, "all_reduce", all_reduce):
            first = mod.deferred_ready_counts(cache, cache.tp_group)
            self.assertEqual(first, (0, 0, (), ()))
            self.assertFalse(works[0].waited)
            second = mod.deferred_ready_counts(cache, cache.tp_group)
        self.assertTrue(works[0].waited)
        self.assertEqual(second, (3, 3, (), ()))
        # The second send carries only what remains after the drained counts.
        self.assertEqual(works and mod._pending[cache][1].tolist()[:2], [0, 0])

    def test_a_blocking_drain_leaves_only_the_counted_acks_it_kept(self):
        def all_reduce(tensor, op, group, async_op):
            return _Work()

        cache = _cache(acks=3)
        cc = cache.cache_controller
        with patch.object(torch.distributed, "all_reduce", all_reduce):
            mod.deferred_ready_counts(cache, cache.tp_group)
            # The drain finishes the first two write acks and every load ack,
            # and a load ack arrives that the reduce never counted.
            del cc.ack_write_queue[:2]
            cc.ack_load_queue[:] = [object()]
            second = mod.deferred_ready_counts(cache, cache.tp_group)
        self.assertEqual(second[:2], (1, 0))

    def test_a_partial_drain_pops_the_same_acks_on_every_rank(self):
        """Two ranks with a MIN reduce: a drain keeps ack A and finishes B and C,
        and ack D is done on rank 0 only when last step's result is spent."""

        class _Ack:
            def __init__(self):
                self.done = [False, False]

        rounds = []

        class _MinWork:
            def __init__(self, tensors):
                self.tensors = tensors

            def wait(self):
                low = torch.stack(self.tensors).min(dim=0).values
                for tensor in self.tensors:
                    tensor.copy_(low)

        def all_reduce(tensor, op, group, async_op):
            if not rounds or len(rounds[-1]) == 2:
                rounds.append([])
            rounds[-1].append(tensor)
            return _MinWork(rounds[-1])

        a, b, c, d = (_Ack() for _ in range(4))
        ranks = []
        for rank in range(2):
            cache = _cache(acks=0)
            cache.cache_controller.ack_write_queue = [a, b, c]
            cache._count_ready_acks = lambda q, r=rank: next(
                (i for i, ack in enumerate(q) if not ack.done[r]), len(q)
            )
            ranks.append(cache)
        for ack in (a, b, c):
            ack.done = [True, True]

        def step():
            pops = [
                mod.deferred_ready_counts(cache, cache.tp_group)[0] for cache in ranks
            ]
            for cache, n in zip(ranks, pops):
                del cache.cache_controller.ack_write_queue[:n]
            return pops

        with patch.object(torch.distributed, "all_reduce", all_reduce):
            self.assertEqual(step(), [0, 0])  # A, B and C counted on both ranks
            for cache in ranks:
                cache.cache_controller.ack_write_queue[:] = [a, d]
            d.done = [True, False]
            self.assertEqual(step(), [1, 1])  # A only: nobody counted D yet
            d.done = [True, True]
            self.assertEqual(step(), [0, 0])
            self.assertEqual(step(), [1, 1])  # D, once both ranks counted it
        for cache in ranks:
            self.assertEqual(cache.cache_controller.ack_write_queue, [])

    def test_install_keeps_single_rank_pp_and_storage_on_the_synchronous_path(self):
        calls = []

        class Cache:
            def _sync_hicache_ready_counts(self):
                calls.append("orig")
                return (0, 0, (), ())

            def reset(self):
                calls.append("reset")

        mod.install(Cache)
        mod.install(Cache)  # idempotent
        c = Cache()
        c.cache_controller, c.pp_size, c.tp_world_size = object(), 1, 1
        c.enable_storage = False
        c._sync_hicache_ready_counts()
        c.pp_size, c.tp_world_size = 2, 8
        c._sync_hicache_ready_counts()
        c.reset()
        self.assertEqual(calls, ["orig", "orig", "reset"])

    def test_only_one_wide_attention_group_reduces_asynchronously(self):
        cp, tp = object(), object()
        cache = _cache(acks=0)
        sizes = {}
        with patch.object(
            torch.distributed, "get_world_size", lambda group: sizes[group]
        ):
            cache.attn_cp_group, cache.attn_tp_group = cp, tp
            sizes.update({cp: 1, tp: 4})
            self.assertIs(mod._reduce_group(cache), tp)
            sizes.update({cp: 2, tp: 4})
            self.assertIsNone(mod._reduce_group(cache))
            cache.attn_cp_group = cache.attn_tp_group = None
            self.assertIs(mod._reduce_group(cache), cache.tp_group)

    def test_a_storage_attach_settles_the_reduce_in_flight(self):
        works = []

        def all_reduce(tensor, op, group, async_op):
            works.append(_Work())
            return works[-1]

        class Cache(_Cache):
            def _sync_hicache_ready_counts(self):
                return (0, 0, (), ())

            def reset(self):
                pass

        mod.install(Cache)
        c = Cache()
        c.__dict__.update(_cache(acks=2).__dict__)
        with patch.object(torch.distributed, "all_reduce", all_reduce):
            c._sync_hicache_ready_counts()
            self.assertIn(c, mod._pending)
            c.enable_storage = True
            c._sync_hicache_ready_counts()
        self.assertTrue(works[0].waited)
        self.assertNotIn(c, mod._pending)

    def test_quiet_sync_every_disabled_by_default_and_for_one(self):
        for raw in (None, "0", "1"):
            with self.subTest(raw=raw):
                calls = 0

                def all_reduce(tensor, op, group, async_op):
                    nonlocal calls
                    calls += 1
                    return _Work()

                cache = _cache(acks=0)
                env = {} if raw is None else {"SGLANG_HICACHE_QUIET_SYNC_EVERY": raw}
                with (
                    patch.dict(os.environ, env, clear=False),
                    patch.object(torch.distributed, "all_reduce", all_reduce),
                ):
                    if raw is None:
                        os.environ.pop("SGLANG_HICACHE_QUIET_SYNC_EVERY", None)
                    for _ in range(5):
                        mod.deferred_ready_counts(cache, cache.tp_group)
                self.assertEqual(calls, 5)

    def test_quiet_sync_every_backs_off_and_wakes_on_ack_or_load_queue(self):
        """Bug regression: with SGLANG_HICACHE_QUIET_SYNC_EVERY=4, quiet (0, 0)
        reduces skip 3 steps before polling again, wake immediately on a ready
        ack or non-empty ack_load_queue, and keep every rank in lockstep."""
        calls = 0

        def all_reduce(tensor, op, group, async_op):
            nonlocal calls
            calls += 1
            return _Work()

        cache = _cache(acks=0)
        with (
            patch.dict(os.environ, {"SGLANG_HICACHE_QUIET_SYNC_EVERY": "4"}),
            patch.object(torch.distributed, "all_reduce", all_reduce),
        ):
            # Step 0: initial launch.
            self.assertEqual(
                mod.deferred_ready_counts(cache, cache.tp_group)[:2], (0, 0)
            )
            self.assertEqual(calls, 1)
            # Steps 1..3: step 1 sees (0, 0) and enters quiet mode; steps 1..3 skip launch.
            for _ in range(3):
                self.assertEqual(
                    mod.deferred_ready_counts(cache, cache.tp_group)[:2], (0, 0)
                )
                self.assertEqual(calls, 1)
            # Step 4: quiet period elapsed -> launches poll.
            self.assertEqual(
                mod.deferred_ready_counts(cache, cache.tp_group)[:2], (0, 0)
            )
            self.assertEqual(calls, 2)
            # Step 5: sees (0, 0) -> enters quiet again (skip 1 of 3).
            self.assertEqual(
                mod.deferred_ready_counts(cache, cache.tp_group)[:2], (0, 0)
            )
            self.assertEqual(calls, 2)
            # Step 6: load-back enqueued -> wakes immediately despite quiet state.
            cache.cache_controller.ack_load_queue.append(object())
            self.assertEqual(
                mod.deferred_ready_counts(cache, cache.tp_group)[:2], (0, 0)
            )
            self.assertEqual(calls, 3)
            # Step 7: load ack consumed -> busy, launches immediately again.
            res = mod.deferred_ready_counts(cache, cache.tp_group)
            self.assertEqual(res[:2], (0, 1))
            del cache.cache_controller.ack_load_queue[: res[1]]
            self.assertEqual(calls, 4)

    def test_quiet_sync_every_eight_ranks_lockstep_staggered_acks(self):
        """Eight ranks with staggered write-ack readiness must launch all_reduce
        on the exact same steps, lose zero acks, and pop within bounded delay."""
        num_ranks = 8
        every = 4

        class _Ack:
            def __init__(self, ready_step_by_rank):
                self.ready_step_by_rank = ready_step_by_rank

        rounds = []

        class _MinWork:
            def __init__(self, tensors):
                self.tensors = tensors

            def wait(self):
                assert len(self.tensors) == num_ranks, len(self.tensors)
                low = torch.stack(self.tensors).min(dim=0).values
                for tensor in self.tensors:
                    tensor.copy_(low)

        launched_per_rank = [0] * num_ranks

        def make_all_reduce(rank):
            def all_reduce(tensor, op, group, async_op):
                launched_per_rank[rank] += 1
                if not rounds or len(rounds[-1]) == num_ranks:
                    rounds.append([])
                rounds[-1].append(tensor)
                return _MinWork(rounds[-1])

            return all_reduce

        step_idx = 0
        ranks = []
        for r in range(num_ranks):
            c = _cache(acks=0)
            c._count_ready_acks = lambda q, r=r: next(
                (i for i, ack in enumerate(q) if step_idx < ack.ready_step_by_rank[r]),
                len(q),
            )
            ranks.append(c)

        # Enqueue an ack whose readiness is staggered across ranks during quiet period.
        ack1 = _Ack([2, 2, 3, 3, 4, 4, 5, 6])
        ack2 = _Ack([10] * num_ranks)
        for c in ranks:
            c.cache_controller.ack_write_queue = [ack1, ack2]

        popped_steps = []
        with patch.dict(os.environ, {"SGLANG_HICACHE_QUIET_SYNC_EVERY": str(every)}):
            for step_idx in range(16):
                pops = []
                before = list(launched_per_rank)
                for r, c in enumerate(ranks):
                    with patch.object(
                        torch.distributed, "all_reduce", make_all_reduce(r)
                    ):
                        n = mod.deferred_ready_counts(c, c.tp_group)[0]
                    pops.append(n)
                # Every rank must agree on both pops and whether it launched a reduce.
                self.assertEqual(len(set(pops)), 1, f"step {step_idx}: pops={pops}")
                deltas = [a - b for a, b in zip(launched_per_rank, before)]
                self.assertEqual(
                    len(set(deltas)), 1, f"step {step_idx}: launch deltas={deltas}"
                )
                if pops[0] > 0:
                    popped_steps.append((step_idx, pops[0]))
                    for c, n in zip(ranks, pops):
                        del c.cache_controller.ack_write_queue[:n]

        for c in ranks:
            self.assertEqual(c.cache_controller.ack_write_queue, [])
        # Both acks popped, and far fewer than 16 all_reduces were issued.
        self.assertEqual(sum(n for _, n in popped_steps), 2)
        # ack1 becomes ready on all ranks at step 6; must pop within every + 1 steps.
        self.assertLessEqual(popped_steps[0][0] - 6, every + 1)
        self.assertLess(launched_per_rank[0], 10)

    def test_drain_pending_and_reset_clear_quiet_state(self):
        calls = 0

        def all_reduce(tensor, op, group, async_op):
            nonlocal calls
            calls += 1
            return _Work()

        class Cache(_Cache):
            def _sync_hicache_ready_counts(self):
                return (0, 0, (), ())

            def reset(self):
                pass

        mod.install(Cache)
        c = Cache()
        c.__dict__.update(_cache(acks=0).__dict__)
        with (
            patch.dict(os.environ, {"SGLANG_HICACHE_QUIET_SYNC_EVERY": "4"}),
            patch.object(torch.distributed, "all_reduce", all_reduce),
        ):
            c._sync_hicache_ready_counts()  # launch 1
            c._sync_hicache_ready_counts()  # wait -> quiet, skip 1
            self.assertIn(c, mod._quiet_state)
            self.assertEqual(calls, 1)
            c.reset()
            self.assertNotIn(c, mod._quiet_state)
            self.assertNotIn(c, mod._pending)
            # After reset, next call launches immediately (not skipped).
            c._sync_hicache_ready_counts()
            self.assertEqual(calls, 2)

    def test_quiet_sync_every_disabled_in_buffer_only_mode(self):
        """buffer_only staging is freed per ack, so quiet back-off must stay off."""
        calls = 0

        def all_reduce(tensor, op, group, async_op):
            nonlocal calls
            calls += 1
            return _Work()

        cache = _cache(acks=0)
        cache.host_memory_mode = "buffer_only"
        with (
            patch.dict(os.environ, {"SGLANG_HICACHE_QUIET_SYNC_EVERY": "4"}),
            patch.object(torch.distributed, "all_reduce", all_reduce),
        ):
            for _ in range(5):
                mod.deferred_ready_counts(cache, cache.tp_group)
        self.assertEqual(calls, 5)

    def test_quiet_sync_every_negative_raises(self):
        cache = _cache(acks=0)
        with patch.dict(os.environ, {"SGLANG_HICACHE_QUIET_SYNC_EVERY": "-1"}):
            with self.assertRaises(ValueError):
                mod.deferred_ready_counts(cache, cache.tp_group)


if __name__ == "__main__":
    unittest.main()
