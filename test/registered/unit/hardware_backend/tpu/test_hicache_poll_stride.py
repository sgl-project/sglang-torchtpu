"""The stride gate on the per-step HiCache poll (sglang_tpu/hicache_poll_stride.py).

The properties a serving run depends on:
- the gate is off by default, and off for any cache it does not model;
- a gated step issues no collective but still submits queued backups;
- every ack is retired, in the same order, with the same finish counts as the
  ungated path: the stride only delays retirement, bounded by the stride, and a
  poll that agrees work is outstanding restores per-step polling;
- the ranks never split: the decision is read from the step counter and from the
  reduce's agreed busy lane, never from a rank's own queues.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import hicache_async_ready_counts as ready_counts
from sglang_tpu import hicache_poll_stride as mod

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Work:
    def wait(self):
        return None


class _Cache:
    """A cache whose poll is the real one down to the ready-count reduce.

    ``acks`` is the per-rank list of queued acks; an ack is 'ready' once the
    step it was submitted at plus its latency has passed. ``retired`` records
    what each step's poll retired, which is what the test compares.
    """

    def __init__(self, rank, stride):
        self.rank = rank
        self.stride = stride
        self.linker = None
        self.buffer_pipeline = None
        self.enable_storage = False
        self.pp_size = 1
        self.tp_world_size = 8
        self.attn_cp_group = None
        self.attn_tp_group = None
        self.tp_group = object()
        self.tree_core = SimpleNamespace(write_back_duplicate_reclaim_digest=0)
        zero = SimpleNamespace(qsize=lambda: 0)
        self.cache_controller = SimpleNamespace(
            ack_write_queue=[],
            ack_load_queue=[],
            extra_host_mem_release_queues={},
            # Only read when enable_storage is set, which makes a cache
            # ineligible; present so that case runs its ungated poll.
            prefetch_hit_queue=zero,
            ack_prefetch_queue=zero,
            ack_backup_queue=zero,
            host_mem_release_queue=zero,
        )
        self.step = 0
        self.retired = []
        self.flushes = 0
        self.polls = 0

    # --- what the real cache does, reduced to what the gate touches ---
    def _count_ready_acks(self, queue):
        ready = 0
        for ack in queue:
            if ack[1] > self.step:
                break
            ready += 1
        return ready

    def transfers_in_flight(self):
        cc = self.cache_controller
        return bool(cc.ack_write_queue or cc.ack_load_queue)

    def flush_pending_backups(self):
        self.flushes += 1

    def _bound_async_work(self):
        return None

    def writing_check(self, finish_count=None):
        for _ in range(finish_count):
            self.retired.append(("w", self.step, self.cache_controller.ack_write_queue.pop(0)[0]))

    def loading_check(self, finish_count=None):
        for _ in range(finish_count):
            self.retired.append(("l", self.step, self.cache_controller.ack_load_queue.pop(0)[0]))

    def check_hicache_events(self):
        """The real body, with the parts this cache does not have left out."""
        self.polls += 1
        self._bound_async_work()
        self.flush_pending_backups()
        w, l, _, _ = self._sync_hicache_ready_counts()
        self.writing_check(finish_count=w)
        self.loading_check(finish_count=l)

    def reset(self):
        return None

    def submit(self, kind, ack_id, latency):
        queue = (
            self.cache_controller.ack_write_queue
            if kind == "w"
            else self.cache_controller.ack_load_queue
        )
        queue.append((ack_id, self.step + latency))


def _install(stride):
    """A fresh gated class per test: install() rebinds the class's methods.

    The ready-count reduce is the deferred one the serving path installs, tagged
    as it is there, so the gate sees the busy lane it reads.
    """

    def _sync(self):
        return ready_counts.deferred_ready_counts(self)

    _sync._tpu_async_ready_counts = True
    cls = type("Cache", (_Cache,), {"_sync_hicache_ready_counts": _sync})
    mod.install(cls)
    return cls


class _FakeDist:
    """gloo stand-in: the ranks' tensors MIN-reduce once all of them arrive.

    A rank that enters a reduce the others skip would wait forever here too: the
    reduce only completes when every rank has handed in a tensor for that round,
    and a mismatch raises instead of hanging the test.
    """

    def __init__(self, world):
        self.world = world
        self.rounds = []

    def all_reduce(self, tensor, op, group, async_op=False):
        assert op is torch.distributed.ReduceOp.MIN
        for entry in self.rounds:
            if len(entry) < self.world:
                entry.append(tensor)
                break
        else:
            self.rounds.append([tensor])
        return _Work()

    def settle(self, step):
        """Complete every round every rank has joined; a partial round means the
        ranks split."""
        for entry in self.rounds:
            if len(entry) != self.world:
                raise AssertionError(
                    f"ranks split at step {step}: {len(entry)} of {self.world} "
                    "entered the ready-count reduce"
                )
            mins = [min(col) for col in zip(*[t.tolist() for t in entry])]
            for t in entry:
                t.copy_(torch.tensor(mins, dtype=torch.int64))
        self.rounds.clear()


def _run(stride, schedule, steps=40, world=8, mutate=(None, None)):
    """Run ``world`` ranks for ``steps`` steps; ``schedule[step]`` is a list of
    (rank, kind, ack_id, latency) submissions. Returns the caches."""
    cls = _install(stride)
    caches = [cls(r, stride) for r in range(world)]
    if mutate[0] is not None:
        for cache in caches:  # every rank alike: an ineligible deployment
            setattr(cache, mutate[0], mutate[1])
    dist = _FakeDist(world)
    from sglang_tpu.envs import envs as tpu_envs

    with (
        patch.object(torch.distributed, "all_reduce", dist.all_reduce),
        patch.object(
            tpu_envs.SGLANG_TPU_DSV41_HICACHE_POLL_STRIDE, "get", lambda: stride
        ),
    ):
        for step in range(steps):
            for rank, kind, ack_id, latency in schedule.get(step, []):
                caches[rank].step = step
                caches[rank].submit(kind, ack_id, latency)
            for cache in caches:
                cache.step = step
                cache.check_hicache_events()
            dist.settle(step)
        for cache in caches:
            ready_counts.drain_pending(cache)
    return caches


# Every rank backs up the same nodes (attention DP 1: the ranks write alike),
# with a few acks that take several steps to land.
_SCHEDULE = {
    2: [(r, "w", 10, 3) for r in range(8)],
    3: [(r, "w", 11, 1) for r in range(8)],
    9: [(r, "l", 20, 2) for r in range(8)],
    20: [(r, "w", 12, 6) for r in range(8)],
    21: [(r, "l", 21, 1) for r in range(8)],
}


class TestPollStride(CustomTestCase):
    def test_off_by_default(self):
        from sglang_tpu.envs import envs as tpu_envs

        self.assertEqual(tpu_envs.SGLANG_TPU_DSV41_HICACHE_POLL_STRIDE.get(), 1)

    def test_a_cache_the_gate_does_not_model_keeps_every_step(self):
        for attr, value in (
            (None, None),  # eligible: the gate engages
            ("linker", object()),
            ("buffer_pipeline", object()),
            ("enable_storage", True),
            ("pp_size", 2),
            ("tp_world_size", 1),
        ):
            with self.subTest(attr=attr):
                caches = _run(4, {}, steps=8, mutate=(attr, value))
                polls = caches[0].polls
                if attr is None:
                    self.assertLess(polls, 8)
                else:
                    self.assertEqual(polls, 8, attr)

    def test_the_same_acks_are_retired_in_the_same_order(self):
        """Against stride 1 (today's path): same acks, same order, same rank by
        rank, and never retired before they are finished."""
        base = _run(1, _SCHEDULE)
        for stride in (2, 4, 8):
            with self.subTest(stride=stride):
                gated = _run(stride, _SCHEDULE)
                for b, g in zip(base, gated):
                    self.assertEqual(
                        [x[0::2] for x in b.retired],
                        [x[0::2] for x in g.retired],
                        "retired acks differ",
                    )
                    self.assertEqual([], b.cache_controller.ack_write_queue)
                    self.assertEqual([], g.cache_controller.ack_write_queue)
                    self.assertEqual([], g.cache_controller.ack_load_queue)

    def test_an_ack_is_never_retired_before_it_is_finished(self):
        for stride in (1, 4):
            caches = _run(stride, _SCHEDULE)
            for cache in caches:
                for _, retired_at, ack_id in cache.retired:
                    submitted = next(
                        s for s, subs in _SCHEDULE.items() if subs[0][2] == ack_id
                    )
                    latency = next(
                        sub[3] for subs in _SCHEDULE.values() for sub in subs
                        if sub[2] == ack_id
                    )
                    self.assertGreaterEqual(retired_at, submitted + latency)

    def test_retirement_is_delayed_by_at_most_the_stride_plus_the_deferred_step(self):
        base = _run(1, _SCHEDULE)
        for stride in (2, 4, 8):
            gated = _run(stride, _SCHEDULE)
            for b, g in zip(base, gated):
                for (_, t_base, ack), (_, t_gated, ack2) in zip(b.retired, g.retired):
                    self.assertEqual(ack, ack2)
                    # stride steps to come due, plus the deferred reduce's step.
                    self.assertLessEqual(t_gated - t_base, stride + 1, f"ack {ack}")

    def test_a_gated_step_issues_no_collective_but_still_submits_backups(self):
        caches = _run(4, {}, steps=40)
        cache = caches[0]
        # 40 steps, no transfer ever outstanding: only every 4th step polls,
        # plus the first two (nothing reduced yet, so the busy lane reads busy,
        # and the reduce that says 'idle' is consumed one step later).
        self.assertLessEqual(cache.polls, 40 // 4 + 2)
        self.assertGreater(cache.polls, 0)
        self.assertEqual(cache.flushes, 40)  # every step submits

    def test_work_in_flight_restores_polling_every_step(self):
        """Steps 20-26 hold a 6-step write ack: once a poll agrees it is
        outstanding, every step polls until it retires."""
        caches = _run(4, _SCHEDULE, steps=40)
        cache = caches[0]
        self.assertGreater(cache.polls, 40 // 4 + 1)

    def test_the_ranks_never_split_when_their_queues_diverge(self):
        """The documented divergence (a rank whose backup did not queue): the
        gate must still take every rank into the same collectives. _FakeDist
        raises if one rank enters a reduce another skipped."""
        schedule = {
            2: [(r, "w", 10, 3) for r in range(8)],  # all ranks
            5: [(0, "w", 11, 4), (3, "l", 20, 2)],  # ranks 0 and 3 only
            12: [(7, "w", 12, 1)],  # rank 7 only
        }
        for stride in (1, 2, 4, 8):
            with self.subTest(stride=stride):
                caches = _run(stride, schedule, steps=40)  # raises if they split
                # Only the ack every rank has is retired, on every rank: the
                # finish count is a MIN over the ranks, as without the gate. The
                # rank-local acks stay queued, so every rank reads the busy lane
                # as set and keeps polling -- which is why they stay together.
                for cache in caches:
                    self.assertEqual([x[2] for x in cache.retired], [10])
                self.assertEqual(
                    [a[0] for a in caches[0].cache_controller.ack_write_queue], [11]
                )

    def test_audit_fix3_immediate_poll_after_submission_and_evict_shortfall_drain(self):
        """Regression test for Audit Fix 3:
        1) With HICACHE_POLL_STRIDE=8 and agreed_busy==False after idle steps,
           a rank-agreed backup (_record_write_through_pending) or load-back
           (load_back) submitted on step k (k % 8 != 0) triggers a poll on
           step k+1 and retires ready acks within 2 steps (NOT 2*stride-1 = 15!).
        2) Under HBM pressure, evict() shortfall synchronously drains completed
           deferred transfers, releases their lock_refs, and satisfies eviction."""
        import dataclasses

        @dataclasses.dataclass
        class _EvictParams:
            num_tokens: int

        @dataclasses.dataclass
        class _EvictResult:
            num_tokens_evicted: int = 0

            def add(self, other):
                self.num_tokens_evicted += other.num_tokens_evicted

        class _SubmissionAndEvictCache(_Cache):
            def __init__(self, rank, stride):
                super().__init__(rank, stride)
                self.locked_tokens = 0
                self.evictable_tokens = 0

            def _record_write_through_pending(self, ack_id, latency):
                self.submit("w", ack_id, latency)
                self.locked_tokens += 64

            def load_back(self, ack_id, latency):
                self.submit("l", ack_id, latency)
                self.locked_tokens += 64
                return True

            def writing_check(self, finish_count=None):
                for _ in range(finish_count):
                    super().writing_check(finish_count=1)
                    if self.locked_tokens >= 64:
                        self.locked_tokens -= 64
                        self.evictable_tokens += 64

            def loading_check(self, finish_count=None):
                for _ in range(finish_count):
                    super().loading_check(finish_count=1)
                    if self.locked_tokens >= 64:
                        self.locked_tokens -= 64
                        self.evictable_tokens += 64

            def evict(self, params):
                take = min(params.num_tokens, self.evictable_tokens)
                self.evictable_tokens -= take
                return _EvictResult(num_tokens_evicted=take)

        def _sync(self):
            return ready_counts.deferred_ready_counts(self)

        _sync._tpu_async_ready_counts = True
        cls = type(
            "SubEvictCache",
            (_SubmissionAndEvictCache,),
            {"_sync_hicache_ready_counts": _sync},
        )
        mod.install(cls)

        stride = 8
        world = 8
        caches = [cls(r, stride) for r in range(world)]
        dist = _FakeDist(world)
        from sglang_tpu.envs import envs as tpu_envs

        with (
            patch.object(torch.distributed, "all_reduce", dist.all_reduce),
            patch.object(
                tpu_envs.SGLANG_TPU_DSV41_HICACHE_POLL_STRIDE, "get", lambda: stride
            ),
        ):
            # Steps 0..8 idle -> agreed_busy becomes False on every rank.
            for step in range(9):
                for c in caches:
                    c.step = step
                    c.check_hicache_events()
                dist.settle(step)
            for c in caches:
                self.assertFalse(ready_counts.agreed_busy(c))

            # Part 1a: Backup submitted on step 9 (9 % 8 != 0), finishes immediately (latency=0).
            polls_before = caches[0].polls
            for c in caches:
                c.step = 9
                c._record_write_through_pending(ack_id=101, latency=0)
                c.check_hicache_events()
            dist.settle(9)
            # Step 9 polled immediately (launched fresh reduce with ready=1).
            self.assertEqual(caches[0].polls, polls_before + 1)
            # Step 10 polls immediately again (consumes step 9's reduce -> retires ack 101!).
            for c in caches:
                c.step = 10
                c.check_hicache_events()
            dist.settle(10)
            for c in caches:
                self.assertEqual([x[2] for x in c.retired], [101])
                self.assertEqual(c.retired[0][1], 10)  # Retired within 1-2 steps, not 15!

            # Run idle through step 16 so agreed_busy is False again.
            for step in range(11, 17):
                for c in caches:
                    c.step = step
                    c.check_hicache_events()
                dist.settle(step)
            for c in caches:
                self.assertFalse(ready_counts.agreed_busy(c))

            # Part 1b: Load-back submitted on step 17 (17 % 8 != 0, latency=1).
            for c in caches:
                c.step = 17
                self.assertTrue(c.load_back(ack_id=202, latency=1))
                c.check_hicache_events()
            dist.settle(17)
            for step in (18, 19):
                for c in caches:
                    c.step = step
                    c.check_hicache_events()
                dist.settle(step)
            for c in caches:
                self.assertEqual([x[2] for x in c.retired], [101, 202])
                # Ready at step 18, retired by step 19 (not delayed to step 32!).
                self.assertLessEqual(c.retired[1][1], 19)

            # Part 2: Evict shortfall synchronously drains ready acks & releases lock_refs!
            for c in caches:
                c.evictable_tokens = 0
                c.locked_tokens = 0
                c.step = 20
                # Submit a backup that completes on step 20, BEFORE check_hicache_events runs.
                c._record_write_through_pending(ack_id=303, latency=0)
            # Without waiting for check_hicache_events, evict(64) hits shortfall and must
            # synchronously drain ready acks (in rank consensus) to free the 64 locked tokens!
            # Use a synchronous FakeDist for the 2-call drain inside evict().
            def _sync_all_reduce(tensor, op, group, async_op=False):
                return _Work()

            with patch.object(torch.distributed, "all_reduce", _sync_all_reduce):
                evict_res = caches[0].evict(_EvictParams(num_tokens=64))
            self.assertEqual(evict_res.num_tokens_evicted, 64)
            self.assertEqual(caches[0].locked_tokens, 0)
            self.assertEqual(caches[0].retired[-1][2], 303)

            for c in caches:
                ready_counts.drain_pending(c)


if __name__ == "__main__":
    unittest.main()
