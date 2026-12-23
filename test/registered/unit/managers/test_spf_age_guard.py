"""CPU checks of the shortest-prefill-first age promotion (SGLANG_TPU_SPF_AGE_GUARD_S):
the promotion rule, the pass-through cases, and a starvation fixture on a real
SchedulePolicy with aging 0 where a long prompt is never first without the guard."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import CacheAwarePolicy, SchedulePolicy
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import spf_age_guard as guard
from sglang_tpu.envs import envs

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _stub(rid, entered):
    return SimpleNamespace(
        rid=rid, time_stats=SimpleNamespace(wait_queue_entry_time=entered)
    )


class TestPromoteAged(CustomTestCase):
    def test_none_aged_keeps_the_order(self):
        order = [_stub("a", 90.0), _stub("b", 50.0)]
        got, n, longest, _ = guard.promote_aged(order, now=100.0, guard=240.0)
        self.assertEqual([r.rid for r in got], ["a", "b"])
        self.assertEqual((n, longest), (0, 50.0))

    def test_aged_move_to_the_front_oldest_first(self):
        order = [
            _stub("s1", 290.0),
            _stub("young_old", 40.0),
            _stub("s2", 295.0),
            _stub("oldest", 10.0),
        ]
        got, n, _, _ = guard.promote_aged(order, now=300.0, guard=240.0)
        self.assertEqual([r.rid for r in got], ["oldest", "young_old", "s1", "s2"])
        self.assertEqual(n, 2)

    def test_no_entry_time_is_never_aged(self):
        got, n, _, _ = guard.promote_aged(
            [_stub("x", 0.0), _stub("y", 1.0)], now=1e6, guard=240.0
        )
        self.assertEqual([r.rid for r in got], ["y", "x"])
        self.assertEqual(n, 1)

    def test_big_prompt_promoted_at_its_own_deadline(self):
        sizes = {"giant": 400_000, "mid": 100_000, "short": 2_000}
        order = [_stub("short", 290.0), _stub("mid", 150.0), _stub("giant", 170.0)]
        kw = dict(
            now=300.0, guard=200.0, big_tokens=150_000, work=lambda r: sizes[r.rid]
        )
        # giant waited 130 s >= 120: promoted; mid waited 150 s but is below the size.
        got, n, _, big = guard.promote_aged(order, big_guard=120.0, **kw)
        self.assertEqual([r.rid for r in got], ["giant", "short", "mid"])
        self.assertEqual((n, big), (1, ["giant"]))
        # big deadline off: nobody has waited 200 s.
        got, n, _, big = guard.promote_aged(order, big_guard=0.0, **kw)
        self.assertEqual([r.rid for r in got], ["short", "mid", "giant"])
        self.assertEqual((n, big), (0, []))

    def test_big_never_overtakes_an_older_aged_request(self):
        sizes = {"old_mid": 50_000, "giant": 300_000}
        order = [_stub("giant", 150.0), _stub("old_mid", 80.0)]
        got, n, _, big = guard.promote_aged(
            order,
            now=300.0,
            guard=200.0,
            big_guard=120.0,
            big_tokens=150_000,
            work=lambda r: sizes[r.rid],
        )
        self.assertEqual([r.rid for r in got], ["old_mid", "giant"])
        self.assertEqual((n, big), (2, ["giant"]))  # old_mid by the general deadline


class TestBigRequestCounter(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        guard._Stats.reset()
        self.addCleanup(guard._Stats.reset)

    def test_a_request_counts_once_across_repeat_eligibility(self):
        """Its uncached size drops below the threshold (cache growth) and comes
        back (eviction): still one distinct big request."""
        size = {"g": 300_000}
        policy = SimpleNamespace(
            policy=CacheAwarePolicy.SHORTEST_PREFILL_FIRST,
            _shortest_prefill_work=lambda r: size[r.rid],
        )
        order = [_stub("g", 1.0)]
        with (
            envs.SGLANG_TPU_SPF_AGE_GUARD_S.override(200.0),
            envs.SGLANG_TPU_SPF_AGE_GUARD_BIG_S.override(120.0),
        ):
            for now, work in ((130.0, 300_000), (140.0, 100_000), (150.0, 300_000)):
                size["g"] = work
                with patch.object(guard.time, "perf_counter", return_value=now):
                    guard.guard_priority(lambda p, q, *a, **k: list(q), policy, order)
            # Past the general deadline it is promoted by that rule, not the big one.
            promoted = guard._Stats.promoted
            with patch.object(guard.time, "perf_counter", return_value=210.0):
                guard.guard_priority(lambda p, q, *a, **k: list(q), policy, order)
        self.assertEqual(guard._Stats.promoted, promoted + 1)
        self.assertEqual(guard._Stats.big_promoted, 2)  # request-pass promotions
        self.assertEqual(guard._Stats.big_requests, 1)

    def test_big_off_never_asks_the_size(self):
        def work(_):
            raise AssertionError("work called with BIG_S 0")

        got, n, _, big = guard.promote_aged(
            [_stub("a", 150.0)], now=300.0, guard=200.0, big_tokens=150_000, work=None
        )
        self.assertEqual((n, big), (0, []))
        policy = SimpleNamespace(
            policy=CacheAwarePolicy.SHORTEST_PREFILL_FIRST, _shortest_prefill_work=work
        )
        with envs.SGLANG_TPU_SPF_AGE_GUARD_S.override(200.0):
            with patch.object(guard.time, "perf_counter", return_value=300.0):
                guard.guard_priority(
                    lambda p, q, *a, **k: list(q), policy, [_stub("a", 150.0)]
                )

    def test_big_needs_the_general_guard(self):
        policy = SimpleNamespace(
            policy=CacheAwarePolicy.SHORTEST_PREFILL_FIRST,
            _shortest_prefill_work=lambda r: 400_000,
        )
        order = [_stub("young", 290.0), _stub("giant", 150.0)]
        with envs.SGLANG_TPU_SPF_AGE_GUARD_BIG_S.override(120.0):
            with patch.object(guard.time, "perf_counter", return_value=300.0):
                got = guard.guard_priority(lambda p, q, *a, **k: list(q), policy, order)
        self.assertEqual([r.rid for r in got], ["young", "giant"])  # guard 0
        self.assertTrue(guard._big_misconfig_warned)


class TestGuardHook(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        guard._Stats.reset()
        self.addCleanup(guard._Stats.reset)
        self.spf = SimpleNamespace(policy=CacheAwarePolicy.SHORTEST_PREFILL_FIRST)
        self.order = [_stub("young", 290.0), _stub("old", 1.0)]

    def _run(self, policy):
        with patch.object(guard.time, "perf_counter", return_value=300.0):
            return [
                r.rid
                for r in guard.guard_priority(
                    lambda p, q, *a, **k: list(q), policy, self.order
                )
            ]

    def test_pass_through_cases(self):
        self.assertEqual(self._run(self.spf), ["young", "old"])  # guard 0
        with envs.SGLANG_TPU_SPF_AGE_GUARD_S.override(240.0):
            self.assertEqual(
                self._run(SimpleNamespace(policy="fcfs")), ["young", "old"]
            )
            with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
                self.assertEqual(self._run(self.spf), ["young", "old"])
            self.assertEqual(self._run(self.spf), ["old", "young"])
        self.assertEqual(guard._Stats.promoted, 1)

    def test_per_rank_queue_topologies(self):
        def ok(tp, cp, pp):
            par = SimpleNamespace(attn_tp_size=tp, attn_cp_size=cp, pp_size=pp)
            with patch("sglang.srt.runtime_context.get_parallel", return_value=par):
                return guard._per_rank_queue()

        self.assertTrue(ok(1, 1, 1))  # DP attention: one queue per rank
        self.assertFalse(ok(2, 1, 1))
        self.assertFalse(ok(1, 2, 1))
        self.assertFalse(ok(1, 1, 2))  # pipeline stages replicate the queue

    def test_refused_when_ranks_share_a_queue(self):
        with envs.SGLANG_TPU_SPF_AGE_GUARD_S.override(240.0):
            with patch.object(guard, "_per_rank_queue", return_value=False):
                self.assertEqual(self._run(self.spf), ["young", "old"])
        self.assertEqual(guard._Stats.promoted, 0)


class TestStarvationFixture(CustomTestCase):
    """A real SPF SchedulePolicy, aging 0, simulated radix tree: one long prompt
    and a fresh short prompt every 10 s; each pass the front request is admitted.
    Without the guard the long prompt is never first; with a 240 s guard it is
    admitted within 240 s plus one pass."""

    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        guard._Stats.reset()
        self.addCleanup(guard._Stats.reset)
        self._tok = 0

    def _req(self, rid, n, entered):
        tokens = array("q", range(self._tok, self._tok + n))
        self._tok += n + 1
        req = Req(rid, "", tokens, SamplingParams(max_new_tokens=8))
        req.arrival_processed_tokens = 0
        req.time_stats.wait_queue_entry_time = entered
        return req

    def _admitted_at(self, guard_s, horizon=600.0):
        policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(page_size=256),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            shortest_prefill_aging_factor=0.0,
        )
        queue = [self._req("long", 60_000, entered=0.001)]
        t, n = 0.001, 0
        with envs.SGLANG_TPU_SPF_AGE_GUARD_S.override(guard_s):
            while t <= horizon:
                n += 1
                queue.append(self._req(f"s{n}", 2_000, entered=t))
                with patch.object(guard.time, "perf_counter", return_value=t):
                    queue = guard.guard_priority(
                        SchedulePolicy.calc_priority, policy, queue, processed_tokens=0
                    )
                front = queue.pop(0)
                if front.rid == "long":
                    return t
                t += 10.0
        return None

    def test_aged_head_ends_the_hold_back(self):
        """With an aged long request at the head, core's SPF hold-back reserves
        nothing for the shorter ones behind it: the resumed chunk keeps its
        whole budget (without the guard it is shortened for them)."""
        policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(page_size=256),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            shortest_prefill_aging_factor=0.0,
        )
        holder = self._req("holder", 20_000, entered=0.5)
        holder.full_untruncated_fill_ids = holder.origin_input_ids
        holder.prefix_len = 4096
        old = self._req("old", 60_000, entered=0.001)
        short = self._req("short", 512, entered=290.0)

        def limit(guard_s):
            with envs.SGLANG_TPU_SPF_AGE_GUARD_S.override(guard_s):
                with patch.object(guard.time, "perf_counter", return_value=300.0):
                    queue = guard.guard_priority(
                        SchedulePolicy.calc_priority,
                        policy,
                        [old, short],
                        processed_tokens=0,
                    )
            return [r.rid for r in queue], policy.shortest_prefill_chunk_limit(
                holder, queue, 4096, 256, processed_tokens=0
            )

        order, lim = limit(0.0)
        self.assertEqual(order, ["short", "old"])
        self.assertEqual(lim, 4096 - 512)  # held back for the short request
        order, lim = limit(240.0)
        self.assertEqual(order, ["old", "short"])
        self.assertIsNone(lim)  # the aged head ends the reserve scan

    def _turnover(self, gated: bool):
        """One rank, token-level: chunk budget 4096 per 1 s pass, page 256. A
        long chunked request H (530K tokens) runs from t = 0; a giant G (300K)
        waits from t = 0; a 512-token prompt arrives every 5 s; a younger mid
        prompt M (8K) arrives at 115 s. Each pass: core's real SPF hold-back
        (shortest_prefill_chunk_limit) caps H's chunk for the waiting prompts,
        then waiting requests are admitted in queue order into what is left: a
        request that fits runs whole; with no chunked request left the next
        becomes the chunked request; beside an unfinished chunked request a
        misfit ends the pass. A pass where the giant heads shorter waiters beside an
        unfinished H is a head-of-line block.
        Returns (the request that took over from H, its start, blocked passes,
        512-token prompts admitted while H ran)."""
        policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(page_size=256),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            shortest_prefill_aging_factor=0.0,
        )
        budget, page = 4096, 256
        holder = self._req("H", 530_000, entered=0.0001)
        holder.full_untruncated_fill_ids = holder.origin_input_ids
        holder.prefix_len = 0
        sched = SimpleNamespace(
            policy=policy, chunked_req=holder, chunked_prefill_size=budget
        )
        guard.attach_scheduler(lambda s: None, sched)
        queue = [self._req("G", 300_000, entered=0.0005)]
        blocked = shorts_beside = n = 0
        successor = None
        t = 1.0
        with (
            envs.SGLANG_TPU_SPF_AGE_GUARD_S.override(200.0),
            envs.SGLANG_TPU_SPF_AGE_GUARD_BIG_S.override(120.0),
            patch.object(
                guard, "_has_chunked_req", wraps=guard._has_chunked_req
            ) as gate,
        ):
            if not gated:
                gate.side_effect = lambda policy: False
            while t <= 400.0 and successor is None:
                if int(t) % 5 == 0:
                    n += 1
                    queue.append(self._req(f"s{n}", 512, entered=t))
                if t == 115.0:
                    queue.append(self._req("M", 8_000, entered=t))
                with patch.object(guard.time, "perf_counter", return_value=t):
                    queue = guard.guard_priority(
                        SchedulePolicy.calc_priority, policy, queue, processed_tokens=0
                    )
                left = budget
                running = sched.chunked_req is not None
                if running:
                    limit = policy.shortest_prefill_chunk_limit(
                        holder, queue, budget, page, processed_tokens=0
                    )
                    chunk = min(
                        len(holder.origin_input_ids) - holder.prefix_len,
                        limit or budget,
                    )
                    holder.prefix_len += chunk
                    left -= chunk
                    if holder.prefix_len >= len(holder.origin_input_ids):
                        sched.chunked_req = None
                    elif len(queue) > 1 and queue[0].rid == "G":
                        blocked += 1  # the giant heads shorter waiters beside H
                while queue and left > 0:
                    req = queue[0]
                    work = len(req.origin_input_ids)
                    if work <= left:
                        queue.pop(0)
                        left -= work
                        if sched.chunked_req is not None and req.rid.startswith("s"):
                            shorts_beside += 1
                    elif sched.chunked_req is None:
                        queue.pop(0)
                        successor = (req.rid, t)
                        break
                    else:
                        break
                t += 1.0
        return successor, blocked, shorts_beside

    def test_gate_hands_the_freed_slot_to_the_giant(self):
        """Gated: no head-of-line block while H runs, shorter prompts are
        admitted beside it, and when H finishes the giant (not the younger,
        shorter M) takes over in that very pass."""
        (rid, start), blocked, beside = self._turnover(gated=True)
        self.assertEqual(rid, "G")
        self.assertEqual(blocked, 0)
        self.assertGreater(beside, 0)
        self.assertGreater(guard._Stats.big_held_passes, 0)
        self.assertEqual(guard._Stats.big_requests, 1)

    def test_ungated_giant_blocks_the_head(self):
        """The side effect: ungated, the giant blocks admission from
        its deadline until H ends. Gated, it starts later only by the budget the
        shorter prompts took from H (core's hold-back)."""
        (_, gated_start), _, _ = self._turnover(gated=True)
        guard._Stats.reset()
        (rid, start), blocked, _ = self._turnover(gated=False)
        self.assertEqual(rid, "G")
        self.assertGreater(blocked, 0)
        self.assertGreaterEqual(gated_start, start)
        self.assertLessEqual(gated_start - start, 0.15 * start)

    def test_gate_threshold_is_one_chunk_budget(self):
        def gated(total, prefix, fill=True, budget=4096):
            req = SimpleNamespace(
                full_untruncated_fill_ids=[0] * total if fill else [],
                origin_input_ids=[0] * total,
                output_ids=[],
                prefix_len=prefix,
            )
            sched = SimpleNamespace(chunked_req=req, chunked_prefill_size=budget)
            policy = SimpleNamespace()
            setattr(policy, guard._SCHED, sched)
            return guard._has_chunked_req(policy)

        self.assertFalse(gated(10_000, 10_000 - 4096))  # may finish this pass
        self.assertTrue(gated(10_000, 10_000 - 4097))
        self.assertTrue(gated(10_000, 0, fill=False))  # origin + output fallback
        self.assertFalse(gated(10_000, 6_000, fill=False))
        self.assertTrue(gated(10_000, 0, budget=None))  # no budget known: gate
        self.assertFalse(guard._has_chunked_req(SimpleNamespace()))  # unattached

    def test_holder_gates_only_the_big_deadline(self):
        policy = SimpleNamespace(
            policy=CacheAwarePolicy.SHORTEST_PREFILL_FIRST,
            _shortest_prefill_work=lambda r: 400_000,
        )
        held = SimpleNamespace(full_untruncated_fill_ids=[0] * 50_000, prefix_len=0)
        sched = SimpleNamespace(
            policy=policy, chunked_req=held, chunked_prefill_size=4096
        )
        guard.attach_scheduler(lambda s: None, sched)
        order = [_stub("young", 290.0), _stub("giant", 150.0), _stub("old", 50.0)]

        def run():
            with patch.object(guard.time, "perf_counter", return_value=300.0):
                got = guard.guard_priority(lambda p, q, *a, **k: list(q), policy, order)
            return [r.rid for r in got]

        with (
            envs.SGLANG_TPU_SPF_AGE_GUARD_S.override(200.0),
            envs.SGLANG_TPU_SPF_AGE_GUARD_BIG_S.override(120.0),
        ):
            self.assertEqual(run(), ["old", "young", "giant"])  # general still on
            sched.chunked_req = None
            self.assertEqual(run(), ["old", "giant", "young"])
        self.assertEqual(guard._Stats.big_held_passes, 1)

    def test_long_prompt_starves_without_the_guard(self):
        self.assertIsNone(self._admitted_at(0.0))

    def test_guard_bounds_the_wait(self):
        t = self._admitted_at(240.0)
        self.assertIsNotNone(t)
        self.assertLessEqual(t, 240.0 + 10.0)
        self.assertGreaterEqual(t, 240.0)


if __name__ == "__main__":
    unittest.main()
