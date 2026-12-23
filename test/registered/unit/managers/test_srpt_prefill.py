"""CPU checks of shortest-remaining-first prefill (SGLANG_TPU_SRPT_PREFILL):
the per-pass plan, the guards, the hooks' release decisions, and the retained
prefix lock's lifetime over many requeue / re-admission cycles."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.common import release_retained_prefix_lock, retain_prefix_lock
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import srpt_prefill as sp
from sglang_tpu.envs import envs
from sglang_tpu.hooks import srpt_prefill as hooks

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 256
CFG = sp.Config(
    displace_max_frac=0.5,
    guard_passes=8,
    displace_cap_s=30.0,
    age_guard_s=0.0,
    retain_max_tokens=0,
    release_mode="auto",
)


def item(rid, rem, *, charge=None, arrival=0.0, released=False, replay=0):
    charge = -(-rem // PAGE) * PAGE if charge is None else charge
    return sp.Item(rid, rem, charge, arrival, replay=replay, released=released)


def plan(holder, waiters, *, budget=2048, pmr=None, frac=0.5, overdue=None, grid=None):
    return sp.plan_pass(
        holder,
        waiters,
        budget=budget,
        page=PAGE,
        pmr=pmr,
        displace_max_frac=frac,
        overdue=overdue,
        grid=grid,
    )


class TestPlan(CustomTestCase):
    def test_shorter_whole_fits_go_first_holder_takes_the_rest(self):
        p = plan(item("h", 100_000), [item("a", 512), item("b", 768)])
        self.assertEqual(p.order, ["a", "b"])
        self.assertEqual(p.holder_limit, 2048 - 512 - 768)
        self.assertTrue(p.holder_shortened)
        self.assertFalse(p.release_holder)

    def test_holder_limit_floors_to_the_chunk_grid(self):
        """Raw-billed waiters leave an off-page remainder: the holder's cut keeps
        it down to the chunk grid, not the page; an overdue waiter's rest too."""
        waiters = [item("a", 300, charge=300)]
        self.assertEqual(plan(item("h", 100_000), waiters).holder_limit, 1536)
        self.assertEqual(plan(item("h", 100_000), waiters, grid=128).holder_limit, 1664)
        over = item("o", 300, charge=300)
        p = plan(item("h", 100_000), [over], overdue=over, grid=128)
        self.assertEqual(p.holder_limit, 1664)

    def test_holder_grid_must_divide_the_page(self):
        with self.assertRaises(ValueError):
            plan(item("h", 100_000), [], grid=2 * PAGE)
        with self.assertRaises(ValueError):
            plan(item("h", 100_000), [], grid=PAGE // 2 + 2)
        with self.assertRaises(ValueError):
            plan(item("h", 100_000), [], grid=-(PAGE // 2))
        with self.assertRaises(ValueError):
            plan(item("h", 100_000), [], grid=0)

    def test_holder_keeps_a_page(self):
        # minpage: a waiter that fits beside the holder's page leaves it one page;
        # one that needs that page too parks the holder for the pass.
        p = plan(item("h", 100_000), [item("a", 2048 - PAGE)], frac=0.0)
        self.assertEqual(p.holder_limit, PAGE)
        p = plan(item("h", 100_000), [item("a", 2048 - PAGE + 1)], frac=0.0)
        self.assertEqual(p.holder_limit, 0)
        self.assertFalse(p.release_holder)

    def test_codex_fixture_holder_sits_out_both_fit_whole(self):
        """Budget 2048, holder 8192 left, waiters 512 and 1536: both fit whole
        only with the holder's page, so the holder runs nothing this pass and
        is not released (no replay on resume)."""
        p = plan(item("h", 8192), [item("a", 512), item("b", 1536)])
        self.assertFalse(p.release_holder)
        self.assertEqual(p.holder_limit, 0)
        self.assertTrue(p.holder_shortened)

    def test_no_page_park_after_a_wasted_one(self):
        p = plan(item("h", 8192), [item("a", 512), item("b", 1536)], frac=0.0)
        self.assertEqual(p.holder_limit, 0)
        p = sp.plan_pass(
            item("h", 8192),
            [item("a", 512), item("b", 1536)],
            budget=2048,
            page=PAGE,
            pmr=None,
            displace_max_frac=0.0,
            allow_page_park=False,
        )
        self.assertEqual(p.holder_limit, 2048 - 512)

    def test_shorter_misfit_displaces_the_holder(self):
        """512 fits whole; 1800 does not fit even with the holder parked and is
        shorter than half the holder: the holder is displaced."""
        p = plan(item("h", 8192), [item("a", 512), item("b", 1800)])
        self.assertTrue(p.release_holder and p.holder_displaced)
        self.assertEqual(p.order, ["a", "b"])

    def test_displace_needs_a_much_shorter_misfit(self):
        p = plan(item("h", 8192), [item("a", 512), item("b", 5000)])
        self.assertFalse(p.release_holder)
        self.assertEqual(p.holder_limit, 2048 - 512)
        p = plan(item("h", 8192), [item("a", 512), item("b", 5000)], frac=1.0)
        self.assertTrue(p.release_holder)

    def test_holder_alone_takes_the_whole_budget_uncut(self):
        p = plan(item("h", 100_000), [], budget=987)
        self.assertIsNone(p.holder_limit)
        self.assertFalse(p.holder_shortened)

    def test_longer_waiters_wait_behind_the_holder(self):
        p = plan(item("h", 1000), [item("a", 4000), item("b", 3000)])
        self.assertEqual(p.order, ["b", "a"])
        self.assertIsNone(p.holder_limit)  # 1000 left: it finishes this pass

    def test_prefill_max_requests_parks_the_holder(self):
        p = plan(item("h", 100_000), [item(str(i), 256) for i in range(4)], pmr=4)
        self.assertEqual(p.holder_limit, 0)
        self.assertTrue(p.holder_shortened)

    def test_requeued_partial_that_misfits_is_passed_over(self):
        waiters = [item("r", 2100, released=True), item("b", 2200)]
        p = plan(item("h", 100_000), waiters, frac=0.0)
        self.assertEqual(p.skip_on_misfit, {"r"})
        self.assertIsNone(p.holder_limit)  # nothing ran ahead of it: uncut
        # The next misfit, not requeued, is weighed for displacement as usual.
        p = plan(item("h", 100_000), waiters, frac=0.5)
        self.assertTrue(p.holder_displaced)

    def test_overdue(self):
        h = item("h", 100_000)
        p = plan(h, [item("a", 512)], overdue=h)
        self.assertIsNone(p.holder_limit)
        self.assertFalse(p.release_holder)
        old = item("o", 50_000, released=True)
        p = plan(h, [item("a", 512), old], overdue=old)
        self.assertEqual(p.order[0], "o")
        self.assertTrue(p.release_holder)
        # An overdue request that fits whole runs first beside a shorter holder.
        small = item("s", 700, released=True)
        p = plan(h, [item("a", 512), small], overdue=small)
        self.assertEqual(p.order[0], "s")
        self.assertFalse(p.release_holder)
        self.assertEqual(p.holder_limit, 2048 - 768)
        # One request slot: the holder would take it, so it parks.
        p = plan(h, [item("a", 512), small], overdue=small, pmr=1)
        self.assertEqual(p.holder_limit, 0)

    def test_aged_key_lets_a_long_wait_overtake(self):
        old, fresh = item("old", 3000, arrival=0.0), item("fresh", 2000, arrival=60.0)
        # Off (tau 0): plain remaining work.
        p = sp.plan_pass(
            None,
            [old, fresh],
            budget=2048,
            page=PAGE,
            pmr=None,
            displace_max_frac=0.5,
            now=60.0,
        )
        self.assertEqual(p.order, ["fresh", "old"])
        # tau 30 s: 3000 / (1 + 60/30) = 1000 < 2000.
        p = sp.plan_pass(
            None,
            [old, fresh],
            budget=2048,
            page=PAGE,
            pmr=None,
            displace_max_frac=0.5,
            now=60.0,
            aged_tau_s=30.0,
        )
        self.assertEqual(p.order, ["old", "fresh"])
        self.assertTrue(p.aged_reorder)
        p = sp.plan_pass(
            None,
            [old, fresh],
            budget=2048,
            page=PAGE,
            pmr=None,
            displace_max_frac=0.5,
            now=0.0,
            aged_tau_s=30.0,
        )
        self.assertFalse(p.aged_reorder)  # no wait yet: plain order

    def test_aged_waiter_goes_before_a_fresh_holder(self):
        holder = item("h", 4000, arrival=100.0)
        aged = item("a", 900, arrival=0.0)  # 900 / (1 + 100/30) ~ 208
        short = item("s", 300, arrival=100.0)
        p = sp.plan_pass(
            holder,
            [aged, short],
            budget=2048,
            page=PAGE,
            pmr=None,
            displace_max_frac=0.5,
            now=100.0,
            aged_tau_s=30.0,
        )
        self.assertEqual(p.order, ["a", "s"])
        # Both fit ahead of the holder, which gets the rest.
        self.assertEqual(p.holder_limit, (2048 - 1024 - 512) // PAGE * PAGE)

    def test_aged_key_decides_the_holder_turn(self):
        def lim(holder, waiter, tau):
            return sp.plan_pass(
                holder,
                [waiter],
                budget=8192,
                page=PAGE,
                pmr=None,
                displace_max_frac=0.0,
                now=100.0,
                aged_tau_s=tau,
            ).holder_limit

        # An aged waiter longer than a fresh holder goes first (6000 / 4.33 < 4000).
        h, w = item("h", 4000, arrival=100.0), item("w", 6000, arrival=0.0)
        self.assertIsNone(lim(h, w, 0.0))  # plain: the holder's turn first, uncut
        self.assertEqual(lim(h, w, 30.0), 8192 - 6144)
        # An aged holder overtakes a shorter fresh waiter (9000 / 4.33 < 3000).
        h, w = item("h", 9000, arrival=0.0), item("w", 3000, arrival=100.0)
        self.assertEqual(lim(h, w, 0.0), 8192 - 3072)
        self.assertIsNone(lim(h, w, 30.0))

    def test_aged_requeued_partial_does_not_take_the_freed_slot(self):
        """an old requeued partial (22K) ranks first by the aged key but is
        passed over while the holder holds the slot; when a shorter misfit (5.5K)
        displaces the holder, the partial must not take the freed slot."""
        h = item("h", 12_000, arrival=95.0)
        r = item("r", 22_000, arrival=0.0, released=True)
        b = item("b", 5_500, arrival=95.0)
        p = sp.plan_pass(
            h,
            [r, b],
            budget=2048,
            page=PAGE,
            pmr=None,
            displace_max_frac=0.5,
            now=95.0,
            aged_tau_s=30.0,
        )
        self.assertTrue(p.release_holder and p.holder_displaced)
        self.assertEqual(p.order, ["b", "r"])
        # tau 0: unchanged (r is longer, so b ranks first anyway).
        p = sp.plan_pass(
            h, [r, b], budget=2048, page=PAGE, pmr=None, displace_max_frac=0.5, now=95.0
        )
        self.assertEqual(p.order, ["b", "r"])

    def test_aged_reorder_counts_a_holder_turn_flip(self):
        h, w = item("h", 4000, arrival=100.0), item("w", 6000, arrival=0.0)
        p = sp.plan_pass(
            h,
            [w],
            budget=8192,
            page=PAGE,
            pmr=None,
            displace_max_frac=0.0,
            now=100.0,
            aged_tau_s=30.0,
        )
        self.assertTrue(p.aged_reorder)
        # An overdue holder keeps the slot: the order is not used, nothing counted.
        p = sp.plan_pass(
            h,
            [w],
            budget=8192,
            page=PAGE,
            pmr=None,
            displace_max_frac=0.0,
            now=100.0,
            aged_tau_s=30.0,
            overdue=h,
        )
        self.assertFalse(p.aged_reorder)

    def test_order_key_clamps_a_negative_wait(self):
        x = item("x", 3000, arrival=130.0)
        self.assertEqual(sp.order_key(x, now=100.0, aged_tau_s=30.0)[0], 3000)

    def test_no_holder(self):
        p = plan(None, [item("b", 3000), item("a", 10)])
        self.assertEqual(p.order, ["a", "b"])
        self.assertIsNone(p.holder_limit)


class TestOverdue(CustomTestCase):
    def pick(
        self, holder, partials, waiters, streak=None, displaced=None, cfg=CFG, now=100.0
    ):
        return sp.select_overdue(
            holder,
            partials,
            waiters,
            streak=streak or {},
            displaced_s=displaced or {},
            now=now,
            cfg=cfg,
        )

    def test_displacement_cap_before_streak(self):
        h = item("h", 1)
        a, b = item("a", 1, arrival=1.0), item("b", 1, arrival=2.0)
        got = self.pick(h, [h, a, b], [a, b], streak={"b": 9}, displaced={"a": 31.0})
        self.assertEqual(got.rid, "a")
        got = self.pick(h, [h, a, b], [a, b], streak={"b": 9, "a": 8})
        self.assertEqual(got.rid, "b")
        # Equal streaks: the older one, deterministically.
        got = self.pick(h, [h, a, b], [a, b], streak={"a": 8, "b": 8})
        self.assertEqual(got.rid, "a")

    def test_overdue_holder_keeps_the_slot(self):
        h = item("h", 1)
        a = item("a", 1)
        got = self.pick(
            h, [h, a], [a], displaced={"h": 40.0, "a": 50.0}, streak={"a": 20}
        )
        self.assertIs(got, h)

    def test_age_guard_only_without_an_overdue_partial(self):
        cfg = sp.Config(**{**CFG.__dict__, "age_guard_s": 120.0})
        h = item("h", 1)
        w = item("w", 1, arrival=0.0)
        self.assertIsNone(self.pick(h, [h], [w], cfg=CFG))
        self.assertEqual(self.pick(h, [h], [w], cfg=cfg, now=121.0).rid, "w")
        self.assertIsNone(self.pick(h, [h], [w], cfg=cfg, now=100.0))
        r = item("r", 1, released=True)
        self.assertEqual(
            self.pick(h, [h, r], [w, r], cfg=cfg, now=121.0, streak={"r": 8}).rid, "r"
        )


class TestProgressAccounting(CustomTestCase):
    def test_streak_resets_displaced_time_does_not(self):
        st = sp.RankState(cfg=CFG)
        st.note_progress(["a"], set(), 0.0)
        st.note_progress(["a"], set(), 10.0)
        st.note_progress(["a"], set(), 25.0)
        self.assertEqual(st.streak["a"], 3)
        self.assertEqual(st.displaced_s["a"], 25.0)
        st.note_progress(["a"], {"a"}, 26.0)
        self.assertEqual(st.streak["a"], 0)
        self.assertEqual(st.displaced_s["a"], 25.0)
        st.note_progress(["a"], set(), 30.0)
        self.assertEqual(st.displaced_s["a"], 29.0)
        # A request that is no longer partial leaves the accounting.
        st.released.add("a")
        st.note_progress([], set(), 31.0)
        self.assertNotIn("a", st.streak)
        self.assertNotIn("a", st.released)


class _FakeReq(SimpleNamespace):
    pass


def _req(rid, total, prefix=0, *, logprob=False, inflight=0, arrival=0.0):
    return _FakeReq(
        rid=rid,
        full_untruncated_fill_ids=list(range(total)),
        prefix_len=prefix,
        inflight_steps=inflight,
        time_stats=SimpleNamespace(wait_queue_entry_time=arrival),
        resumable_by_reprefill=True,
        return_logprob=logprob,
        session=None,
        input_embeds=None,
        return_routed_experts=False,
        return_indexer_topk=False,
        skip_radix_cache_insert=False,
        multimodal_inputs=None,
        beam_group=None,
        retained_prefix_depth=0,
        num_matched_prefix_tokens=0,
        return_hidden_states=False,
        return_pooled_hidden_states=False,
        session_id=None,
    )


class TestHooks(CustomTestCase):
    """plan_prefill_pass / srpt_chunk_limit with a scheduler stand-in: the
    release decision by inflight steps and mode, and the bypass when off."""

    def setUp(self):
        super().setUp()
        self.addCleanup(setattr, hooks, "_active", None)
        # Admission pricing and prefill_max_requests read the published args.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _world(self, holder, waiting):
        sched = SimpleNamespace(
            chunked_req=holder,
            waiting_queue=list(waiting),
            page_size=PAGE,
            chunked_prefill_size=2048,
            max_prefill_tokens=2048,
            _mixed_decode_tokens=lambda bs: 0,
            requeued=[],
        )

        def requeue(req):
            sched.requeued.append(req.rid)
            sched.chunked_req = None
            sched.waiting_queue.append(req)

        sched.requeue_partial_prefill = requeue
        setattr(sched, hooks._STATE, sp.RankState(cfg=CFG))
        policy = SimpleNamespace(
            _shortest_prefill_work=lambda r: (
                len(r.full_untruncated_fill_ids) - r.num_matched_prefix_tokens
            ),
            tree_cache=SimpleNamespace(staged_storage_prefix_end=lambda h: 0),
        )
        setattr(policy, hooks._SCHED, sched)
        for r in waiting:
            r.cache_request_handle = None
        return sched, policy

    def _pass(self, sched, policy):
        order = hooks.plan_prefill_pass(
            lambda p, q, rb, **kw: list(q),
            policy,
            list(sched.waiting_queue),
            SimpleNamespace(reqs=[]),
        )
        return order, getattr(sched, hooks._STATE)

    def _codex_world(self, inflight=0, logprob=False):
        holder = _req("h", 8192 + 4096, prefix=4096, inflight=inflight, logprob=logprob)
        return self._world(holder, [_req("a", 512), _req("b", 1800), _req("z", 50_000)])

    def test_gate_off_passes_through(self):
        sched, policy = self._codex_world()
        queue = list(sched.waiting_queue)
        original = lambda p, q, rb, **kw: list(reversed(q))
        with envs.SGLANG_TPU_SRPT_PREFILL.override(False):
            got = hooks.plan_prefill_pass(original, policy, queue, None)
            self.assertEqual([r.rid for r in got], ["z", "b", "a"])
            self.assertEqual(
                hooks.srpt_chunk_limit(
                    lambda *a, **k: "core", policy, sched.chunked_req, queue, 2048, PAGE
                ),
                "core",
            )
        self.assertEqual(sched.requeued, [])

    def test_release_in_the_same_pass_when_nothing_is_in_flight(self):
        sched, policy = self._codex_world(inflight=0)
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            order, st = self._pass(sched, policy)
        self.assertEqual(sched.requeued, ["h"])
        # Back at its remaining-work place: before the longer waiter.
        self.assertEqual([r.rid for r in order], ["a", "b", "h", "z"])
        self.assertEqual(st.counters["release"], 1)
        self.assertEqual(st.counters["holder_displaced"], 1)
        self.assertIn("h", st.released)

    def test_a_step_in_flight_parks_first(self):
        sched, policy = self._codex_world(inflight=1)
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            order, st = self._pass(sched, policy)
            self.assertEqual(sched.requeued, [])
            self.assertEqual(st.pending_release, "h")
            self.assertEqual(
                hooks.srpt_chunk_limit(
                    None, policy, sched.chunked_req, order, 2048, PAGE
                ),
                0,
            )
            st.plan = None
            sched.chunked_req.inflight_steps = 0
            self._pass(sched, policy)
        self.assertEqual(sched.requeued, ["h"])
        self.assertEqual(st.counters["park_for_release"], 1)

    def test_two_pass_always_parks_one_pass(self):
        sched, policy = self._codex_world(inflight=0)
        st = getattr(sched, hooks._STATE)
        st.cfg = sp.Config(**{**CFG.__dict__, "release_mode": "two_pass"})
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            self._pass(sched, policy)
            self.assertEqual(sched.requeued, [])
            st.plan = None
            self._pass(sched, policy)
        self.assertEqual(sched.requeued, ["h"])

    def test_a_dropped_reason_drops_the_pending_release(self):
        sched, policy = self._codex_world(inflight=1)
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            self._pass(sched, policy)
            st = getattr(sched, hooks._STATE)
            st.plan = None
            sched.waiting_queue = [r for r in sched.waiting_queue if r.rid != "b"]
            sched.chunked_req.inflight_steps = 0
            self._pass(sched, policy)
        self.assertEqual(sched.requeued, [])
        self.assertIsNone(st.pending_release)

    def _limit(self, sched, policy):
        order, _ = self._pass(sched, policy)
        return hooks.srpt_chunk_limit(None, policy, sched.chunked_req, order, 0, PAGE)

    def test_budget_takes_off_the_mixed_decode_rows(self):
        # chunk 1024, input 4096, 16 mixed rows; the adder starts at 1008.
        sched, policy = self._world(
            _req("h", 8192 + 4096, prefix=4096), [_req("a", 512)]
        )
        sched.chunked_prefill_size, sched.max_prefill_tokens = 1024, 4096
        sched._mixed_decode_tokens = lambda bs: 16
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            self.assertEqual(hooks._pass_budget(sched, SimpleNamespace(reqs=[])), 1008)
            # 512 fits beside the holder's page: the holder gets 1008 - 512, floored.
            self.assertEqual(self._limit(sched, policy), 256)

    def test_raw_billing_prices_misses_raw(self):
        # budget 1024, holder 8192, misses 257 and 258: both fit raw.
        sched, policy = self._world(
            _req("h", 8192 + 4096, prefix=4096), [_req("a", 257), _req("b", 258)]
        )
        sched.chunked_prefill_size = sched.max_prefill_tokens = 1024
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            with envs.SGLANG_TPU_RAW_CHUNK_BILLING.override(True):
                self.assertEqual(self._limit(sched, policy), 256)
                st = getattr(sched, hooks._STATE)
                self.assertEqual(st.counters["holder_displaced"], 0)
            st.plan = None
            # Page-ceiled (512 each), b fits only with the holder's page: the
            # holder sits the pass out.
            with envs.SGLANG_TPU_RAW_CHUNK_BILLING.override(False):
                self.assertEqual(self._limit(sched, policy), 0)
        self.assertEqual(sched.requeued, [])

    def test_a_park_that_admits_nobody_is_not_repeated(self):
        holder = _req("h", 8192 + 4096, prefix=4096)
        sched, policy = self._world(holder, [_req("a", 512), _req("b", 1536)])
        # Displacement off, so only the page park is in play.
        getattr(sched, hooks._STATE).cfg = sp.Config(
            **{**CFG.__dict__, "displace_max_frac": 0.0}
        )
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            self.assertEqual(self._limit(sched, policy), 0)
            # The pass built no batch (memory refused the waiters).
            hooks.account_prefill_pass(
                lambda s, *a, **k: (None, None), sched, None, None
            )
            st = getattr(sched, hooks._STATE)
            self.assertTrue(st.park_wasted)
            # The next pass runs the holder with the whole budget, uncut.
            self.assertIsNone(self._limit(sched, policy))
            self.assertEqual(st.counters["park_recover"], 1)
            self.assertEqual(sched.requeued, [])

    def test_recovery_bypasses_displacement_under_two_pass(self):
        holder = _req("h", 8192 + 4096, prefix=4096)
        sched, policy = self._world(holder, [_req("a", 512), _req("b", 1800)])
        st = getattr(sched, hooks._STATE)
        st.cfg = sp.Config(**{**CFG.__dict__, "release_mode": "two_pass"})
        st.park_wasted = True
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            self.assertIsNone(self._limit(sched, policy))
        self.assertIsNone(st.pending_release)
        self.assertEqual(sched.requeued, [])

    def test_released_holder_reinserted_by_the_aged_order(self):
        """budget 2048, now 100, tau 30: holder 1024@100, waiters a 256@0,
        z 1536@0, b 400@100. The plan orders a, z, b and releases the holder for
        b; it must go back after b, not ahead of the prompt it made room for."""
        holder = _req("h", 1024 + 4096, prefix=4096, arrival=100.0)
        sched, policy = self._world(
            holder,
            [
                _req("a", 256, arrival=0.0),
                _req("z", 1536, arrival=0.0),
                _req("b", 400, arrival=100.0),
            ],
        )
        st = getattr(sched, hooks._STATE)
        st.cfg = sp.Config(
            **{**CFG.__dict__, "aged_key_tau_s": 30.0, "displace_max_frac": 1.0}
        )
        import sglang_tpu.hooks.srpt_prefill as H

        real = H.time.perf_counter
        H.time.perf_counter = lambda: 100.0
        self.addCleanup(setattr, H.time, "perf_counter", real)
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            order, _ = self._pass(sched, policy)
        self.assertEqual(sched.requeued, ["h"])
        ids = [r.rid for r in order]
        self.assertLess(ids.index("b"), ids.index("h"))

    def test_overdue_stays_first_through_reinsertion(self):
        holder = _req("h", 4000 + 4096, prefix=4096, arrival=0.0)
        sched, policy = self._world(
            holder, [_req("o", 10_000, arrival=80.0), _req("a", 300, arrival=100.0)]
        )
        st = getattr(sched, hooks._STATE)
        st.cfg = sp.Config(**{**CFG.__dict__, "aged_key_tau_s": 30.0})
        st.released.add("o")
        st.streak["o"] = 8
        import sglang_tpu.hooks.srpt_prefill as H

        real = H.time.perf_counter
        H.time.perf_counter = lambda: 100.0
        self.addCleanup(setattr, H.time, "perf_counter", real)
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            order, _ = self._pass(sched, policy)
        self.assertEqual(sched.requeued, ["h"])
        self.assertEqual(order[0].rid, "o")

    def test_skip_list_reaches_the_adder_without_a_holder(self):
        sched, policy = self._world(None, [_req("r", 2000), _req("a", 512)])
        st = getattr(sched, hooks._STATE)
        st.released.add("r")
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            self._pass(sched, policy)
            adder = SimpleNamespace(skip_on_misfit_rids=set())
            hooks.srpt_candidates(lambda s, a, b: [], sched, adder, False)
        self.assertEqual(adder.skip_on_misfit_rids, {"r"})

    def test_unreleasable_holder_keeps_its_slot(self):
        sched, policy = self._codex_world(logprob=True)
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            order, st = self._pass(sched, policy)
            limit = hooks.srpt_chunk_limit(
                None, policy, sched.chunked_req, order, 2048, PAGE
            )
        self.assertEqual(sched.requeued, [])
        self.assertEqual(st.counters["not_releasable"], 1)
        self.assertEqual(limit, 2048 - 512)

    def test_retain_bound_blocks_displacement(self):
        sched, policy = self._codex_world()
        st = getattr(sched, hooks._STATE)
        st.cfg = sp.Config(**{**CFG.__dict__, "retain_max_tokens": 1000})
        with envs.SGLANG_TPU_SRPT_PREFILL.override(True):
            self._pass(sched, policy)
        self.assertEqual(sched.requeued, [])
        self.assertEqual(st.counters["retain_bound"], 1)


class TestRetainedPrefixLock(CustomTestCase):
    """The lock requeue_partial_prefill keeps on a request's computed prefix:
    balanced over many requeue / re-admission / abort cycles, and the
    re-admission match reaches the retained depth (no shortfall)."""

    def _tree_with_prefix(self, n):
        tree = RadixCache.create_simulated(page_size=1)
        tokens = array("q", range(n))
        tree.insert(
            InsertParams(
                key=RadixKey(token_ids=tokens, extra_key=None),
                value=torch.arange(n, dtype=torch.int64),
            )
        )
        return tree, tokens

    def _partial(self, tree, tokens, depth):
        node = tree.match_prefix(
            MatchPrefixParams(key=RadixKey(tokens[:depth], extra_key=None))
        ).last_device_node
        return SimpleNamespace(
            rid="p",
            prefix_len=depth,
            last_node=node,
            lock=None,
            skip_radix_cache_insert=False,
            kv=SimpleNamespace(cache_protected_len=depth),
            retained_prefix_lock=None,
            retained_prefix_depth=0,
            retained_prefix_shortfall=0,
        )

    def test_soak_requeue_readmit_and_abort(self):
        tree, tokens = self._tree_with_prefix(4096)
        self.assertEqual(tree.protected_size(), 0)
        shortfalls = 0
        for cycle in range(300):
            req = self._partial(tree, tokens, 1024 + 8 * cycle)
            retain_prefix_lock(req, tree)
            self.assertIsNotNone(req.retained_prefix_lock)
            self.assertEqual(tree.protected_size(), req.prefix_len)
            if cycle % 5 == 4:
                # Ends while queued (abort): no admission lock was taken.
                release_retained_prefix_lock(req, tree)
            else:
                # Re-admitted: its match takes req.lock, then the retained lock goes.
                depth = req.retained_prefix_depth
                req.lock = tree.lock(req.last_node)
                req.prefix_len = depth
                release_retained_prefix_lock(req, tree)
                shortfalls += req.retained_prefix_shortfall
                self.assertEqual(tree.protected_size(), depth)
                tree.unlock(req.lock)
                req.lock = None
            self.assertIsNone(req.retained_prefix_lock)
            self.assertEqual(tree.protected_size(), 0, f"leaked lock at cycle {cycle}")
        self.assertEqual(shortfalls, 0)

    def test_shortfall_is_recorded(self):
        tree, tokens = self._tree_with_prefix(2048)
        req = self._partial(tree, tokens, 2048)
        retain_prefix_lock(req, tree)
        req.lock = tree.lock(req.last_node)
        req.prefix_len = 1536  # the re-admission matched less
        release_retained_prefix_lock(req, tree)
        self.assertEqual(req.retained_prefix_shortfall, 512)
        tree.unlock(req.lock)
        self.assertEqual(tree.protected_size(), 0)

    def test_barred_request_retains_nothing(self):
        tree, tokens = self._tree_with_prefix(512)
        req = self._partial(tree, tokens, 512)
        req.skip_radix_cache_insert = True
        retain_prefix_lock(req, tree)
        self.assertIsNone(req.retained_prefix_lock)
        self.assertEqual(tree.protected_size(), 0)

    def test_untouched_requests_are_skipped(self):
        # Requests that never retained (including mocks) are left alone.
        tree = MagicMock()
        release_retained_prefix_lock(MagicMock(), tree)
        tree.unlock.assert_not_called()


class TestRequeueReleasesTheRowKeepsThePrefix(CustomTestCase):
    """retain_prefix_lock then the release retract runs (release_kv_cache,
    checkpoint=False) on a real tree and req_to_token row: the computed prefix
    is published (also a deferred, unpublished tail), stays locked while the row
    goes, and a re-admission match reaches it."""

    def setUp(self):
        super().setUp()
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="scheduler")

    def _cache(self):
        allocator = MagicMock()
        allocator.device = torch.device("cpu")
        allocator.page_size = 1
        req_to_token = torch.zeros(4, 128, dtype=torch.int64)
        pool = MagicMock()
        pool.req_to_token = req_to_token
        pool.write = lambda idx, values: req_to_token.__setitem__(idx, values)
        cache = RadixCache.create_simulated(mock_allocator=allocator, page_size=1)
        cache.req_to_token_pool = pool
        return cache, req_to_token

    def _holder(self, cache, req_to_token, prompt, computed, published):
        from sglang.srt.managers.schedule_batch import ReqKvInfo

        req_to_token[0, :computed] = torch.arange(1000, 1000 + computed)
        req = SimpleNamespace(
            rid="holder",
            full_untruncated_fill_ids=array("q", range(prompt)),
            origin_input_ids=array("q", range(prompt)),
            output_ids=array("q"),
            extend_end=computed,
            prefix_len=computed,
            last_node=cache.root_node,
            lock=cache.lock(cache.root_node),
            extra_key=None,
            cache_salt=None,
            priority=0,
            kv_rotation_base=None,
            skip_radix_cache_insert=False,
            finished_reason=None,
            retained_prefix_lock=None,
            retained_prefix_depth=0,
            retained_prefix_shortfall=0,
            kv=ReqKvInfo(
                req_pool_idx=0,
                kv_committed_len=computed,
                kv_allocated_len=computed,
                cache_protected_len=published,
            ),
        )
        req.get_fill_ids = lambda: req.full_untruncated_fill_ids[: req.extend_end]
        req.finished = lambda: False
        req.refresh_fill_ids = lambda: None
        req.owned_kv_len = lambda: req.kv.kv_committed_len
        if published:
            cache.checkpoint(req, up_to=published)
        return req

    def test_deferred_tail_is_published_locked_and_matched(self):
        from sglang.srt.mem_cache.common import release_kv_cache

        cache, req_to_token = self._cache()
        # 96 of 160 prompt tokens computed; a deferred checkpoint published 64.
        req = self._holder(cache, req_to_token, 160, 96, 64)
        retain_prefix_lock(req, cache)
        self.assertEqual(req.retained_prefix_depth, 96)
        release_kv_cache(req, cache, checkpoint=False)
        self.assertIsNone(req.lock)
        # Only the retained lock holds the prefix now.
        self.assertEqual(cache.protected_size(), 96)
        match = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(req.full_untruncated_fill_ids, extra_key=None)
            )
        )
        self.assertEqual(match.device_prefix_len, 96)
        # Re-admitted: the new match's lock replaces the retained one.
        req.lock = cache.lock(match.last_device_node)
        req.prefix_len = match.device_prefix_len
        release_retained_prefix_lock(req, cache)
        self.assertEqual(req.retained_prefix_shortfall, 0)
        cache.unlock(req.lock)
        self.assertEqual(cache.protected_size(), 0)

    def test_without_the_lock_eviction_could_drop_it(self):
        from sglang.srt.mem_cache.common import release_kv_cache

        cache, req_to_token = self._cache()
        req = self._holder(cache, req_to_token, 160, 96, 96)
        retain_prefix_lock(req, cache)
        release_kv_cache(req, cache, checkpoint=False)
        self.assertEqual(cache.evictable_size(), 0)  # all of it is pinned
        release_retained_prefix_lock(req, cache)  # an abort while queued
        self.assertEqual(cache.protected_size(), 0)
        self.assertEqual(cache.evictable_size(), 96)


if __name__ == "__main__":
    unittest.main()
