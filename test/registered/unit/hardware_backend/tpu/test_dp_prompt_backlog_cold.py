"""DP prompt backlog cold placement (SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_LIVE):
a new prompt with no cache at stake on its hint moves off a rank at the live
boundary to a rank at least one lower (sglang_tpu/dp_prompt_backlog.py)."""

import random
from types import SimpleNamespace
from unittest.mock import patch

import msgspec.structs

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.load_snapshot import LoadSnapshot
from sglang_tpu.dp_prompt_backlog import PromptBacklogRouter
from sglang_tpu.hooks import dp_prompt_backlog as backlog_hooks

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

B = 16  # block tokens in these tests
ALL = [0, 1, 2, 3]
SHORT = 2 * B  # below min_moved_tokens (4 * B)
LONG = 40 * B
_LOGGER = "sglang_tpu.dp_prompt_backlog"


def _load(rank, ts=1.0, uncached=0, running=0, waiting=0, hit=0.0):
    return msgspec.structs.replace(
        LoadSnapshot(dp_rank=rank),
        timestamp=ts,
        num_waiting_uncached_tokens=uncached,
        num_running_reqs=running,
        num_waiting_reqs=waiting,
        cache_hit_rate=hit,
    )


def _router(n=4, margin=1.0, routed=True, cold_live=8, **kw):
    kw.setdefault("min_moved_tokens", 4 * B)
    return PromptBacklogRouter(
        num_ranks=n,
        margin=margin,
        override_routed=routed,
        block_tokens=B,
        cold_live=cold_live,
        **kw,
    )


def _ids(seed, n):
    return [(seed * 1_000_003 + i) % 50_000 for i in range(n)]


def _hold(r, rank, ids):
    r.index.insert(rank, r.index.block_keys(ids))


def _running(r, counts, ts=1.0, waiting=None, uncached=None):
    waiting = waiting or [0] * len(counts)
    uncached = uncached or [0] * len(counts)
    r.update(
        [
            _load(i, ts=ts, running=c, waiting=w, uncached=u)
            for i, (c, w, u) in enumerate(zip(counts, waiting, uncached))
        ]
    )


class TestColdPlacement(CustomTestCase):
    def test_short_new_prompt_moves_off_the_boundary(self):
        r = _router()
        _running(r, [8, 5, 6, 7])
        self.assertEqual(r.route(_ids(1, SHORT), 0, ALL, routed=True), 1)
        c = r.cold
        self.assertEqual((c.at_boundary, c.moved, c.moved_short), (1, 1, 1))
        self.assertEqual(c.moved_tokens, SHORT)
        self.assertEqual(r.stats.moved, 1)

    def test_long_new_prompt_moves_off_the_boundary(self):
        r = _router()
        _running(r, [9, 7, 5, 9])
        self.assertEqual(r.route(_ids(1, LONG), 0, ALL, routed=True), 2)
        self.assertEqual((r.cold.moved, r.cold.moved_short), (1, 0))

    def test_below_the_boundary_stays(self):
        r = _router()
        _running(r, [7, 0, 0, 0])
        self.assertEqual(r.route(_ids(1, SHORT), 0, ALL, routed=True), 0)
        self.assertEqual((r.cold.at_boundary, r.cold.moved), (0, 0))

    def test_no_candidate_when_equal_or_over_the_slack(self):
        r = _router()
        _running(r, [8, 8, 8, 8])  # gap 0
        self.assertEqual(r.route(_ids(1, SHORT), 0, ALL, routed=True), 0)
        r = _router()
        _running(r, [8, 5, 8, 8], uncached=[0, 2000, 0, 0])  # rank 1 over 1024
        self.assertEqual(r.route(_ids(2, SHORT), 0, ALL, routed=True), 0)
        self.assertEqual((r.cold.no_candidate, r.cold.moved), (1, 0))
        r = _router(cold_slack_tokens=4096)
        _running(r, [8, 5, 8, 8], uncached=[0, 2000, 0, 0])
        self.assertEqual(r.route(_ids(3, SHORT), 0, ALL, routed=True), 1)

    def test_cache_on_the_hint_keeps_it(self):
        r = _router()
        prompt = _ids(1, 3 * B)
        _hold(r, 0, prompt[:B])  # 1/3 held: new, but cache at stake
        _running(r, [8, 0, 0, 0])
        self.assertEqual(r.route(prompt, 0, ALL, routed=True), 0)
        self.assertEqual((r.cold.held_skip, r.cold.moved), (1, 0))

    def test_move_diagnostics(self):
        r = _router()
        _running(r, [8, 5, 6, 7], waiting=[0, 1, 0, 0], uncached=[100, 600, 0, 0])
        self.assertEqual(r.route(_ids(1, SHORT), 0, ALL, routed=True), 2)
        # Rank 2 (score 6) beats rank 1 (5 + 1 = 6) on backlog.
        self.assertEqual(
            (r.cold.moved_target_pending, r.cold.moved_backlog_gap), (0, -100)
        )

    def test_pending_counts_at_most_two(self):
        r = _router()
        _running(r, [6, 5, 5, 5], waiting=[5, 0, 0, 0])  # 6 + 2 = 8
        self.assertEqual(r.route(_ids(1, SHORT), 0, ALL, routed=True), 1)
        r = _router()
        _running(r, [5, 4, 4, 4], waiting=[9, 0, 0, 0])  # 5 + 2 = 7
        self.assertEqual(r.route(_ids(2, SHORT), 0, ALL, routed=True), 0)

    def test_sends_since_the_snapshot_count_and_reset(self):
        r = _router()
        _running(r, [7, 6, 6, 6])
        # Rank 0 at 7 (no move); the send makes it 8, so the next one moves.
        self.assertEqual(r.route(_ids(1, SHORT), 0, ALL, routed=True), 0)
        self.assertEqual(r.route(_ids(2, SHORT), 0, ALL, routed=True), 1)
        self.assertEqual(r.sent_since, [1, 1, 0, 0])
        _running(r, [7, 6, 6, 6], ts=2.0)  # a new snapshot resets the sends
        self.assertEqual(r.sent_since, [0, 0, 0, 0])
        self.assertEqual(r.route(_ids(3, SHORT), 0, ALL, routed=True), 0)

    def test_inactive_ranks_are_skipped(self):
        r = _router()
        _running(r, [8, 0, 7, 7])
        self.assertEqual(r.route(_ids(1, SHORT), 0, [0, 2, 3], routed=True), 2)

    def test_continuations_never_move_and_a_moved_session_follows(self):
        r = _router()
        _running(r, [8, 5, 7, 7])
        turn1 = _ids(1, SHORT)
        self.assertEqual(r.route(turn1, 0, ALL, routed=True), 1)
        # Turn 2, hinted at 0 again: follows its holder (rank 1), even at the boundary.
        _running(r, [8, 8, 0, 0], ts=2.0)
        turn2 = turn1 + _ids(2, B)
        self.assertEqual(r.route(turn2, 0, ALL, routed=True), 1)
        self.assertEqual(r.stats.followed, 1)
        # A long continuation on its holder at the boundary stays.
        long1 = _ids(3, LONG)
        _hold(r, 3, long1)
        _running(r, [0, 0, 0, 9], ts=3.0)
        self.assertEqual(r.route(long1 + _ids(4, B), 3, ALL, routed=True), 3)
        self.assertEqual(r.cold.moved, 1)

    def test_short_prompts_take_no_margin_move(self):
        r = _router()
        _running(r, [0, 0, 0, 0], uncached=[100_000, 0, 0, 0])
        self.assertEqual(r.route(_ids(1, SHORT), 0, ALL, routed=True), 0)
        self.assertEqual(r.stats.moved, 0)

    def test_pinned_and_hard_routed_never_move(self):
        r = _router()
        _running(r, [9, 0, 0, 0])
        self.assertEqual(r.route(_ids(1, SHORT), 0, ALL, routed=True, pinned=True), 0)
        hard = _router(routed=False)
        _running(hard, [9, 0, 0, 0])
        self.assertEqual(hard.route(_ids(2, SHORT), 0, ALL, routed=True), 0)
        self.assertEqual((r.cold.moved, hard.cold.moved), (0, 0))

    def test_unrouted_affinity_takes_the_rule(self):
        r = _router(route_unrouted=True, min_affinity_tokens=B)
        _running(r, [8, 8, 8, 8])
        # The unrouted hint is the least busy rank; all at the boundary, gap 0.
        self.assertIn(r.route(_ids(1, SHORT), 2, ALL, routed=False), ALL)
        self.assertEqual(r.cold.moved, 0)

    def test_sub_block_tails_are_capped(self):
        from sglang_tpu.dp_prompt_backlog import COLD_TAILS_PER_KEY

        r = _router()
        _running(r, [0, 0, 0, 0])
        for i in range(3 * COLD_TAILS_PER_KEY):
            r.route(_ids(1000 + i, B // 2), 0, ALL, routed=True)
        self.assertLessEqual(len(r._ends[(0, 0)]), COLD_TAILS_PER_KEY)

    def test_margin_move_placed_back_on_the_hint_is_no_move(self):
        r = _router(n=2, margin=0.125)
        n = 4096
        _running(r, [4, 8], uncached=[768, 0])
        self.assertEqual(r.route(_ids(1, n), 0, [0, 1], routed=True), 0)
        self.assertEqual((r.stats.moved, r.cold.moved), (0, 1))

    def test_uncapped_pending_counts_every_queued_prompt(self):
        r = _router(cold_pending_cap=-1)
        # Rank 1 has fewer running but a deep queue: 4 + 6 = 10 > 8 on rank 0.
        _running(r, [8, 4, 9, 9], waiting=[0, 6, 0, 0])
        self.assertEqual(r.route(_ids(1, SHORT), 0, ALL, routed=True), 0)
        self.assertEqual(r.cold.no_candidate, 1)
        r = _router()  # capped at 2: 4 + 2 = 6, a candidate
        _running(r, [8, 4, 9, 9], waiting=[0, 6, 0, 0])
        self.assertEqual(r.route(_ids(1, SHORT), 0, ALL, routed=True), 1)

    def test_queue_guard_keeps_prompts_off_deeper_queues(self):
        r = _router(cold_queue_guard=True)
        _running(r, [8, 5, 6, 9], waiting=[0, 1, 0, 0])
        # Rank 1 scores lowest but queues 1 > 0 on rank 0; rank 2 queues 0.
        self.assertEqual(r.route(_ids(1, SHORT), 0, ALL, routed=True), 2)
        r = _router(cold_queue_guard=True)
        _running(r, [8, 5, 9, 9], waiting=[0, 1, 0, 0])
        self.assertEqual(r.route(_ids(2, SHORT), 0, ALL, routed=True), 0)
        self.assertEqual(r.cold.no_candidate, 1)


def _stream(seed, n=400):
    rng = random.Random(seed)
    prompts, ops = [], []
    for i in range(n):
        if rng.random() < 0.15:
            rows = [
                (rk, rng.randrange(4000), rng.randrange(12), rng.randrange(4))
                for rk in range(4)
            ]
            ops.append(("load", float(i), rows))
            continue
        if prompts and rng.random() < 0.45:
            ids = rng.choice(prompts) + _ids(rng.randrange(10**6), rng.randrange(1, 90))
        else:
            ids = _ids(rng.randrange(10**6), rng.randrange(1, 400))
        prompts.append(ids)
        ops.append(("req", ids, rng.randrange(4), rng.random() < 0.8))
    return ops


def _replay(router, ops):
    out = []
    for op in ops:
        if op[0] == "load":
            router.update(
                [
                    _load(rk, ts=op[1], uncached=u, running=c, waiting=w)
                    for rk, u, c, w in op[2]
                ]
            )
        else:
            out.append(router.route(op[1], op[2], ALL, routed=op[3]))
    return out


class TestColdOffParity(CustomTestCase):
    def test_off_is_the_stock_router(self):
        for seed in range(4):
            ops = _stream(seed)
            base = PromptBacklogRouter(
                num_ranks=4,
                margin=1.0,
                override_routed=True,
                block_tokens=B,
                min_moved_tokens=4 * B,
            )
            off = _router(cold_live=0)
            self.assertEqual(_replay(base, ops), _replay(off, ops))
            self.assertEqual(base.stats, off.stats)
            self.assertEqual(base.backlog, off.backlog)
            self.assertEqual(base.requests, off.requests)
            self.assertEqual(base._ends, off._ends)
            self.assertFalse(hasattr(off, "cold") or hasattr(off, "sent_since"))
            on = _router(cold_live=6)
            _replay(on, ops)
            self.assertGreater(on.cold.moved, 0)  # the streams do exercise it

    def _make(self, env):
        ctl = SimpleNamespace(
            load_balance_method=SimpleNamespace(name="ROUND_ROBIN"),
            max_dp_size=4,
            launch_dp_size=4,
            max_total_num_tokens=1 << 20,
            page_size=64,
        )
        with (
            patch(
                "sglang.srt.runtime_context.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "sglang.srt.runtime_context.get_observability",
                return_value=SimpleNamespace(decode_log_interval=40),
            ),
            patch.dict(
                "os.environ", {"SGLANG_TPU_DP_PROMPT_BACKLOG_MARGIN": "1", **env}
            ),
        ):
            return backlog_hooks.make_router(ctl)

    def test_make_router_reads_the_env(self):
        self.assertEqual(self._make({}).cold_live, 0)
        router = self._make(
            {
                "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_LIVE": "8",
                "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_SLACK_TOKENS": "2048",
            }
        )
        self.assertEqual((router.cold_live, router.cold_slack_tokens), (8, 2048))
        self.assertEqual((router.cold_pending_cap, router.cold_queue_guard), (2, False))
        router = self._make(
            {
                "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_LIVE": "8",
                "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_PENDING_CAP": "-1",
                "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_QUEUE_GUARD": "1",
            }
        )
        self.assertEqual((router.cold_pending_cap, router.cold_queue_guard), (-1, True))


if __name__ == "__main__":
    import unittest

    unittest.main()
