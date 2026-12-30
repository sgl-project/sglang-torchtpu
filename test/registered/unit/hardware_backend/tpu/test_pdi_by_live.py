"""pdi keyed on the global live decoder count (SGLANG_TPU_PDI_LIVE_*,
sglang_tpu/hooks/pdi_by_live.py), wrapped around core's real
Scheduler._arm_prefill_decode_interval.

Fixtures use what core's MLP sync puts in global_num_tokens on a decode step:
each rank's batch size, i.e. requests, not verify rows
(scheduler_components/dp_attn.py prepare_mlp_sync_batch_raw)."""

from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.scheduler import Scheduler
from sglang_tpu.envs import envs
from sglang_tpu.hooks import pdi_by_live as h

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

CORE = Scheduler._arm_prefill_decode_interval


def _sched(base=12, mlp_sync=True):
    return SimpleNamespace(
        prefill_decode_interval=base,
        _prefill_decode_interval_remaining=0,
        require_mlp_sync=mlp_sync,
    )


def _batch(extend, global_tokens=None, reqs=0, plan=None):
    return SimpleNamespace(
        is_extend_in_batch=extend,
        forward_mode=SimpleNamespace(is_extend=lambda: extend),
        global_num_tokens=global_tokens,
        reqs=[object()] * reqs,
        mixed_verify=plan,
    )


class TestPdiByLive(CustomTestCase):
    def _run(self, s, batches, t=20, hi=16, lo=10):
        with (
            envs.SGLANG_TPU_PDI_LIVE_THRESHOLD.override(t),
            envs.SGLANG_TPU_PDI_LIVE_HIGH.override(hi),
            envs.SGLANG_TPU_PDI_LIVE_LOW.override(lo),
        ):
            for bt in batches:
                h.arm(CORE, s, bt)
        return s._prefill_decode_interval_remaining

    def test_off_by_default_registers_nothing_and_passes_through(self):
        self.assertEqual(h.hook_specs(), [])
        s = _sched()
        h.arm(CORE, s, _batch(True))
        self.assertEqual(s._prefill_decode_interval_remaining, 12)

    def test_registered_when_on(self):
        with envs.SGLANG_TPU_PDI_LIVE_THRESHOLD.override(20):
            specs = h.hook_specs()
        self.assertEqual(len(specs), 1)
        self.assertTrue(specs[0][0].endswith("Scheduler._arm_prefill_decode_interval"))

    def test_global_count_is_requests_not_rows(self):
        # 32 live requests over 8 ranks reach HIGH at threshold 32.
        s = _sched()
        got = self._run(s, [_batch(False, [4] * 8), _batch(True)], t=32, hi=14)
        self.assertEqual((getattr(s, h._LIVE), got), (32, 14))

    def test_high_at_or_above_threshold(self):
        s = _sched()
        got = self._run(s, [_batch(False, [3, 3, 2, 2, 3, 2, 3, 2]), _batch(True)])
        self.assertEqual((getattr(s, h._LIVE), got), (20, 16))

    def test_low_below_threshold(self):
        s = _sched()
        got = self._run(s, [_batch(False, [1, 1, 2, 0, 1, 0, 3, 1]), _batch(True)])
        self.assertEqual((getattr(s, h._LIVE), got), (9, 10))

    def test_low_zero_keeps_core_interval(self):
        s = _sched()
        self.assertEqual(self._run(s, [_batch(False, [1] * 8), _batch(True)], lo=0), 12)

    def test_before_any_decode_step_uses_low(self):
        self.assertEqual(self._run(_sched(), [_batch(True)]), 10)

    def test_decode_step_leaves_the_countdown_alone(self):
        s = _sched()
        s._prefill_decode_interval_remaining = 7
        self.assertEqual(self._run(s, [_batch(False, [5] * 8)]), 7)

    def test_count_is_not_divided_by_speculative_verify_rows(self):
        # Regression: with 6 verify rows configured, 32 live requests
        # still read as 32, not 5.
        spec = SimpleNamespace(
            speculative_algorithm="DSPARK", speculative_num_draft_tokens=6
        )
        with patch("sglang.srt.runtime_context.get_spec", return_value=spec):
            s = _sched()
            got = self._run(s, [_batch(False, [4] * 8), _batch(True)], t=32, hi=14)
        self.assertEqual((getattr(s, h._LIVE), got), (32, 14))

    def test_mixed_step_updates_the_count_and_re_arms(self):
        # The plan carries the synced verify counts; core re-arms after it.
        s = _sched()
        plan = SimpleNamespace(global_verify_bs=(4, 4, 3, 3, 4, 3, 2, 2))
        got = self._run(s, [_batch(False, [1] * 8), _batch(True, plan=plan)])
        self.assertEqual((getattr(s, h._LIVE), got), (25, 16))

    def test_idle_step_resets_the_count(self):
        # A stale high count must not arm HIGH on the first extend after a drain.
        s = _sched()
        got = self._run(s, [_batch(False, [5] * 8), None, _batch(True)])
        self.assertEqual((getattr(s, h._LIVE), got), (0, 10))

    def test_interval_zero_is_untouched(self):
        s = _sched(base=0)
        self.assertEqual(self._run(s, [_batch(False, [5] * 8), _batch(True)]), 0)

    def test_dp_ranks_agree_from_the_synced_counts(self):
        g = [3, 3, 2, 2, 3, 2, 3, 2]
        a = self._run(_sched(), [_batch(False, g, reqs=3), _batch(True)])
        b = self._run(_sched(), [_batch(False, g, reqs=1), _batch(True)])
        self.assertEqual((a, b), (16, 16))

    def test_extend_keeps_the_last_decode_count(self):
        s = _sched()
        got = self._run(
            s,
            [
                _batch(False, [5] * 8),
                _batch(True, [1024] * 8),
                _batch(True, [1024] * 8),
            ],
        )
        self.assertEqual((getattr(s, h._LIVE), got), (40, 16))

    def test_mlp_sync_without_gathered_counts_keeps_the_last_count(self):
        s = _sched()
        self._run(s, [_batch(False, [5] * 8), _batch(False, None, reqs=1)])
        self.assertEqual(getattr(s, h._LIVE), 40)

    def test_without_mlp_sync_uses_local_requests(self):
        s = _sched(mlp_sync=False)
        got = self._run(s, [_batch(False, None, reqs=25), _batch(True)])
        self.assertEqual((getattr(s, h._LIVE), got), (25, 16))


class TestPdiByLiveLockstepAndHysteresis(CustomTestCase):
    def _arm(self, s, live_per_rank, t=20, hi=16, lo=10, hyst=0, reqs=0):
        """One decode step (synced counts) then one extend re-arm."""
        with (
            envs.SGLANG_TPU_PDI_LIVE_THRESHOLD.override(t),
            envs.SGLANG_TPU_PDI_LIVE_HIGH.override(hi),
            envs.SGLANG_TPU_PDI_LIVE_LOW.override(lo),
            envs.SGLANG_TPU_PDI_LIVE_HYSTERESIS.override(hyst),
            patch.object(h, "_log_rank", return_value=False),
        ):
            h.arm(CORE, s, _batch(False, live_per_rank, reqs=reqs))
            h.arm(CORE, s, _batch(True))
        return s._prefill_decode_interval_remaining

    @staticmethod
    def _g(total):  # spread `total` live requests over 8 ranks
        return [total // 8 + (1 if i < total % 8 else 0) for i in range(8)]

    def test_without_hysteresis_the_state_follows_every_crossing(self):
        s = _sched()
        got = [self._arm(s, self._g(n)) for n in (21, 19, 21, 19)]
        self.assertEqual(got, [16, 10, 16, 10])

    def test_hysteresis_holds_high_until_below_threshold_minus_h(self):
        s = _sched()
        seq = (22, 18, 16, 15, 19, 20)
        got = [self._arm(s, self._g(n), hyst=4) for n in seq]
        # HIGH at 22; stays HIGH at 18 and 16 (>= 20 - 4); LOW at 15; stays LOW at 19; HIGH at 20.
        self.assertEqual(got, [16, 16, 16, 10, 10, 16])

    def test_hysteresis_is_clamped_below_the_threshold(self):
        s = _sched()
        got = [self._arm(s, self._g(n), t=4, hyst=10) for n in (8, 1, 0)]
        # H clamps to 3: live 1 >= 4 - 3 holds HIGH, live 0 < 1 returns to LOW.
        self.assertEqual(got, [16, 16, 10])

    def test_latch_records_the_value_used_at_the_rearm(self):
        s = _sched()
        self._arm(s, self._g(25))
        self.assertEqual(getattr(s, h._LATCH), (25, "high", 16))
        self._arm(s, self._g(7))
        self.assertEqual(getattr(s, h._LATCH), (7, "low", 10))

    def test_sentinel_path_leaves_state_latch_and_stats(self):
        s = _sched()
        self._arm(s, self._g(25))
        before = (
            getattr(s, h._STATE),
            getattr(s, h._LATCH),
            repr(getattr(s, h._STATS)),
        )
        with envs.SGLANG_TPU_PDI_LIVE_THRESHOLD.override(20):
            h.arm(CORE, s, _batch(False, self._g(3)))  # decode: core does not re-arm
        after = (getattr(s, h._STATE), getattr(s, h._LATCH), repr(getattr(s, h._STATS)))
        self.assertEqual(before, after)

    def test_high_then_idle_gap_returns_to_low_with_hysteresis(self):
        s = _sched()
        self._arm(s, self._g(25), hyst=4)
        with (
            envs.SGLANG_TPU_PDI_LIVE_THRESHOLD.override(20),
            envs.SGLANG_TPU_PDI_LIVE_HYSTERESIS.override(4),
        ):
            h.arm(CORE, s, None)  # idle on every rank
        self.assertEqual(self._arm(s, [0] * 8, hyst=4), 10)
        self.assertEqual(getattr(s, h._STATE), "low")

    def test_eight_ranks_stay_in_lockstep_over_a_random_trace(self):
        import random

        rnd = random.Random(0)
        ranks = [_sched() for _ in range(8)]
        for _ in range(300):
            g = [rnd.randint(0, 7) for _ in range(8)]  # the synced per-rank counts
            seen = set()
            for k, s in enumerate(ranks):
                interval = self._arm(s, g, hyst=3, reqs=g[k])  # local views differ
                seen.add((interval, getattr(s, h._STATE), getattr(s, h._LATCH)))
            self.assertEqual(len(seen), 1)

    def test_state_lines_every_n_rearms_on_dp_rank_zero(self):
        s = _sched()
        with (
            envs.SGLANG_TPU_PDI_LIVE_THRESHOLD.override(20),
            envs.SGLANG_TPU_PDI_LIVE_HIGH.override(16),
            envs.SGLANG_TPU_PDI_LIVE_LOW.override(10),
            patch.object(h, "_LOG_EVERY", 2),
            patch.object(h, "_log_rank", return_value=True),
            self.assertLogs(h.logger.name, "INFO") as logs,
        ):
            for n in (25, 5, 25, 25):
                h.arm(CORE, s, _batch(False, self._g(n)))
                h.arm(CORE, s, _batch(True))
        lines = [m for m in logs.output if "[pdi-live]" in m]
        self.assertEqual(len(lines), 2)
        self.assertIn("rearms=4 high=3 low=1 budget_high=48 budget_low=10", lines[-1])

    def test_no_state_lines_off_rank_zero(self):
        s = _sched()
        with (
            envs.SGLANG_TPU_PDI_LIVE_THRESHOLD.override(20),
            patch.object(h, "_LOG_EVERY", 1),
            patch.object(h, "_log_rank", return_value=False),
        ):
            with (
                self.assertNoLogs(h.logger.name, "INFO")
                if hasattr(self, "assertNoLogs")
                else _null()
            ):
                saved, h._logged = h._logged, True  # skip the one-time engagement line
                try:
                    h.arm(CORE, s, _batch(False, self._g(25)))
                    h.arm(CORE, s, _batch(True))
                finally:
                    h._logged = saved


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _mixed(prompt_rows, verify):
    plan = SimpleNamespace(
        global_prompt_rows=tuple(prompt_rows), global_verify_bs=tuple(verify)
    )
    return _batch(True, plan=plan)


class TestPdiCostAware(CustomTestCase):
    """SGLANG_TPU_PDI_COST_AWARE: the LOW interval by the synced prompt-rank
    count of the last two extend passes (16 heavy / 13 light / 14 otherwise)."""

    def _run(self, s, batches, cost=True, t=38, hi=24, lo=14):
        with (
            envs.SGLANG_TPU_PDI_LIVE_THRESHOLD.override(t),
            envs.SGLANG_TPU_PDI_LIVE_HIGH.override(hi),
            envs.SGLANG_TPU_PDI_LIVE_LOW.override(lo),
            envs.SGLANG_TPU_PDI_COST_AWARE.override(cost),
        ):
            out = []
            for bt in batches:
                h.arm(CORE, s, bt)
                out.append(s._prefill_decode_interval_remaining)
        return out

    def test_off_is_plain_low(self):
        s = _sched()
        heavy = _mixed([2048] * 8, [3] * 8)
        got = self._run(s, [heavy, heavy, heavy], cost=False)
        self.assertEqual(got, [14, 14, 14])
        self.assertFalse(hasattr(s, h._RANKS))

    def test_heavy_after_two_heavy_passes(self):
        s = _sched()
        heavy = _mixed([2048] * 6 + [0, 0], [3] * 8)  # 6 prompt ranks, 24 live
        self.assertEqual(self._run(s, [heavy, heavy]), [14, 16])

    def test_light_after_two_light_passes_with_few_live(self):
        s = _sched()
        light = _mixed([512, 0, 0, 0, 0, 0, 900, 0], [2] * 8)  # 2 ranks, 16 live
        self.assertEqual(self._run(s, [light, light]), [14, 13])

    def test_light_needs_few_live(self):
        s = _sched()
        light_busy = _mixed([512, 0, 0, 0, 0, 0, 900, 0], [4] * 8)  # 32 live >= 30
        self.assertEqual(self._run(s, [light_busy, light_busy]), [14, 14])

    def test_mixed_history_is_normal(self):
        s = _sched()
        heavy = _mixed([2048] * 7 + [0], [3] * 8)
        light = _mixed([512, 0, 0, 0, 0, 0, 0, 0], [2] * 8)
        self.assertEqual(self._run(s, [heavy, light, heavy]), [14, 14, 14])

    def test_high_state_is_untouched(self):
        s = _sched()
        heavy_high = _mixed([2048] * 8, [5] * 8)  # 40 live >= 38: HIGH
        self.assertEqual(self._run(s, [heavy_high, heavy_high]), [24, 24])

    def test_pure_extend_counts_ranks_from_global_tokens(self):
        s = _sched()
        ext = _batch(True, [2048, 2048, 2048, 2048, 2048, 2048, 0, 0])
        with patch.object(h, "_mixed_verify_enabled", lambda: True):
            self.assertEqual(self._run(s, [ext, ext]), [14, 16])
        self.assertEqual(getattr(s, h._RANKS), (6, 6))

    def test_decode_steps_do_not_enter_the_history(self):
        s = _sched()
        heavy = _mixed([2048] * 6 + [0, 0], [3] * 8)
        self._run(s, [heavy, _batch(False, [3] * 8), heavy])
        self.assertEqual(getattr(s, h._RANKS), (6, 6))

    def test_ranks_agree_over_a_random_trace(self):
        import random

        rng = random.Random(7)
        trace = []
        for _ in range(300):
            if rng.random() < 0.3:
                rows = [rng.choice([0, 0, 512, 2048]) for _ in range(8)]
                trace.append(_mixed(rows, [rng.randint(0, 6) for _ in range(8)]))
            else:
                trace.append(_batch(False, [rng.randint(0, 6) for _ in range(8)]))
        runs = [self._run(_sched(), trace) for _ in range(3)]
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[1], runs[2])
        self.assertTrue({13, 16} & set(runs[0]))

    def test_state_line_reports_the_cost_interval(self):
        s = _sched()
        heavy = _mixed([2048] * 6 + [0, 0], [3] * 8)
        with (
            patch.object(h, "_LOG_EVERY", 2),
            patch.object(h, "_log_rank", lambda: True),
        ):
            with self.assertLogs(h.logger, level="INFO") as logs:
                self._run(s, [heavy, heavy])
        lines = [m for m in logs.output if "[pdi-live]" in m]
        self.assertTrue(lines)
        self.assertIn("state=low interval=16", lines[-1])
        self.assertTrue(lines[-1].endswith("interval=16"))

    def test_plan_without_prompt_rows_is_not_counted(self):
        """A mixed plan lacking global_prompt_rows never falls back to
        global_num_tokens (it holds verify rows too)."""
        s = _sched()
        bt = _batch(True, [5] * 8, plan=SimpleNamespace(global_verify_bs=(5,) * 8))
        self.assertIsNone(h.prefill_ranks(bt))
        self._run(s, [bt, bt])
        self.assertEqual(getattr(s, h._RANKS, ()), ())

    def test_uncounted_pass_ends_the_streak(self):
        """An uncounted pass neither keeps nor bridges a two-pass streak."""
        s = _sched()
        heavy = _mixed([2048] * 6 + [0, 0], [3] * 8)
        unc = _batch(True, [5] * 8, plan=SimpleNamespace(global_verify_bs=(3,) * 8))
        self.assertEqual(
            self._run(s, [heavy, heavy, unc, unc, heavy, heavy]),
            [14, 16, 14, 14, 14, 16],
        )

    def test_without_mixed_steps_pure_extend_is_not_counted(self):
        """Without mixed steps a decoding rank's batch size shares
        global_num_tokens with prompt rows: the pass is not counted."""
        with patch.object(h, "_mixed_verify_enabled", lambda: False):
            bt = _batch(True, [2048, 3, 3, 3, 3, 3, 3, 3])
            self.assertIsNone(h.prefill_ranks(bt))

    def test_boundaries(self):
        for ranks, live_per_rank, want in (
            (6, 3, 16),
            (5, 3, 14),
            (4, 2, 14),
            (3, 3, 13),  # 24 live < 30
            (3, 4, 14),  # 32 live >= 30
        ):
            with self.subTest(ranks=ranks, live=live_per_rank * 8):
                s = _sched()
                bt = _mixed([2048] * ranks + [0] * (8 - ranks), [live_per_rank] * 8)
                self.assertEqual(self._run(s, [bt, bt])[-1], want)

    def test_live_29_vs_30(self):
        for verify, want in (([4] * 7 + [1], 13), ([4] * 7 + [2], 14)):  # 29 / 30
            s = _sched()
            bt = _mixed([512, 0, 0, 0, 0, 0, 0, 0], verify)
            self.assertEqual(self._run(s, [bt, bt])[-1], want)

    def test_high_to_low_carries_the_history(self):
        s = _sched()
        heavy_high = _mixed([2048] * 8, [5] * 8)  # 40 live: HIGH
        heavy_low = _mixed([2048] * 8, [3] * 8)  # 24 live: LOW, 2 heavy passes
        self.assertEqual(self._run(s, [heavy_high, heavy_low]), [24, 16])

    def test_rank_views_differ_only_locally(self):
        """Each DP rank holds its own local batch but the same gathered plan:
        an idle rank and a prompt rank take the same decision."""
        plan = SimpleNamespace(
            global_prompt_rows=(2048,) * 6 + (0, 0), global_verify_bs=(3,) * 8
        )
        prompt_rank = SimpleNamespace(
            is_extend_in_batch=True,
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            global_num_tokens=[2048 + 18] * 8,
            reqs=[object()] * 4,
            mixed_verify=plan,
        )
        idle_rank = SimpleNamespace(
            is_extend_in_batch=True,
            forward_mode=SimpleNamespace(is_extend=lambda: False),
            global_num_tokens=None,
            reqs=[],
            mixed_verify=plan,
        )
        a = self._run(_sched(), [prompt_rank, prompt_rank])
        b = self._run(_sched(), [idle_rank, idle_rank])
        self.assertEqual(a, b)
        self.assertEqual(a[-1], 16)


if __name__ == "__main__":
    import unittest

    unittest.main()
