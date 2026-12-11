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


if __name__ == "__main__":
    import unittest

    unittest.main()
