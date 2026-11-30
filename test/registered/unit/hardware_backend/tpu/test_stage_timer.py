"""Per-request host stage timestamps (sglang_tpu/stage_timer.py,
hooks/stage_timer.py): stamped once per stage, carried from the HTTP process
on the request's time_stats, logged once on TP0 at the first window."""

import asyncio
import logging
import pickle
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import stage_timer
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import stage_timer as hooks

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _clock():
    """A fake clock: each call one ns later."""
    ticks = iter(range(1_000, 10_000_000))
    return mock.patch.object(stage_timer, "now", lambda: next(ticks))


class StageTimerCase(CustomTestCase):
    def setUp(self):
        stage_timer._by_rid.clear()
        self._on = stage_timer.ON
        stage_timer.set_enabled(True)

    def tearDown(self):
        stage_timer._by_rid.clear()
        stage_timer.set_enabled(self._on)


class TestStamps(StageTimerCase):
    def test_first_stamp_wins_and_one_line_on_rank_zero(self):
        with _clock():
            stage_timer.mark("a", "admitted")
            stage_timer.mark("a", "admitted")  # a later chunk
            stage_timer.adopt("a", {"http_body": 5, "admitted": 7})
            stage_timer.mark(None, "r2t")
            with self.assertLogs(stage_timer.logger, logging.INFO) as logs:
                stage_timer.dispatched(["a"], rank=0)
                stage_timer.dispatched(["a"], rank=0)  # a second window: nothing
        self.assertEqual(len(logs.records), 1)
        line = logs.records[0].getMessage()
        self.assertTrue(line.startswith("K3 stage ns: a "))
        self.assertIn("http_body=5 ", line)
        self.assertIn("admitted=1000 ", line)  # the first stamp, not the carried 7
        self.assertIn("parsed=- ", line)
        self.assertNotIn("a", stage_timer._by_rid)

    def test_other_ranks_forget_without_logging(self):
        stage_timer.mark("b", "sched_recv")
        with mock.patch.object(stage_timer.logger, "info") as info:
            stage_timer.dispatched(["b", "unknown"], rank=3)
        info.assert_not_called()
        self.assertEqual(len(stage_timer._by_rid), 0)

    def test_requests_that_never_dispatch_do_not_accumulate(self):
        with mock.patch.object(stage_timer, "MAX_TRACKED", 3):
            for i in range(10):
                stage_timer.mark(f"r{i}", "sched_recv")
        self.assertEqual(list(stage_timer._by_rid), ["r7", "r8", "r9"])


class TestMiddleware(StageTimerCase):
    def _run(self, path, chunks):
        seen = {}
        messages = [
            {"type": "http.request", "body": c, "more_body": i < len(chunks) - 1}
            for i, c in enumerate(chunks)
        ]

        async def receive():
            return messages.pop(0)

        async def app(scope, receive_, send):
            while True:
                message = await receive_()
                if not message.get("more_body"):
                    break
            seen["stamps"] = stage_timer.current()
            hooks.stamp_parsed()
            seen["parsed"] = dict(stage_timer.current() or {})

        middleware = stage_timer.StageTimerMiddleware(app)
        with _clock():
            asyncio.run(middleware({"type": "http", "path": path}, receive, None))
        return seen

    def test_the_last_body_chunk_and_the_handler_stamps(self):
        seen = self._run("/v1/chat/completions", [b"{", b"}"])
        self.assertEqual(seen["stamps"]["http_body"], 1000)
        self.assertEqual(seen["parsed"], {"http_body": 1000, "parsed": 1001})
        # Outside the request the context is clear again.
        self.assertIsNone(stage_timer.current())

    def test_other_paths_pass_through(self):
        seen = self._run("/metrics", [b""])
        self.assertIsNone(seen["stamps"])
        self.assertEqual(seen["parsed"], {})


class TestCarry(StageTimerCase):
    def _stats(self):
        from sglang.srt.observability.req_time_stats import APIServerReqTimeStats

        return APIServerReqTimeStats()

    def _round_trip(self, time_stats):
        """Pickle as the registered AROUND hooks wrap the state methods."""
        from sglang.srt.observability.req_time_stats import ReqTimeStatsBase

        get, set_ = ReqTimeStatsBase.__getstate__, ReqTimeStatsBase.__setstate__
        with (
            mock.patch.object(
                ReqTimeStatsBase,
                "__getstate__",
                lambda self: hooks.carry_getstate(get, self),
            ),
            mock.patch.object(
                ReqTimeStatsBase,
                "__setstate__",
                lambda self, state: hooks.carry_setstate(set_, self, state),
            ),
        ):
            return pickle.loads(pickle.dumps(time_stats))

    def test_time_stats_carry_the_http_stages(self):
        time_stats = self._stats()
        obj = SimpleNamespace(time_stats=time_stats)
        token = stage_timer._CURRENT.set({"http_body": 1, "parsed": 2})
        try:
            with _clock():
                hooks.stamp_rendered("result")
                self.assertIs(hooks.attach_stamps(obj, "manager"), obj)
        finally:
            stage_timer._CURRENT.reset(token)
        # The send comes later, outside the handler's context.
        with mock.patch.object(stage_timer, "now", return_value=1001):
            hooks.stamp_sent(time_stats)
        carried = getattr(self._round_trip(time_stats), stage_timer.CARRY_ATTR)
        self.assertEqual(
            carried, {"http_body": 1, "parsed": 2, "rendered": 1000, "sent": 1001}
        )
        # Without the attribute the state is sglang's own.
        plain = self._round_trip(self._stats())
        self.assertFalse(hasattr(plain, stage_timer.CARRY_ATTR))

    def test_outside_an_http_request_nothing_is_attached(self):
        time_stats = self._stats()
        hooks.attach_stamps(SimpleNamespace(time_stats=time_stats))
        hooks.attach_stamps(SimpleNamespace(time_stats=None))
        hooks.stamp_sent(time_stats)
        self.assertFalse(hasattr(time_stats, stage_timer.CARRY_ATTR))


class TestSchedulerStages(StageTimerCase):
    def test_one_line_with_every_stage_in_order(self):
        carried = SimpleNamespace(
            **{stage_timer.CARRY_ATTR: {"http_body": 10, "parsed": 11, "rendered": 12}}
        )
        carried._k3_stage_ns["sent"] = 13
        req = SimpleNamespace(rid="r1")
        batch = SimpleNamespace(reqs=[req])
        with _clock():
            hooks.stamp_sched_recv("scheduler", SimpleNamespace(rid="r1"))
            hooks.adopt_carried(None, req, "r1", time_stats=carried)
            hooks.stamp_prefix_match(None, req)
            self.assertIs(hooks.stamp_admitted(batch, "cls", [req]), batch)
            hooks.stamp_req_to_token(None, batch)
            hooks.stamp_req_to_token(None, batch)  # the next chunk
            stage_timer.mark("r1", "page_starts")
            with self.assertLogs(stage_timer.logger, logging.INFO) as logs:
                stage_timer.dispatched(["r1"], rank=0)
        fields = dict(
            item.split("=") for item in logs.records[0].getMessage().split()[4:]
        )
        self.assertEqual(list(fields), list(stage_timer.STAGES))
        values = [int(fields[stage]) for stage in stage_timer.STAGES]
        self.assertEqual(values, sorted(values))
        self.assertEqual(values[:4], [10, 11, 12, 13])

    def test_hooks_only_when_enabled(self):
        stage_timer.set_enabled(False)
        self.assertEqual(hooks.hook_specs(), [])
        stage_timer.set_enabled(True)
        targets = [target for target, _, _ in hooks.hook_specs()]
        self.assertEqual(len(targets), 12)
        self.assertIn(
            "sglang.srt.managers.schedule_batch.ScheduleBatch.prepare_for_extend",
            targets,
        )

    def test_the_env_switch(self):
        with tpu_envs.SGLANG_TPU_STAGE_TIMER.override(True):
            self.assertTrue(stage_timer._env_enabled())
        with tpu_envs.SGLANG_TPU_STAGE_TIMER.override(False):
            self.assertFalse(stage_timer._env_enabled())


if __name__ == "__main__":
    unittest.main()
