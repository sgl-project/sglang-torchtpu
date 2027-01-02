"""CPU checks of where the scheduler main-thread pinning hook places threads."""

import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import cpu_pinning

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MAIN_TID = 100
RANK_CPUS = {14, 15, 16, 126, 127, 128}


class TestCpuPinningHook(CustomTestCase):
    def setUp(self):
        for attr in ("_other_cpus", "_result_copy_cpus"):
            patcher = mock.patch.object(cpu_pinning, attr, None)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _run(
        self,
        allowed=RANK_CPUS,
        cpu_count=224,
        enabled=True,
        later_thread=False,
        result_copy_thread=False,
    ):
        placed = {}
        patches = [
            mock.patch.object(
                cpu_pinning.os,
                "sched_getaffinity",
                return_value=set(allowed),
                create=True,
            ),
            mock.patch.object(cpu_pinning.os, "cpu_count", return_value=cpu_count),
            mock.patch.object(
                cpu_pinning.os, "listdir", return_value=["100", "101", "102"]
            ),
            mock.patch.object(
                cpu_pinning.os,
                "sched_setaffinity",
                side_effect=lambda tid, cpus: placed.__setitem__(tid, set(cpus)),
                create=True,
            ),
            mock.patch.object(
                cpu_pinning.threading, "get_native_id", return_value=MAIN_TID
            ),
            mock.patch.object(
                cpu_pinning,
                "_core_of",
                side_effect=lambda c: {c % 112, (c % 112) + 112},
            ),
            mock.patch.object(
                cpu_pinning,
                "_is_result_copy_thread",
                side_effect=lambda tid: tid == "102",
            ),
        ]
        with tpu_envs.SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING.override(enabled):
            for p in patches:
                p.start()
            try:
                cpu_pinning.pin_scheduler_main_thread(object())
                if later_thread:
                    placed.clear()
                    cpu_pinning.keep_off_main_core()
                if result_copy_thread:
                    placed.clear()
                    cpu_pinning.pin_result_copy_thread()
            finally:
                for p in patches:
                    p.stop()
        return placed

    def test_main_and_result_copy_each_get_dedicated_core_on_3plus_cores(self):
        placed = self._run()
        # Pick highest physical cores first so rank 0 stays off boot IRQ CPU 0/1:
        # Core {16, 128}: main thread pinned to 16;
        # Core {15, 127}: reserved for result-copy thread (CPU 15);
        # Core {14, 126}: background/RDMA/gRPC threads.
        self.assertEqual(placed[0], {16})
        self.assertEqual(placed[101], {14, 126})
        self.assertEqual(placed[102], {15})
        self.assertNotIn(MAIN_TID, placed)

    def test_result_copy_thread_gets_reserved_core(self):
        self.assertEqual(self._run(result_copy_thread=True), {0: {15}})

    def test_two_core_rank_falls_back_to_shared_other_core(self):
        placed = self._run(allowed={14, 15, 126, 127})
        self.assertEqual(placed[0], {15})
        self.assertEqual(placed[101], {14, 126})
        self.assertEqual(
            self._run(allowed={14, 15, 126, 127}, result_copy_thread=True),
            {0: {14, 126}},
        )

    def test_thread_started_after_pinning_leaves_the_main_core(self):
        """A thread created by the pinned main thread inherits its single CPU;
        keep_off_main_core moves it to the background threads' CPUs."""
        self.assertEqual(self._run(later_thread=True), {0: {14, 126}})

    def test_later_thread_untouched_without_pinning(self):
        self.assertEqual(self._run(enabled=False, later_thread=True), {})

    def test_off_by_default(self):
        self.assertEqual(self._run(enabled=False), {})

    def test_skipped_without_a_per_rank_cpu_set(self):
        self.assertEqual(self._run(allowed=set(range(224))), {})


if __name__ == "__main__":
    unittest.main()
