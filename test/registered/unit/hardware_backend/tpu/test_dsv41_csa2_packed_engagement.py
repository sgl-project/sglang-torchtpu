"""SGLANG_TPU_DSV41_CSA2_PACKED_OPERANDS engagement: the CSA2 bridges read the flag at
trace time and log site=csa2_packed_operands once per (call, rows, used)."""

import unittest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41.ops import csa2 as ops_csa2

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)


class Csa2PackedEngagementTest(CustomTestCase):
    def test_logged_once_per_call_rows_and_setting(self):
        ops_csa2._PACKED_LOGGED.clear()
        flag = tpu_envs.SGLANG_TPU_DSV41_CSA2_PACKED_OPERANDS
        with self.assertLogs(ops_csa2.__name__, "INFO") as logs:
            with flag.override(True):
                self.assertTrue(ops_csa2._packed_operands("swa", 24))
                self.assertTrue(ops_csa2._packed_operands("swa", 24))
                self.assertTrue(ops_csa2._packed_operands("gathered", 24))
            with flag.override(False):
                self.assertFalse(ops_csa2._packed_operands("swa", 24))
        lines = [r for r in logs.output if "site=csa2_packed_operands" in r]
        self.assertEqual(len(lines), 3, lines)
        self.assertIn("call=swa rows=24 used=True", lines[0])
        self.assertIn("call=swa rows=24 used=False", lines[2])


if __name__ == "__main__":
    unittest.main()
