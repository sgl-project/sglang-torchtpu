"""SGLANG_TPU_DSV41_CSA2_PACKED_OPERANDS: the CSA2 bridges read the flag at trace time;
few-head full-T calls above the row cap take the unpacked form."""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41.ops import csa2 as ops_csa2

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class Csa2PackedEngagementTest(CustomTestCase):
    def test_few_heads_large_rows_take_the_unpacked_form(self):
        """32 heads (attention TP2) above 512 rows: unpacked (the packed form's
        staged metadata overflows scoped VMEM at a 16-row query block);
        64 heads and small row counts keep the packed form; flag off stays off."""
        ops_csa2._PACKED_LOGGED.clear()
        flag = tpu_envs.SGLANG_TPU_DSV41_CSA2_PACKED_OPERANDS
        with flag.override(True):
            self.assertFalse(ops_csa2._packed_operands("gathered", 1024, 32))
            self.assertFalse(ops_csa2._packed_operands("gathered", 2048, 32))
            self.assertTrue(ops_csa2._packed_operands("gathered", 512, 32))
            self.assertTrue(ops_csa2._packed_operands("gathered", 24, 32))
            self.assertTrue(ops_csa2._packed_operands("gathered", 1024, 64))
            self.assertTrue(ops_csa2._packed_operands("gathered", 2048, 64))
            self.assertTrue(ops_csa2._packed_operands("gathered", 2048))
        with flag.override(False):
            self.assertFalse(ops_csa2._packed_operands("gathered", 1024, 64))

    def test_attend_gathered_passes_the_head_count(self):
        """The full-T gathered call is the one that overflowed: it must give the
        gate its head count."""
        import inspect

        src = inspect.getsource(ops_csa2._attend_gathered)
        self.assertIn('_packed_operands("gathered", q.shape[0], q.shape[1])', src)


if __name__ == "__main__":
    unittest.main()
