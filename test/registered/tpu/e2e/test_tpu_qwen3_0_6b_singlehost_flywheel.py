"""--attention-backend flywheel serves Qwen3-0.6B as RPA v3 does (bf16 KV cache).

Serves the same greedy requests with RPA v3 and then with flywheel on a bf16 KV
cache. Flywheel's tokens must match RPA's up to the first position where RPA's
top-2 logprobs are nearly tied; rounding can flip those. The fp8 KV cache case
lives in test_tpu_qwen3_0_6b_singlehost_flywheel_fp8.py so both run in parallel.
"""

import unittest

from flywheel_base import FlywheelParityTestCase, _skip_if_no_tpu

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=300,
    suite="stage-b-test-tpu-4-v7",
    chips=1,
    labels=["singlehost", "qwen3-0.6b", "accuracy", "flywheel"],
)


@unittest.skipIf(_skip_if_no_tpu(), "torch_tpu not available")
class TestTpuQwen306bSinglehostFlywheel(FlywheelParityTestCase):
    KV_CACHE_DTYPE = "bfloat16"

    def test_greedy_tokens_match_rpa_up_to_a_tie(self):
        self.assert_greedy_tokens_match_rpa_up_to_a_tie()


if __name__ == "__main__":
    unittest.main()
