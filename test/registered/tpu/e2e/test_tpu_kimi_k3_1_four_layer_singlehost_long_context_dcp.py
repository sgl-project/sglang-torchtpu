"""Kimi-K3.1 up to its 1M-token context with decode context parallelism on TPU.

The long-context checks of test_tpu_kimi_k3_1_four_layer_singlehost_long_context.py
on kimi_k3_1/four_layer_long_dcp.py, whose MLA pages and DSA index keys are striped
over the host's eight ranks: at 128K, 512K and 1M tokens the next turn reuses the
cached conversation, and the chunked prefill (each rank's stripe, merged by
log-sum-exp) gives the decoded tokens the logprobs their decode steps gave them.

The striped decode rounds differently from the replicated one (0.08-0.17 nats on
the same tokens), and its greedy tokens flip at top-2 margins up to 0.69.
"""

import unittest

import test_tpu_kimi_k3_1_four_layer_singlehost_long_context as long_context

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=2400,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "kimi-k3.1", "long-context", "dcp"],
)


class TestKimiK31FourLayerLongContextDcp(long_context.TestKimiK31FourLayerLongContext):
    config_module = "recipe/configs/kimi_k3_1/four_layer_long_dcp.py"
    near_tie_nats = 0.75


if __name__ == "__main__":
    unittest.main()
