"""Qwen3.8-27B MTP on the experimental chain worker serves every request feature.

Grammar, penalties, logit bias, custom logit processors and logprobs (top
included) each run beside plain traffic. Serving freezes compilation after
warmup, so a verify program the warmup missed fails its request.
"""

import os
import tempfile
from pathlib import Path

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.tpu.utils.launcher_test_case import TPULauncherTestCase
from sglang.test.tpu.utils.server_test_suite import resolve_tpu_model_path
from sglang_tpu.testing.spec_request_features import check_spec_request_features

register_tpu_ci(
    est_time=900,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "qwen3.8-27b", "spec", "logprob", "compile", "smoke"],
)

MODEL_PATH = resolve_tpu_model_path("Qwen/Qwen3.8-27B")
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:30000")


class TestQwen38MtpServesRequestFeatures(TPULauncherTestCase):
    config_module = "recipe/configs/qwen3_8_27b/mtp_request_features.py"
    base_url = BASE_URL
    tag = "qwen3-8-27b-mtp-request-features-e2e"
    log_path = str(Path(tempfile.gettempdir()) / "qwen3_8_27b_mtp_features.log")

    @classmethod
    def get_runtime_envs(cls):
        return {**super().get_runtime_envs(), "MODEL": MODEL_PATH}

    def test_request_features_are_served(self):
        self.assertEqual(check_spec_request_features(BASE_URL), [])


if __name__ == "__main__":
    import unittest

    unittest.main()
