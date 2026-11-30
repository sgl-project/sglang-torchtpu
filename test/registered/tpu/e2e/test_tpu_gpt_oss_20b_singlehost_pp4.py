"""GPT-OSS-20B single-host PP4 x TP1 PR gate.

Four pipeline stages of one device each. Every stage after the first runs its
forward on activations received from the previous stage, which no unit test
does on a TPU device. A greedy needle probe sends requests alone and in shared
batches, including one prompt longer than a prefill chunk, and checks every
code word comes back.

This is the only pipeline-parallel serving test the PR gate runs: pp4_tp2 and
pp4_pcp2 stay disabled until torch_tpu gets standalone process subgroups
(torch_tpu #4387), which one-device stages do not need.
"""

import os
import tempfile
import unittest
from typing import ClassVar
from urllib.parse import urlsplit

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.needle_probe import needle_runner
from sglang.test.tpu import run_model_config
from sglang.test.tpu.utils.launcher_test_case import TPULauncherTestCase
from sglang.test.tpu.utils.server_test_suite import resolve_tpu_model_path

register_tpu_ci(
    est_time=420,
    suite="stage-b-test-tpu-4-v7",
    labels=["singlehost", "gpt-oss-20b", "pp"],
)

MODEL_PATH = resolve_tpu_model_path("openai/gpt-oss-20b")
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:30000")
HEALTH_TIMEOUT = float(os.environ.get("HEALTH_TIMEOUT", "1800"))
SERVER_LOG = os.path.join(tempfile.mkdtemp(prefix="pp4-"), "server.log")
NEEDLE_MAX_NEW_TOKENS = 128
# Raw completions can turn long recall requests into unrelated reasoning. Use
# GPT-OSS's final-answer channel, as the PCP gate does.
NEEDLE_PROMPT_TEMPLATE = (
    "<|start|>user<|message|>{prompt}<|end|>"
    "<|start|>assistant<|channel|>final<|message|>"
)

MODEL_CONFIG = {
    "model": "gpt-oss-20b",
    "test_name": "gpt-oss-20b-pp4",
    "variant": "PP4xTP1",
    "gates": [
        {
            "dataset": "needle",
            "label": "needle-recall",
            "runner": lambda base_url: needle_runner(
                base_url,
                max_new_tokens=NEEDLE_MAX_NEW_TOKENS,
                prompt_template=NEEDLE_PROMPT_TEMPLATE,
            ),
        },
    ],
}


class TestGptOss20bSingleHostPp4(TPULauncherTestCase):
    config_module = "recipe/configs/gpt_oss_20b/pp4.py"
    base_url = BASE_URL
    health_timeout = HEALTH_TIMEOUT
    health_endpoint = "/health_generate"
    log_path = SERVER_LOG
    tag = "gpt-oss-20b-pp4-e2e"
    runtime_envs: ClassVar[dict[str, str | None]] = {
        "MODEL": MODEL_PATH,
        "HOST": urlsplit(BASE_URL).hostname,
        "PORT": str(urlsplit(BASE_URL).port),
    }

    def test_accuracy(self):
        run_model_config(MODEL_CONFIG, base_url=self.base_url)


if __name__ == "__main__":
    unittest.main()
