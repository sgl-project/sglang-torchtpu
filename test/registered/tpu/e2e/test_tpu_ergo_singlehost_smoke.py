"""Smoke test for single-host TPU serving of Amazon Ergo.

Launches a single-host TPU7x server (tp=8, ep=8) with Ergo (defaulting to dummy
weights so the test fits on one host without downloading the 2.2 TB BF16
checkpoint) and verifies health, model info, and completions endpoints.
"""

import importlib.util
import os
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_tpu_ci(
    est_time=300,
    suite="external-nightly-1host",
    nightly=True,
    labels=["singlehost", "ergo", "smoke"],
)

MODEL = os.environ.get("ERGO_MODEL_PATH", "Amazon-FMR/Ergo-bf16")
LOAD_FORMAT = os.environ.get("ERGO_LOAD_FORMAT", "dummy")


def _skip_if_no_tpu() -> bool:
    try:
        return importlib.util.find_spec("torch_tpu") is None
    except (ImportError, ValueError):
        return True


@unittest.skipIf(_skip_if_no_tpu(), "torch_tpu not available")
class TestTpuErgoSinglehostSmoke(CustomTestCase):
    """Launch a single-host TPU server for Ergo and verify core endpoints."""

    @classmethod
    def setUpClass(cls):
        # setdefault: default to mode B (tpu_oot); callers may still override with tpu.
        os.environ.setdefault("SGLANG_PLATFORM", "tpu_oot")
        cls.model = MODEL
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--dtype",
                "bfloat16",
                "--device",
                "tpu",
                "--load-format",
                LOAD_FORMAT,
                # 4 layers (1 dense + 3 MoE; 3 local SWA + 1 global NoPE) cover
                # the full hybrid architecture within a single TPU7x host's HBM.
                "--json-model-override-args",
                '{"num_hidden_layers": 4}',
                "--grammar-backend",
                "none",
                "--enable-torch-compile",
                "--tp-size",
                "8",
                "--ep-size",
                "8",
                "--page-size",
                "64",
                "--chunked-prefill-size",
                "512",
                "--context-length",
                "1024",
                "--torch-compile-max-bs",
                "1",
                "--tpu-compile-bs",
                "1",
                "--tpu-compile-tokens",
                "64",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_health_endpoint(self):
        resp = requests.get(f"{self.base_url}/health", timeout=30)
        self.assertEqual(resp.status_code, 200)

    def test_model_info(self):
        resp = requests.get(f"{self.base_url}/model_info", timeout=30)
        self.assertEqual(resp.status_code, 200)
        self.assertIn("model_path", resp.json())

    def test_completion_succeeds(self):
        resp = requests.post(
            f"{self.base_url}/v1/completions",
            json={
                "model": self.model,
                "prompt": "Hello",
                "max_tokens": 8,
                "temperature": 0,
            },
            timeout=120,
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertGreater(data["usage"]["completion_tokens"], 0)
        self.assertIn("text", data["choices"][0])


if __name__ == "__main__":
    unittest.main()
