"""End-to-end TP=2 MoE routed-expert capture test for the direct TPU tracer."""

import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import requests

from sglang.srt.state_capturer.routed_experts import (
    extract_routed_experts_from_meta_info,
)
from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)
from sglang_tpu.testing.utils.server_test_suite import resolve_tpu_model_path

# Support the CI runner's `python path/to/test.py` invocation as well as Bazel.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from benchmark.tpu.recipe.configs.config_eval import server_args_to_cli
from benchmark.tpu.recipe.configs.qwen3_0_6b import CONFIG

register_tpu_ci(
    est_time=90,
    suite="stage-b-test-tpu-4-v7",
    labels=["singlehost", "qwen3-30b-a3b", "compile-tracer"],
)

MOE_MODEL = resolve_tpu_model_path("Qwen/Qwen3-30B-A3B-FP8")
# Two of the 48 layers keep load and compile short.
MOE_NUM_LAYERS = 2
MOE_TOP_K = 8


class TestTpuQwen330bA3bSinglehostCompileTracerTp2(CustomTestCase):
    def test_direct_returns_routed_experts_at_tp2(self):
        """Every TP rank serves routed experts, though only rank 0 keeps the capture cache."""
        config = deepcopy(CONFIG)
        config["server_args"]["tpu_compile_tracer"] = "direct"
        config["server_args"].update(
            {
                "tp_size": 2,
                "ep_size": 2,
                # Dummy weights avoid reading all 7 safetensors shards over Filestore
                # for a 2-layer routed-expert shape/uniqueness check.
                "load_format": "dummy",
                "json_model_override_args": {"num_hidden_layers": MOE_NUM_LAYERS},
                "enable_return_routed_experts": True,
            }
        )
        # The helper supplies the model and URL-derived connection flags.
        for name in ("model_path", "host", "port"):
            config["server_args"].pop(name, None)

        log = tempfile.NamedTemporaryFile(mode="w+", suffix=".log")
        self.addCleanup(log.close)
        process = popen_launch_server(
            MOE_MODEL,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=server_args_to_cli(config["server_args"]),
            env=config["runtime_env"],
            return_stdout_stderr=(log, log),
            device="tpu",
        )
        try:
            response = requests.post(
                f"{DEFAULT_URL_FOR_TEST}/v1/completions",
                json={
                    "model": MOE_MODEL,
                    "prompt": "The capital of France is",
                    "max_tokens": 8,
                    "temperature": 0,
                },
                timeout=120,
            )
            self.assertEqual(response.status_code, 200)

            response = requests.post(
                f"{DEFAULT_URL_FOR_TEST}/generate",
                json={
                    "text": "The capital of France is",
                    "sampling_params": {"max_new_tokens": 8, "temperature": 0},
                    "return_routed_experts": True,
                },
                timeout=120,
            )
            self.assertEqual(response.status_code, 200, response.text)
            out = response.json()
            experts = extract_routed_experts_from_meta_info(out).reshape(
                -1, MOE_NUM_LAYERS, MOE_TOP_K
            )
            meta_info = out["meta_info"]
            # The last sampled token never runs through the model.
            num_tokens = meta_info["prompt_tokens"] + meta_info["completion_tokens"] - 1
            self.assertEqual(len(experts), num_tokens)
            # A capture write that never lands leaves zeros, not k distinct experts.
            for token_layer in experts.reshape(-1, MOE_TOP_K).tolist():
                self.assertEqual(len(set(token_layer)), MOE_TOP_K)

            server_info = requests.get(
                f"{DEFAULT_URL_FOR_TEST}/server_info", timeout=30
            ).json()
            state = server_info["internal_states"][0]
            self.assertEqual(state["tpu_compile_tracer"], "direct")
        finally:
            kill_process_tree(process.pid, wait_timeout=30)


if __name__ == "__main__":
    unittest.main()
