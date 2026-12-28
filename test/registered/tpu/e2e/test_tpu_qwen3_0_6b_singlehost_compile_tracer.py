"""End-to-end tests for the direct TPU compilation tracer.

The smoke test checks that dynamo is the default.
"""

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
    est_time=310,
    suite="stage-b-test-tpu-4-v7",
    labels=["singlehost", "qwen3-0.6b", "compile-tracer"],
)

MODEL = "Qwen/Qwen3-0.6B"
EAGLE3_MODEL = "Qwen/Qwen3-1.7B"
EAGLE3_DRAFT_MODEL = "AngelSlim/Qwen3-1.7B_eagle3"
MOE_MODEL = resolve_tpu_model_path("Qwen/Qwen3-30B-A3B-FP8")
# Two of the 48 layers keep load and compile short.
MOE_NUM_LAYERS = 2
MOE_TOP_K = 8
EAGLE3_SERVER_ARGS = {
    "attention_backend": "pallas_tpu_rpa_v3",
    "speculative_algorithm": "EAGLE3",
    "speculative_draft_model_path": EAGLE3_DRAFT_MODEL,
    "speculative_num_steps": 3,
    "speculative_eagle_topk": 1,
    "speculative_num_draft_tokens": 4,
    "disable_radix_cache": True,
    "context_length": 512,
    "max_total_tokens": 512,
    "max_prefill_tokens": 64,
    "chunked_prefill_size": 64,
    "tpu_compile_tokens": [64],
}
# Logged by TpuEagleWorker (sglang_tpu/eagle_worker_tpu.py) when it serves.
TPU_EAGLE_WORKER_LOG = "Speculative decoding runs TpuEagleWorker"
# Off the plugin spec workers: core's EAGLE driver with TPU draft execution.
CORE_EAGLE_DRIVER_ENV = {
    "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "0",
    "SGLANG_TPU_HOST_PADDING_NO_D2H": "0",
}


class TestTpuQwen306bSinglehostCompileTracer(CustomTestCase):
    def _run_server(
        self,
        *,
        model=MODEL,
        overrides=None,
        env=None,
        expect_speculative_decoding=False,
        check_server=None,
    ):
        config = deepcopy(CONFIG)
        config["runtime_env"].update(env or {})
        config["server_args"]["tpu_compile_tracer"] = "direct"
        config["server_args"].update(overrides or {})
        # The helper supplies the model and URL-derived connection flags.
        for name in ("model_path", "host", "port"):
            config["server_args"].pop(name, None)

        log = tempfile.NamedTemporaryFile(mode="w+", suffix=".log")
        self.addCleanup(log.close)
        process = popen_launch_server(
            model,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=server_args_to_cli(config["server_args"]),
            env=config["runtime_env"],
            return_stdout_stderr=(log, log),
            device="tpu",
        )
        try:
            request_path = "/v1/completions"
            request_json = {
                "model": model,
                "prompt": "The capital of France is",
                "max_tokens": 8,
                "temperature": 0,
            }
            if expect_speculative_decoding:
                request_path = "/generate"
                request_json = {
                    "text": "The capital of France is",
                    "sampling_params": {"max_new_tokens": 16, "temperature": 0},
                }
            response = requests.post(
                f"{DEFAULT_URL_FOR_TEST}{request_path}", json=request_json, timeout=120
            )
            self.assertEqual(response.status_code, 200)
            if expect_speculative_decoding:
                meta_info = response.json()["meta_info"]
                self.assertGreater(meta_info["spec_verify_ct"], 0)
                self.assertGreater(meta_info["spec_num_proposed_drafts"], 0)
                self.assertGreater(meta_info["spec_num_correct_drafts"], 0)
            if check_server is not None:
                check_server()

            server_info = requests.get(
                f"{DEFAULT_URL_FOR_TEST}/server_info", timeout=30
            ).json()
            state = server_info["internal_states"][0]
            self.assertEqual(state["tpu_compile_tracer"], "direct")
            with open(log.name, errors="replace") as f:
                return state, f.read()
        finally:
            kill_process_tree(process.pid, wait_timeout=30)

    def test_direct_bypasses_dynamo_and_aot_autograd(self):
        state, _ = self._run_server()
        self.assertEqual(state["torch_compile_dynamo_frames"], 0)
        self.assertEqual(state["torch_compile_aot_autograd_graphs"], 0)

    def test_direct_returns_routed_experts_at_tp2(self):
        """Every TP rank serves routed experts, though only rank 0 keeps the capture cache."""

        def check_routed_experts():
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

        self._run_server(
            model=MOE_MODEL,
            overrides={
                "tp_size": 2,
                "ep_size": 2,
                "json_model_override_args": {"num_hidden_layers": MOE_NUM_LAYERS},
                "enable_return_routed_experts": True,
            },
            check_server=check_routed_experts,
        )

    def _run_eagle3(self, **kwargs):
        return self._run_server(
            model=EAGLE3_MODEL, expect_speculative_decoding=True, **kwargs
        )

    def test_direct_with_eagle3(self):
        state, log = self._run_eagle3(overrides=EAGLE3_SERVER_ARGS)
        self.assertEqual(state["torch_compile_dynamo_frames"], 0)
        # The default route is the plugin chain worker.
        self.assertNotIn(TPU_EAGLE_WORKER_LOG, log)

    def test_direct_with_eagle3_on_core_eagle_driver(self):
        """The rollback route: TpuEagleWorker, without overlap scheduling."""
        state, log = self._run_eagle3(
            overrides={**EAGLE3_SERVER_ARGS, "disable_overlap_schedule": True},
            env=CORE_EAGLE_DRIVER_ENV,
        )
        self.assertEqual(state["torch_compile_dynamo_frames"], 0)
        self.assertIn(TPU_EAGLE_WORKER_LOG, log)


if __name__ == "__main__":
    unittest.main()
