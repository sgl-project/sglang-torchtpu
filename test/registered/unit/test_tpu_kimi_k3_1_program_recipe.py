"""Kimi-K3.1 colocated program recipe: its defaults, the environment variables
that change them, and the worker's simulated-acceptance warning (CPU only, no
server)."""

import importlib
import os
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

MODULES = (
    "benchmark.tpu.recipe.configs.kimi_k3_1._program",
    "benchmark.tpu.recipe.configs.kimi_k3_1.colocated_program",
)
RELEASED_CURVE = "7:4.16,3:3.08,1:1.86"


def resolve(**env):
    """The K3.1 colocated recipe's CONFIG with exactly ``env`` for its
    K3_PROGRAM variables (the recipe reads them at import)."""
    base = {k: v for k, v in os.environ.items() if "K3_PROGRAM" not in k}
    with patch.dict(os.environ, {**base, **env}, clear=True):
        for name in MODULES:
            module = importlib.reload(importlib.import_module(name))
        return deepcopy(module.CONFIG)


class TestKimiK31ColocatedProgramRecipe(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        with patch.dict(os.environ):
            for name in MODULES:
                importlib.reload(importlib.import_module(name))

    def program(self):
        return importlib.import_module(MODULES[0])

    def test_defaults_serve_concurrency_one(self):
        config = resolve()
        args, env = config["server_args"], config["runtime_env"]
        self.assertEqual(args["max_running_requests"], 4)
        # 32 KDA checkpoints + two state slots per running request.
        self.assertEqual(args["max_mamba_cache_size"], 40)
        self.assertEqual(env["SGLANG_TPU_K3_PROGRAM_PREFIX_TAILS"], "32")
        self.assertEqual(
            env["SGLANG_TPU_KIMI_TOKENIZER_SEGMENT_CACHE_TOKENS"], "8000000"
        )
        self.assertEqual(env["SGLANG_TPU_K3_PROGRAM_PREFILL_WAIT_ROUNDS"], "150")
        self.assertEqual(env["SGLANG_TPU_K3_PROGRAM_OPT_OVERLAP"], "1")
        self.assertEqual(env["SGLANG_TPU_K3_PROGRAM_OPT_HOST_BOOKKEEPING"], "1")
        for name in (
            "SGLANG_TPU_KIMI_TOKENIZER_IDS_ARRAY",
            "SGLANG_TPU_KIMI_TOKENIZER_OPT_ARRAY_VOCAB_CHECK",
            "SGLANG_TPU_OPT_RADIX_BYTES_CHILD_KEYS",
        ):
            self.assertEqual(env[name], "1", name)
        self.assertEqual(env["SGLANG_TPU_K3_PROGRAM_PRESHARDED"], "/presharded-k31")
        self.assertIn("--xla_tpu_dvfs_p_state=7", env["LIBTPU_INIT_ARGS"].split())
        self.assertEqual(
            (args["page_size"], args["chunked_prefill_size"], args["context_length"]),
            (16384, 16384, 1 << 20),
        )
        self.assertEqual(args["kv_cache_dtype"], "fp8_e4m3")
        # K3_PROGRAM_CONCURRENCY sizes the engine: twice the running requests,
        # eight checkpoints and three tails a session.
        config = resolve(K3_PROGRAM_CONCURRENCY="4")
        self.assertEqual(config["server_args"]["max_running_requests"], 8)
        self.assertEqual(config["server_args"]["max_mamba_cache_size"], 48)
        self.assertEqual(
            config["runtime_env"]["SGLANG_TPU_K3_PROGRAM_PREFIX_TAILS"], "12"
        )

    def test_agentx_server_settings(self):
        config = resolve()
        args = config["server_args"]
        self.assertEqual(args["model_path"], "moonshotai/Kimi-K3.1-Pro")
        self.assertEqual(args["speculative_algorithm"], "K3_PROGRAM")
        # The draft id carries its pinned revision.
        self.assertNotIn("speculative_draft_model_revision", args)
        self.assertEqual(
            config["runtime_env"]["SGLANG_TPU_K3_PROGRAM_DRAFT"],
            "Inferact/Kimi-K3.1-Pro-DSpark@e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f",
        )
        self.assertTrue(args["enable_metrics"])
        self.assertNotIn("reasoning_parser", args)
        self.assertNotIn("tool_call_parser", args)

    def test_simulated_acceptance_is_opt_in(self):
        env = resolve()["runtime_env"]
        self.assertEqual(env["SGLANG_TPU_K3_PROGRAM_SIMULATE_ACC_LENGTHS"], "")
        lengths = "7:4.0,3:3.0"
        env = resolve(K3_PROGRAM_SIMULATE_ACC_LENGTHS=lengths)["runtime_env"]
        self.assertEqual(env["SGLANG_TPU_K3_PROGRAM_SIMULATE_ACC_LENGTHS"], lengths)
        # "curve": the draft's InferenceX curve.
        env = resolve(K3_PROGRAM_SIMULATE_ACC_LENGTHS="curve")["runtime_env"]
        self.assertEqual(
            env["SGLANG_TPU_K3_PROGRAM_SIMULATE_ACC_LENGTHS"], RELEASED_CURVE
        )
        self.assertEqual(self.program().ACC_LENGTHS, RELEASED_CURVE)

    def test_environment_overrides(self):
        config = resolve(
            K3_PROGRAM_PREFILL_WAIT="0",
            K3_PROGRAM_LIBTPU_EXTRA="",
            K3_PROGRAM_OVERLAP="0",
            SGLANG_TPU_K3_PROGRAM_OPT_HOST_BOOKKEEPING="0",
        )
        env = config["runtime_env"]
        self.assertEqual(env["SGLANG_TPU_K3_PROGRAM_PREFILL_WAIT_ROUNDS"], "0")
        self.assertNotIn("xla_tpu_dvfs_p_state", env["LIBTPU_INIT_ARGS"])
        self.assertEqual(env["SGLANG_TPU_K3_PROGRAM_OPT_OVERLAP"], "0")
        self.assertEqual(env["SGLANG_TPU_K3_PROGRAM_OPT_HOST_BOOKKEEPING"], "0")
        env = resolve(K3_PROGRAM_LIBTPU_EXTRA="--xla_tpu_dvfs_p_state=5")["runtime_env"]
        flags = env["LIBTPU_INIT_ARGS"].split()
        self.assertIn("--xla_tpu_dvfs_p_state=5", flags)
        self.assertNotIn("--xla_tpu_dvfs_p_state=7", flags)


class TestSimulatedAcceptanceWarning(unittest.TestCase):
    def config(self, role, lengths):
        from sglang_tpu.k3_programs import sglang_config

        return sglang_config.engine_config(
            role=role,
            max_running_requests=4,
            context_length=1 << 20,
            chunked_prefill_size=16384,
            kv_cache_dtype="fp8_e4m3",
            speculative_tokens=7 if role == "decode" else 0,
            schedule=((1, 1, 7), (2, 16, 3), (17, 64, 0)),
            simulate_acc_lengths=lengths,
        )

    def test_names_each_width_rates(self):
        from sglang_tpu.k3_programs.sglang_config import simulated_acceptance_warning

        lengths = {7: 3.69, 3: 2.88, 1: 1.82}
        warning = simulated_acceptance_warning(self.config("decode", lengths))
        self.assertIn("SGLANG_TPU_K3_PROGRAM_SIMULATE_ACC_LENGTHS", warning)
        self.assertIn(
            "7 drafts: mean length 3.69, rates [1.0, 1.0, 0.69, 0.0, 0.0, 0.0, 0.0]",
            warning,
        )
        self.assertIn("3 drafts: mean length 2.88, rates [1.0, 0.88, 0.0]", warning)
        self.assertIn("not the model's", warning)
        # Verifying for real, or a role that does not verify: no warning.
        self.assertIsNone(simulated_acceptance_warning(self.config("decode", None)))
        self.assertIsNone(simulated_acceptance_warning(self.config("prefill", lengths)))


if __name__ == "__main__":
    unittest.main()
