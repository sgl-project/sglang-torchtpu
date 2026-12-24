"""Kimi-K3.1 DFlash recipe (CPU only, no server)."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmark.tpu.launch_server import load_recipe  # noqa: E402
from benchmark.tpu.recipe.configs.kimi_k3_1 import dflash  # noqa: E402
from benchmark.tpu.recipe.configs.kimi_k3_1.server import (  # noqa: E402
    CONFIG as SERVER_CONFIG,
)

MODULE = "recipe/configs/kimi_k3_1/dflash.py"


class TestKimiK31Dflash(unittest.TestCase):
    def test_block_and_buckets_follow_the_concurrency(self):
        for n, block, buckets in (
            (1, 8, [1]),
            (4, 8, [1, 2, 4]),
            (8, 6, [1, 2, 4, 8]),
            (12, 6, [1, 2, 4, 8, 12]),
            (16, 5, [1, 2, 4, 8, 16]),
            (64, 5, [1, 2, 4, 8, 16, 32, 64]),
        ):
            with self.subTest(concurrency=n):
                args = load_recipe(MODULE, n)["server_args"]
                self.assertEqual(args["speculative_num_draft_tokens"], block)
                self.assertEqual(args["tpu_compile_bs"], buckets)
                self.assertEqual(args["max_running_requests"], n)
                self.assertEqual(args["torch_compile_max_bs"], n)
        with self.assertRaises(ValueError):
            dflash.get_config(dflash.MAX_CONCURRENCY + 1)

    def test_server_recipe_plus_the_cookbook_dflash_flags(self):
        config = load_recipe(MODULE)
        self.assertEqual(config, dflash.get_config(16))
        args, server_args = config["server_args"], SERVER_CONFIG["server_args"]
        changed = {name for name in args if args[name] != server_args.get(name)}
        self.assertEqual(
            changed,
            {
                "max_running_requests",
                "torch_compile_max_bs",
                "tpu_compile_bs",
                "speculative_algorithm",
                "speculative_draft_model_path",
                "speculative_num_draft_tokens",
                "speculative_draft_attention_backend",
                "speculative_draft_kv_cache_dtype",
            },
        )
        self.assertEqual(args["speculative_algorithm"], "DFLASH")
        self.assertEqual(
            args["speculative_draft_attention_backend"], "pallas_tpu_rpa_v3"
        )
        env = config["runtime_env"]
        for name, value in SERVER_CONFIG["runtime_env"].items():
            self.assertEqual(env[name], value, name)
        self.assertEqual(env["SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER"], "1")
        self.assertEqual(env["SGLANG_RAGGED_VERIFY_MODE"], "static")
        self.assertEqual(env["SGLANG_TPU_DFLASH_DRAFT_KV_RING"], "1")

    def test_a_host_kv_tier_turns_the_async_copy_worker_on(self):
        hicache = deepcopy(SERVER_CONFIG)
        hicache["server_args"]["enable_hierarchical_cache"] = True
        env = dflash.with_dflash(hicache, 4)["runtime_env"]
        self.assertEqual(env["SGLANG_TPU_ASYNC_COPY_WORKER"], "1")
        env = dflash.with_dflash(SERVER_CONFIG, 4)["runtime_env"]
        self.assertEqual(env["SGLANG_TPU_ASYNC_COPY_WORKER"], "0")

    def test_a_dcp_target_turns_dcp_verify_on(self):
        dcp = deepcopy(SERVER_CONFIG)
        dcp["server_args"]["dcp_size"] = 8
        env = dflash.with_dflash(dcp, 4)["runtime_env"]
        self.assertEqual(env["SGLANG_TPU_DCP_SPEC_VERIFY"], "1")
        env = dflash.with_dflash(SERVER_CONFIG, 4)["runtime_env"]
        self.assertNotIn("SGLANG_TPU_DCP_SPEC_VERIFY", env)


if __name__ == "__main__":
    unittest.main()
