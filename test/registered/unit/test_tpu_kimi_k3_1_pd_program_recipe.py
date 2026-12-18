"""Kimi-K3.1 P/D recipe on the megakernel programs (CPU only, no server)."""

import argparse
import importlib
import os
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# Keep Bazel's runfiles path instead of following its symlink to the checkout.
ROOT = Path(__file__).absolute().parents[3]
sys.path.insert(0, str(ROOT))

from benchmark.tpu.launch_server import load_recipe, plan_launch  # noqa: E402

RECIPE = "recipe/configs/kimi_k3_1/pd_program.py"
MODULES = (
    "benchmark.tpu.recipe.configs.kimi_k3_1._program",
    "benchmark.tpu.recipe.configs.kimi_k3_1.colocated_program",
    "benchmark.tpu.recipe.configs.kimi_k3_1.pd_program",
)
# Colocated-only scheduling the roles drop.
DROPPED_ARGS = {"prefill_decode_interval"}
DROPPED_ENV = {"SGLANG_TPU_K3_PROGRAM_PREFILL_WAIT_ROUNDS"}
# The colocated settings a role changes.
ROLE_ARGS = {
    "prefill": {"port"},
    "decode": {"port", "disable_radix_cache", "max_mamba_cache_size"},
}
ROLE_ENV = {"prefill": set(), "decode": {"SGLANG_TPU_K3_PROGRAM_PREFIX_TAILS"}}


def resolve(**env):
    """The colocated recipe and the P/D recipe's modules with exactly ``env``
    for their K3_PROGRAM variables (the recipes read them at import)."""
    base = {k: v for k, v in os.environ.items() if "K3_PROGRAM" not in k}
    with patch.dict(os.environ, {**base, **env}, clear=True):
        modules = [importlib.reload(importlib.import_module(m)) for m in MODULES]
    return modules[1], modules[2]


def _server_argv(command):
    """Strip either the Python module launcher or the Bazel executable prefix."""
    start = next(i for i, argument in enumerate(command) if argument.startswith("--"))
    return command[start:]


class TestKimiK31PdProgramRecipe(unittest.TestCase):
    def setUp(self):
        # reload() re-runs a module in place, so each test resolves its own.
        self.colocated, self.pd = resolve()

    @classmethod
    def tearDownClass(cls):
        with patch.dict(os.environ):
            for name in MODULES:
                importlib.reload(importlib.import_module(name))

    def roles(self):
        return (("prefill", self.pd.PREFILL_CONFIG), ("decode", self.pd.DECODE_CONFIG))

    def test_both_engines_serve_the_colocated_recipe(self):
        """Model, draft, pre-shard, kernel and serving settings are the
        colocated recipe's."""
        colocated = self.colocated.CONFIG
        for name, role in self.roles():
            with self.subTest(role=name):
                args, env = role["server_args"], role["runtime_env"]
                for key, value in colocated["server_args"].items():
                    if key in DROPPED_ARGS:
                        self.assertNotIn(key, args)
                    elif key not in ROLE_ARGS[name]:
                        self.assertEqual(args[key], value, key)
                for key, value in colocated["runtime_env"].items():
                    if key in DROPPED_ENV:
                        self.assertNotIn(key, env)
                    elif key not in ROLE_ENV[name]:
                        self.assertEqual(env[key], value, key)
                self.assertEqual(args["speculative_algorithm"], "K3_PROGRAM")

    def test_roles(self):
        prefill = self.pd.PREFILL_CONFIG["server_args"]
        decode = self.pd.DECODE_CONFIG["server_args"]
        self.assertEqual(prefill["disaggregation_mode"], "prefill")
        self.assertEqual(decode["disaggregation_mode"], "decode")
        for args in (prefill, decode):
            self.assertEqual(args["disaggregation_transfer_backend"], "raiden")
            # The warmup request of a disaggregated engine needs its peer.
            self.assertTrue(args["skip_server_warmup"])
        # The prefill keeps the colocated prefix cache and its tails.
        self.assertFalse(prefill["disable_radix_cache"])
        self.assertEqual(
            self.pd.PREFILL_CONFIG["runtime_env"]["SGLANG_TPU_K3_PROGRAM_PREFIX_TAILS"],
            "32",
        )
        # The decode keeps none: a state slot per running request and one per
        # request arriving, and no tails.
        self.assertTrue(decode["disable_radix_cache"])
        self.assertEqual(decode["max_running_requests"], 4)
        self.assertEqual(decode["max_mamba_cache_size"], 8)
        self.assertEqual(
            self.pd.DECODE_CONFIG["runtime_env"]["SGLANG_TPU_K3_PROGRAM_PREFIX_TAILS"],
            "0",
        )
        # The unified pools have no host copy to back a retracted request up.
        self.assertEqual(decode["disaggregation_decode_retraction_backup"], "none")
        self.assertNotIn("disaggregation_decode_retraction_backup", prefill)

    def test_decode_slots_follow_the_concurrency(self):
        _, pd = resolve(K3_PROGRAM_CONCURRENCY="4")
        decode = pd.DECODE_CONFIG["server_args"]
        self.assertEqual(decode["max_running_requests"], 8)
        self.assertEqual(decode["max_mamba_cache_size"], 16)

    def test_roles_copy_the_colocated_config(self):
        colocated = deepcopy(self.colocated.CONFIG)
        prefill, decode = self.pd.roles(colocated)
        self.assertEqual(colocated, self.colocated.CONFIG)
        self.assertEqual(
            (prefill, decode), (self.pd.PREFILL_CONFIG, self.pd.DECODE_CONFIG)
        )

    def test_each_engine_plans_one_rank_of_a_four_host_server(self):
        from sglang.srt.server_args import ServerArgs

        topology = {"TPU_WORKER_ID": "2", "TPU_WORKER_HOSTNAMES": "h0,h1,h2,h3"}
        for export, role in (
            ("PREFILL_CONFIG", "prefill"),
            ("DECODE_CONFIG", "decode"),
        ):
            with self.subTest(engine=export):
                plan = plan_launch(
                    load_recipe(f"{RECIPE}:{export}"), inherited=topology
                )
                args = plan.config.server_args
                self.assertEqual((args["nnodes"], args["node_rank"]), (4, 2))
                self.assertEqual(args["tp_size"], 32)
                self.assertEqual(args["dist_init_addr"], "h0:10011")
                self.assertEqual(args["disaggregation_mode"], role)
                self.assertEqual(args["speculative_algorithm"], "K3_PROGRAM")
                self.assertIsNone(plan.router)
                parser = argparse.ArgumentParser()
                ServerArgs.add_cli_args(parser)
                parser.parse_args(_server_argv(plan.command))


if __name__ == "__main__":
    unittest.main()
