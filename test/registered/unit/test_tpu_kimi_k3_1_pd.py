"""Kimi-K3.1 Raiden P/D recipe (CPU only, no server)."""

import argparse
import sys
import unittest
from copy import deepcopy
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# Keep Bazel's runfiles path instead of following its symlink to the checkout.
ROOT = Path(__file__).absolute().parents[3]
sys.path.insert(0, str(ROOT))

from benchmark.tpu.launch_server import load_recipe, plan_launch  # noqa: E402
from benchmark.tpu.recipe.configs.kimi_k3_1.pd import (  # noqa: E402
    DECODE_CONFIG,
    PREFILL_CONFIG,
    roles,
)
from benchmark.tpu.recipe.configs.kimi_k3_1.server import (  # noqa: E402
    CONFIG as SERVER_CONFIG,
)

RECIPE = "recipe/configs/kimi_k3_1/pd.py"
ROLES = (("prefill", PREFILL_CONFIG), ("decode", DECODE_CONFIG))
# The only server.py settings a role changes.
ROLE_OVERRIDES = {
    "prefill": {"host", "port"},
    "decode": {"host", "port", "disable_radix_cache"},
}


def _server_argv(command):
    """Strip either the Python module launcher or the Bazel executable prefix."""
    start = next(i for i, argument in enumerate(command) if argument.startswith("--"))
    return command[start:]


class TestKimiK31PdRecipe(unittest.TestCase):
    def test_both_engines_serve_the_native_recipe(self):
        """Model, layout, kernels, sizing and kernel flags are server.py's."""
        for name, role in ROLES:
            with self.subTest(role=name):
                args = role["server_args"]
                for key, value in SERVER_CONFIG["server_args"].items():
                    if key not in ROLE_OVERRIDES[name]:
                        self.assertEqual(args[key], value, key)
                env = role["runtime_env"]
                for key, value in SERVER_CONFIG["runtime_env"].items():
                    self.assertEqual(env[key], value, key)
                self.assertEqual(env["SGLANG_TPU_CHECK_RECOMPILATION"], "1")

    def test_roles(self):
        prefill = PREFILL_CONFIG["server_args"]
        decode = DECODE_CONFIG["server_args"]
        self.assertEqual(prefill["disaggregation_mode"], "prefill")
        self.assertEqual(decode["disaggregation_mode"], "decode")
        for args in (prefill, decode):
            # 'raiden' is the deprecated name of tpu-sync.
            self.assertIn(
                args["disaggregation_transfer_backend"], ("tpu-sync", "raiden")
            )
            self.assertEqual(args["sampling_backend"], "pytorch")
            # The warmup request of a disaggregated engine needs its peer.
            self.assertTrue(args["skip_server_warmup"])
        # The prefill keeps server.py's prefix cache; the decode keeps none.
        self.assertFalse(prefill["disable_radix_cache"])
        self.assertTrue(decode["disable_radix_cache"])
        # The split sparse-MLA and KDA state pools have no host copy to back a
        # retracted request up with.
        self.assertEqual(decode["disaggregation_decode_retraction_backup"], "none")
        self.assertNotIn("disaggregation_decode_retraction_backup", prefill)

    def test_a_spec_decode_runs_the_async_result_copy(self):
        """The decode's KV free fence covers draft KV writes only through the
        copied draft tail; server.py itself keeps the copy worker off."""
        self.assertEqual(
            SERVER_CONFIG["runtime_env"]["SGLANG_TPU_ASYNC_COPY_WORKER"], "0"
        )
        server = deepcopy(SERVER_CONFIG)
        server["server_args"]["speculative_algorithm"] = "DFLASH"
        prefill, decode = roles(server)
        self.assertEqual(decode["runtime_env"]["SGLANG_TPU_ASYNC_COPY_WORKER"], "1")
        self.assertEqual(prefill["runtime_env"]["SGLANG_TPU_ASYNC_COPY_WORKER"], "0")
        self.assertEqual(
            DECODE_CONFIG["runtime_env"]["SGLANG_TPU_ASYNC_COPY_WORKER"], "0"
        )

    def test_a_draft_kv_ring_is_built_from_shipped_hidden_rows(self):
        """The TPU spec worker builds a P/D decode's draft KV ring from the
        target hidden rows the prefill ships."""
        server = deepcopy(SERVER_CONFIG)
        server["server_args"]["speculative_algorithm"] = "DFLASH"
        for ring, ships_hidden in (("1", "1"), ("0", None)):
            server["runtime_env"]["SGLANG_TPU_DFLASH_DRAFT_KV_RING"] = ring
            for role in roles(server):
                env = role["runtime_env"]
                self.assertEqual(env["SGLANG_TPU_DFLASH_DRAFT_KV_RING"], ring)
                self.assertEqual(
                    env.get("SGLANG_TPU_PD_DECODE_DRAFT_PREFILL"), ships_hidden
                )

    def test_roles_copy_the_server_config(self):
        server = deepcopy(SERVER_CONFIG)
        prefill, decode = roles(server)
        self.assertEqual(server, SERVER_CONFIG)
        self.assertEqual((prefill, decode), (PREFILL_CONFIG, DECODE_CONFIG))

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
                self.assertEqual(args["attention_backend"], "pallas_tpu_mla_sparse")
                self.assertIsNone(plan.router)
                parser = argparse.ArgumentParser()
                ServerArgs.add_cli_args(parser)
                parser.parse_args(_server_argv(plan.command))


if __name__ == "__main__":
    unittest.main()
