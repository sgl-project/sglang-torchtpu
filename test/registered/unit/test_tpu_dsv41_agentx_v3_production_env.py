"""DSV4.1 AgentX v3 recipes: PRODUCTION_CONFIG unsets the simulated-acceptance keys (CPU only)."""

import importlib
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmark.tpu.launch_server import plan_launch  # noqa: E402

PACKAGE = "benchmark.tpu.recipe.configs.deepseek_v41_flash_agx"
POINTS = ("c4", "c8", "c16")
ON_DEVICE = "SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE"


def _module(name):
    return importlib.import_module(f"{PACKAGE}.deepseek_v41_flash_agx_v3_{name}")


class TestProductionConfigUnsetsSimulation(unittest.TestCase):
    def setUp(self):
        sim = _module("common").SIM_ACCEPTANCE_ENV
        # The keys PRODUCTION_CONFIG sets to None: everything but the on-device
        # switch, which it only removes (inert without SGLANG_SIMULATE_ACC_LEN).
        self.sim = {k: v for k, v in sim.items() if k != ON_DEVICE}
        self.all_sim = sim

    def test_production_config_carries_none_for_each_sim_key(self):
        for point in POINTS:
            with self.subTest(point=point):
                m = _module(point)
                env = m.PRODUCTION_CONFIG["runtime_env"]
                for key in self.sim:
                    self.assertIn(key, env)
                    self.assertIsNone(env[key], key)
                self.assertNotIn(ON_DEVICE, env)
                # The benchmark CONFIG keeps simulated acceptance on.
                for key, value in self.all_sim.items():
                    self.assertEqual(m.CONFIG["runtime_env"][key], value, key)

    def test_inherited_sim_env_does_not_reach_the_server(self):
        inherited = {key: "inherited" for key in self.sim}
        for point in POINTS:
            with self.subTest(point=point):
                plan = plan_launch(
                    _module(point).PRODUCTION_CONFIG, inherited=inherited
                )
                for key in self.sim:
                    self.assertNotIn(key, plan.env, key)

    def test_production_config_differs_from_config_only_in_sim_keys(self):
        for point in POINTS:
            with self.subTest(point=point):
                m = _module(point)
                self.assertEqual(
                    m.PRODUCTION_CONFIG["server_args"], m.CONFIG["server_args"]
                )
                prod, bench = (
                    m.PRODUCTION_CONFIG["runtime_env"],
                    m.CONFIG["runtime_env"],
                )
                self.assertEqual(
                    {k for k in set(prod) | set(bench) if prod.get(k) != bench.get(k)},
                    set(self.all_sim),
                )

    def test_a_bench_rebind_of_the_simulation_keys_keeps_the_on_device_switch(self):
        """A harness that re-binds SIMULATE_ACC_LEN / METHOD / TOKEN_MODE for a
        benchmark point on top of PRODUCTION_CONFIG, with the on-device switch
        inherited, launches with the same simulation env as CONFIG."""
        rebind = {k: v for k, v in self.all_sim.items() if k != ON_DEVICE}
        for point in POINTS:
            with self.subTest(point=point):
                m = _module(point)
                plan = plan_launch(
                    m.PRODUCTION_CONFIG,
                    inherited={ON_DEVICE: "1"},
                    runtime_envs=rebind,
                )
                bench = plan_launch(m.CONFIG, inherited={})
                for key in self.all_sim:
                    self.assertEqual(plan.env.get(key), bench.env.get(key), key)


if __name__ == "__main__":
    unittest.main()
