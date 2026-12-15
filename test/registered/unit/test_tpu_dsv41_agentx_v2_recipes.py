"""DSV4.1 AgentX v2 reproduction recipes carry their source Perf Lab trial's settings (CPU only)."""

import importlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
RECIPE_DIR = ROOT / "benchmark/tpu/recipe/configs/deepseek_v41_flash_agx"
sys.path.insert(0, str(RECIPE_DIR))

import agentx_v2_check as check  # noqa: E402

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx import (  # noqa: E402
    deepseek_v41_flash_agx_v2_common as common,
)

TRIALS = json.loads(check.TRIALS_JSON.read_text())["trials"]


def _recipe(name):
    return importlib.import_module(f"{check.PACKAGE}.{name}")


def _trial_env(conf):
    return {
        k: v
        for k, v in conf.items()
        if k.startswith("SGLANG_") and not (k in check.EMPTY_IS_UNSET and v == "")
    }


def _has_commit(sha):
    return (
        subprocess.run(
            ["git", "-C", str(ROOT), "cat-file", "-e", f"{sha}^{{commit}}"],
            capture_output=True,
        ).returncode
        == 0
    )


class TestAgentxV2Recipes(unittest.TestCase):
    def test_every_recipe_file_is_checked(self):
        on_disk = {
            p.stem for p in RECIPE_DIR.glob("deepseek_v41_flash_agx_v2_c*.py")
        } - {common.__name__.rsplit(".", 1)[1]}
        self.assertEqual(on_disk, set(check.RECIPES))

    def test_recipe_carries_its_trial_overrides(self):
        # The trial's env and SERVER_ARGS_PATCH as recorded (agentx_v2_trials.json), without git history.
        for name in check.RECIPES:
            with self.subTest(recipe=name):
                mod = _recipe(name)
                conf = TRIALS[mod.SOURCE["trial"]]["config"]
                self.assertEqual(mod.ENV, _trial_env(conf))
                self.assertEqual(mod.SERVER_ARGS, json.loads(conf["SERVER_ARGS_PATCH"]))
                self.assertEqual(mod.KIT_SETTINGS["CPU_PIN"], conf["CPU_PIN"])
                self.assertEqual(mod.SOURCE["tree"], conf["TREE"])
                self.assertEqual(str(mod.SOURCE["concurrency"]), conf["CONCS"])
                env = mod.CONFIG["runtime_env"]
                for key, value in {**mod.ENV, **common.SIM_ACCEPTANCE_ENV}.items():
                    self.assertEqual(env[key], value, key)
                for key, value in mod.SERVER_ARGS.items():
                    self.assertEqual(mod.CONFIG["server_args"][key], value, key)

    def test_tree_logic_switches(self):
        # The switches for logic the trial trees ran unconditionally: the check's
        # list is the recipes' V2_LOGIC_ENV, and every v2 recipe (and the layout-2
        # c16 / c32 recipes) sets all of them.
        from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_layout2_wide_env import (
            V2_LOGIC_ENV,
        )

        self.assertEqual(check.TREE_LOGIC_ENV, V2_LOGIC_ENV)
        names = check.RECIPES + (
            "deepseek_v41_flash_dspark_c16",
            "deepseek_v41_flash_dspark_c32",
            "deepseek_v41_flash_layout2_c16",
            "deepseek_v41_flash_layout2_c32",
        )
        for name in names:
            with self.subTest(recipe=name):
                env = _recipe(name).CONFIG["runtime_env"]
                for key, value in V2_LOGIC_ENV.items():
                    self.assertEqual(env.get(key), value, key)

    def test_tree_logic_diff_flags_a_missing_switch(self):
        env = {**check.TREE_LOGIC_ENV, "OTHER": "x"}
        actual = {"runtime_env": dict(env)}
        self.assertEqual(check.tree_logic_diff(actual), [])
        self.assertEqual(actual["runtime_env"], {"OTHER": "x"})
        key = next(iter(check.TREE_LOGIC_ENV))
        env.pop(key)
        lines = check.tree_logic_diff({"runtime_env": env})
        self.assertEqual(len(lines), 1)
        self.assertIn(key, lines[0])

    def test_renders_match_the_trials(self):
        commits = {t["tree_commit"] for t in TRIALS.values()}
        missing = [c for c in commits if not _has_commit(c)]
        if missing:
            self.skipTest(f"trial tree commits not in this clone: {missing}")
        self.assertEqual(check.check(verbose=False), 0)


if __name__ == "__main__":
    sys.exit(unittest.main())
