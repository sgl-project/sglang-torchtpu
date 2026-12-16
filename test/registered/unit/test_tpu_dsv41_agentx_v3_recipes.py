"""DSV4.1 AgentX v3 reproduction recipes carry their source Perf Lab trial's settings (CPU only)."""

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

import agentx_v3_check as check  # noqa: E402

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx import (  # noqa: E402
    deepseek_v41_flash_agx_v3_common as common,
)

TRIALS = json.loads(check.TRIALS_JSON.read_text())["trials"]
DEFAULTS = (
    "deepseek_v41_flash_agx_v3_c4",
    "deepseek_v41_flash_agx_v3_c8",
    "deepseek_v41_flash_agx_v3_c16",
)
OPT_IN_KEYS = (
    "SGLANG_OPT_STREAM_BEFORE_RETIRE",
    "SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT",
)


def _recipe(name):
    return importlib.import_module(f"{check.PACKAGE}.{name}")


def _trial_env(conf):
    return {k: v for k, v in conf.items() if k.startswith("SGLANG_")}


def _has_object(sha):
    return (
        subprocess.run(
            ["git", "-C", str(ROOT), "cat-file", "-e", sha],
            capture_output=True,
        ).returncode
        == 0
    )


class TestAgentxV3Recipes(unittest.TestCase):
    def test_every_recipe_file_is_checked(self):
        on_disk = {
            p.stem for p in RECIPE_DIR.glob("deepseek_v41_flash_agx_v3_c*.py")
        } - {common.__name__.rsplit(".", 1)[1]}
        self.assertEqual(on_disk, set(check.RECIPES))

    def test_recipe_carries_its_trial_overrides(self):
        # The trial's env, SERVER_ARGS_PATCH and kit settings as recorded (agentx_v3_trials.json), without git history.
        for name in check.RECIPES:
            with self.subTest(recipe=name):
                mod = _recipe(name)
                conf = TRIALS[mod.SOURCE["trial"]]["config"]
                self.assertEqual(mod.ENV, _trial_env(conf))
                self.assertEqual(mod.SERVER_ARGS, json.loads(conf["SERVER_ARGS_PATCH"]))
                kit = {
                    k: v
                    for k, v in conf.items()
                    if not k.startswith("SGLANG_") and k not in check.TRIAL_KEYS
                }
                self.assertEqual(mod.KIT_SETTINGS, kit)
                self.assertEqual(mod.SOURCE["tree"], conf["TREE"])
                self.assertEqual(str(mod.SOURCE["concurrency"]), conf["CONCS"])
                env = mod.CONFIG["runtime_env"]
                for key, value in {**mod.ENV, **common.SIM_ACCEPTANCE_ENV}.items():
                    self.assertEqual(env[key], value, key)
                for key, value in mod.SERVER_ARGS.items():
                    self.assertEqual(mod.CONFIG["server_args"][key], value, key)

    def test_v3_env_is_v2_c4_default_plus_fp8(self):
        # r15n-m is the v2 c4 default's env; FP8 Engram is the fp8_engram module's keys and the empty table dir.
        from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx import (
            deepseek_v41_flash_agx_v2_c4_r15n_m as v2_c4,
        )
        from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx import (
            deepseek_v41_flash_fp8_engram as fp8,
        )

        self.assertEqual({**common.R11X_ENV, **common.R15N_M_ENV}, v2_c4.ENV)
        self.assertEqual(
            common.FP8_ENV,
            {
                **fp8.FP8_ENGRAM_RUNTIME_ENV,
                **fp8.LAYOUT2_FP8_ENV,
                "SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR": "",
            },
        )
        for name in check.RECIPES:
            with self.subTest(recipe=name):
                mod = _recipe(name)
                server_args = mod.CONFIG["server_args"]
                quant = json.loads(server_args["json_model_override_args"])[
                    "quantization_config"
                ]
                self.assertNotIn("engram_embed_quant", quant)
                self.assertEqual(server_args["mem_fraction_static"], 0.87)
                self.assertEqual(server_args["prefill_max_requests"], 4)

    def test_defaults_leave_the_opt_ins_off(self):
        for name in DEFAULTS:
            with self.subTest(recipe=name):
                env = _recipe(name).CONFIG["runtime_env"]
                for key in OPT_IN_KEYS:
                    self.assertNotIn(key, env)
                self.assertEqual(env["SGLANG_TPU_DSV41_ENGRAM_HBM"], "all")
                self.assertEqual(env["SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE"], "1")

    def test_kit_diff_flags_a_kit_setting(self):
        name = "deepseek_v41_flash_agx_v3_c8"
        mod = _recipe(name)
        trial = TRIALS[mod.SOURCE["trial"]]
        meta = {"SOURCE": mod.SOURCE, "KIT_SETTINGS": mod.KIT_SETTINGS}
        self.assertEqual(check.kit_diff(trial=trial, meta=meta), [])
        meta["KIT_SETTINGS"] = {
            k: v for k, v in mod.KIT_SETTINGS.items() if k != "DSV41_TIER2"
        }
        lines = check.kit_diff(trial=trial, meta=meta)
        self.assertEqual(len(lines), 1)
        self.assertIn("DSV41_TIER2", lines[0])

    def test_renders_match_the_trials(self):
        trees = {t["recipe_tree"] for t in TRIALS.values()}
        missing = [t for t in trees if not _has_object(t)]
        if missing:
            self.skipTest(f"recipe trees not in this clone: {missing}")
        self.assertEqual(check.check(verbose=False), 0)


if __name__ == "__main__":
    sys.exit(unittest.main())
