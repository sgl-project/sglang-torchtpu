"""DSV4.1 AgentX per-c recipes run the shared universal env set (CPU only)."""

import importlib
import sys
import unittest
from copy import deepcopy
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx import (  # noqa: E402
    deepseek_v41_flash_dspark_universal as universal,
)

PACKAGE = "benchmark.tpu.recipe.configs.deepseek_v41_flash_agx"
RECIPES = ("c4", "c16", "c32", "c64", "c128", "c256")
# Per-c recipes outside the universal-set scope: c4, c8, c16 and c32 are layout 2
# (layout2_c<N> + the layout-2 env), not built from the DP8 universal set; c1 is the c4 layout-2 recipe
# sized for one request; c8_dp8 is the previous DP8 c8 recipe.
OUT_OF_SCOPE = ("c1", "c4", "c8", "c8_dp8", "c16", "c32")
# The universal-set check at c4 / c16 / c32 covers the DP8 recipes, kept as dspark_c<N>_dp8 (each registers
# name "c<N>").
RECIPE_MODULES = {"c4": "c4_dp8", "c16": "c16_dp8", "c32": "c32_dp8"}
# Recipes that set SGLANG_PREFILL_SPF after apply_universal, so the SPF-coupled
# keys stay off: c16 runs SRPT prefill without them.
SPF_WITHOUT_COUPLED_KEYS = ("c16",)


def _recipe(name):
    module = RECIPE_MODULES.get(name, name)
    return importlib.import_module(f"{PACKAGE}.deepseek_v41_flash_dspark_{module}")


class TestUniversalRecipes(unittest.TestCase):
    def test_every_recipe_runs_universal_minus_its_exceptions(self):
        for name in RECIPES:
            with self.subTest(recipe=name):
                config = _recipe(name).CONFIG
                exceptions = universal.UNIVERSAL_EXCEPTIONS[name]
                for section, values in (
                    ("runtime_env", universal.UNIVERSAL_RUNTIME_ENV),
                    ("server_args", universal.UNIVERSAL_SERVER_ARGS),
                ):
                    for key, value in values.items():
                        if key not in exceptions:
                            self.assertEqual(config[section].get(key), value, key)
                        else:
                            self.assertNotIn(key, config[section], key)

    def test_every_per_c_recipe_is_in_scope_or_listed(self):
        recipe_dir = ROOT / PACKAGE.replace(".", "/")
        found = {
            p.stem.removeprefix("deepseek_v41_flash_dspark_")
            for p in recipe_dir.glob("deepseek_v41_flash_dspark_c*.py")
        }
        expected = {RECIPE_MODULES.get(n, n) for n in RECIPES} | set(OUT_OF_SCOPE)
        self.assertEqual(found, expected)

    def test_draft_runs_at_stored_precision(self):
        for name, allowed in universal.DRAFT_PRECISION_EXCEPTIONS.items():
            for key, reason in allowed.items():
                self.assertIn(key, universal.DRAFT_PRECISION_KEYS, name)
                self.assertTrue(reason.strip(), (name, key))
        for name in ("c1", "c4", "c8", "c16", "c32", "c64", "c128", "c256"):
            with self.subTest(recipe=name):
                env = importlib.import_module(
                    f"{PACKAGE}.deepseek_v41_flash_dspark_{name}"
                ).CONFIG["runtime_env"]
                allowed = universal.DRAFT_PRECISION_EXCEPTIONS.get(name, {})
                for key in universal.DRAFT_PRECISION_KEYS:
                    if key not in allowed:
                        self.assertNotIn(env.get(key), ("1", "true", "True"), key)
                # The target LM head stays FP8.
                self.assertEqual(env.get("SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8"), "1")

    def test_every_point_serves_thinking_on(self):
        for name in ("c1", "c4", "c8", "c16", "c32", "c64", "c128", "c256"):
            with self.subTest(recipe=name):
                config = importlib.import_module(
                    f"{PACKAGE}.deepseek_v41_flash_dspark_{name}"
                ).CONFIG
                for key, value in universal.THINKING_RUNTIME_ENV.items():
                    self.assertEqual(config["runtime_env"].get(key), value, key)
                for key, value in universal.THINKING_SERVER_ARGS.items():
                    self.assertEqual(config["server_args"].get(key), value, key)

    def test_dp8_expert_formats(self):
        """K32Z at DP8 except c64, which runs K512 with its small push rung."""
        for name in ("c16", "c32", "c128", "c256"):
            with self.subTest(recipe=name):
                env = _recipe(name).CONFIG["runtime_env"]
                self.assertEqual(env["SGLANG_TPU_DSV41_EXPERT_FORMAT"], "k32z")
        env = _recipe("c64").CONFIG["runtime_env"]
        self.assertEqual(env["SGLANG_TPU_DSV41_EXPERT_FORMAT"], "k512")
        self.assertEqual(env["SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG"], "16")

    def test_spf_coupled_keys_follow_spf(self):
        for name in RECIPES:
            with self.subTest(recipe=name):
                env = _recipe(name).CONFIG["runtime_env"]
                spf = env.get("SGLANG_PREFILL_SPF") == "1"
                if name in SPF_WITHOUT_COUPLED_KEYS:
                    self.assertTrue(spf, name)
                    spf = False
                for key, value in universal.SPF_COUPLED_RUNTIME_ENV.items():
                    if spf:
                        self.assertEqual(env.get(key), value, key)
                    else:
                        self.assertNotIn(key, env, key)

    def test_rust_tree_core_lines_are_all_or_nothing(self):
        keys = set(universal.RUST_TREE_CORE_RUNTIME_ENV)
        for name in RECIPES:
            _recipe(name)
            with self.subTest(recipe=name):
                excepted = keys & set(universal.UNIVERSAL_EXCEPTIONS[name])
                self.assertIn(excepted, (set(), keys))

    def test_rust_tree_core_comes_from_the_image(self):
        # The release TPU image builds the extension; no recipe names a file.
        self.assertEqual(
            universal.RUST_TREE_CORE_RUNTIME_ENV,
            {
                "SGLANG_TPU_DSV41_RUST_TREE_CORE": "1",
                "SGLANG_TPU_DSV41_RUST_TREE_CORE_REQUIRED": "1",
            },
        )
        recipe_dir = ROOT / PACKAGE.replace(".", "/")
        for path in sorted(recipe_dir.glob("deepseek_v41_flash_dspark_c*.py")):
            with self.subTest(recipe=path.stem):
                module = importlib.import_module(f"{PACKAGE}.{path.stem}")
                env = module.CONFIG["runtime_env"]
                self.assertFalse(
                    [
                        k
                        for k in env
                        if k.startswith("SGLANG_TPU_DSV41_RUST_TREE_CORE_EXT")
                    ]
                )

    def test_every_exception_has_a_reason(self):
        for name in RECIPES:
            _recipe(name)
            with self.subTest(recipe=name):
                for key, reason in universal.UNIVERSAL_EXCEPTIONS[name].items():
                    self.assertIsInstance(reason, str, key)
                    self.assertTrue(reason.strip(), key)

    def test_c8_dp8_runs_k32z_experts(self):
        # c8_dp8 builds on the c16 recipe and inherits the DP8 family's expert format.
        env = _recipe("c8_dp8").CONFIG["runtime_env"]
        self.assertEqual(env["SGLANG_TPU_DSV41_EXPERT_FORMAT"], "k32z")

    def test_exceptions_stay_out_of_the_config(self):
        for name in RECIPES:
            with self.subTest(recipe=name):
                config = _recipe(name).CONFIG
                self.assertLessEqual(
                    set(config), {"server_args", "runtime_env", "extra_args"}
                )


class TestApplyUniversal(unittest.TestCase):
    def _config(self):
        return {"server_args": {}, "runtime_env": {"OTHER": "x"}}

    def test_sets_every_key_except_the_exceptions(self):
        config = self._config()
        key = "SGLANG_TPU_EAGER_MODE"
        universal.apply_universal(config, name="t", except_={key: "not here"})
        self.assertNotIn(key, config["runtime_env"])
        self.assertEqual(config["runtime_env"]["OTHER"], "x")
        expected = deepcopy(universal.UNIVERSAL_RUNTIME_ENV)
        del expected[key]
        for k, v in expected.items():
            self.assertEqual(config["runtime_env"][k], v)
        self.assertEqual(
            config["server_args"]["json_model_override_args"],
            universal.UNIVERSAL_SERVER_ARGS["json_model_override_args"],
        )
        self.assertEqual(universal.UNIVERSAL_EXCEPTIONS.pop("t"), {key: "not here"})

    def test_spf_coupled_keys_set_only_with_spf(self):
        self.addCleanup(universal.UNIVERSAL_EXCEPTIONS.pop, "t", None)
        config = self._config()
        universal.apply_universal(config, name="t")
        for key in universal.SPF_COUPLED_RUNTIME_ENV:
            self.assertNotIn(key, config["runtime_env"])
        config = self._config()
        config["runtime_env"]["SGLANG_PREFILL_SPF"] = "1"
        universal.apply_universal(config, name="t")
        for key, value in universal.SPF_COUPLED_RUNTIME_ENV.items():
            self.assertEqual(config["runtime_env"][key], value)

    def test_spf_coupled_keys_are_not_exceptions_nor_recipe_set(self):
        key = next(iter(universal.SPF_COUPLED_RUNTIME_ENV))
        self._assert_rejected_unchanged(self._config(), except_={key: "why"})
        config = self._config()
        config["runtime_env"][key] = "1"
        self._assert_rejected_unchanged(config)

    def test_no_exceptions_and_a_server_arg_exception(self):
        self.addCleanup(universal.UNIVERSAL_EXCEPTIONS.pop, "t", None)
        config = self._config()
        universal.apply_universal(config, name="t")
        self.assertEqual(universal.UNIVERSAL_EXCEPTIONS["t"], {})
        config = self._config()
        universal.apply_universal(
            config, name="t", except_={"json_model_override_args": "not here"}
        )
        self.assertNotIn("json_model_override_args", config["server_args"])

    def _assert_rejected_unchanged(self, config, **kwargs):
        before = deepcopy(config)
        registry = deepcopy(universal.UNIVERSAL_EXCEPTIONS)
        with self.assertRaises(ValueError):
            universal.apply_universal(config, name="t", **kwargs)
        self.assertEqual(config, before)
        self.assertEqual(universal.UNIVERSAL_EXCEPTIONS, registry)

    def test_rejects_an_unknown_exception_key(self):
        self._assert_rejected_unchanged(
            self._config(), except_={"SGLANG_NOT_UNIVERSAL": "why"}
        )

    def test_rejects_an_empty_reason(self):
        for reason in ("", "   ", None):
            with self.subTest(reason=reason):
                self._assert_rejected_unchanged(
                    self._config(), except_={"SGLANG_TPU_EAGER_MODE": reason}
                )

    def test_rejects_a_universal_key_the_recipe_set_itself(self):
        for section, key in (
            ("runtime_env", "SGLANG_TPU_EAGER_MODE"),
            ("server_args", "json_model_override_args"),
        ):
            for except_ in (None, {key: "excepted but set"}):
                with self.subTest(key=key, excepted=bool(except_)):
                    config = self._config()
                    config[section][key] = "other"
                    self._assert_rejected_unchanged(config, except_=except_)


if __name__ == "__main__":
    unittest.main()
