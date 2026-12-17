"""The deepseek_v41_flash_draft_default_c<N> recipes (CPU only): each is its served
point's recipe plus exactly the draft keys of its layout, and those keys put every
draft path the point's target settings reach back on the default."""

import importlib
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

PACKAGE = "benchmark.tpu.recipe.configs.deepseek_v41_flash_agx"
POINTS = {
    "c4": "deepseek_v41_flash_agx_v3_c4",
    "c8": "deepseek_v41_flash_agx_v3_c8",
    "c16": "deepseek_v41_flash_agx_v3_c16",
    **{c: f"deepseek_v41_flash_v14_{c}" for c in ("c32", "c64", "c128", "c192")},
    **{c: f"deepseek_v41_flash_v14_{c}" for c in ("c256", "c320", "c352")},
}
LAYOUT2 = ("c4", "c8", "c16")


def _mod(name):
    return importlib.import_module(f"{PACKAGE}.{name}")


def _on(value) -> bool:
    return str(value).strip().lower() not in ("", "0", "false", "none")


class TestDraftDefaultRecipes(unittest.TestCase):
    def test_each_point_is_its_served_recipe_plus_the_draft_keys(self):
        common = _mod("deepseek_v41_flash_draft_default_common")
        for point, base_name in POINTS.items():
            with self.subTest(point=point):
                mod = _mod(f"deepseek_v41_flash_draft_default_{point}")
                base = _mod(base_name).CONFIG
                expected = (
                    common.LAYOUT2_DRAFT_DEFAULT_ENV
                    if point in LAYOUT2
                    else common.DP8_DRAFT_DEFAULT_ENV
                )
                self.assertEqual(mod.BASE_RECIPE, base_name)
                self.assertEqual(mod.CONFIG["server_args"], base["server_args"])
                self.assertEqual(mod.CONFIG.get("extra_args"), base.get("extra_args"))
                env, base_env = mod.CONFIG["runtime_env"], base["runtime_env"]
                changed = {
                    k: env.get(k)
                    for k in set(env) | set(base_env)
                    if env.get(k) != base_env.get(k)
                }
                self.assertEqual(
                    changed,
                    {k: v for k, v in expected.items() if base_env.get(k) != v},
                )
                for key in expected:
                    self.assertEqual(env[key], expected[key], key)

    def test_the_keys_cover_the_draft_paths_the_target_settings_reach(self):
        for point, base_name in POINTS.items():
            with self.subTest(point=point):
                base_env = _mod(base_name).CONFIG["runtime_env"]
                env = _mod(f"deepseek_v41_flash_draft_default_{point}").CONFIG[
                    "runtime_env"
                ]
                for off in (
                    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD",
                    "SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER",
                    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ",
                    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP",
                    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16",
                    "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE",
                ):
                    self.assertFalse(_on(env.get(off)), off)
                self.assertEqual(env["SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS"], "1")
                if _on(base_env.get("SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE")):
                    self.assertEqual(env["SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE"], "1")
                if _on(base_env.get("SGLANG_SHARED_EXPERT_TP1")):
                    self.assertEqual(
                        env["SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP"], "1"
                    )

    def test_the_keys_are_known_switches(self):
        from sglang_tpu.envs import envs as tpu_envs

        common = _mod("deepseek_v41_flash_draft_default_common")
        for key in {**common.LAYOUT2_DRAFT_DEFAULT_ENV, **common.DP8_DRAFT_DEFAULT_ENV}:
            self.assertTrue(hasattr(tpu_envs, key), key)


if __name__ == "__main__":
    unittest.main()
