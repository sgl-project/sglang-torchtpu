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
                # Set off explicitly, so an inherited value cannot turn them on.
                for off in (
                    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD",
                    "SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER",
                    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ",
                    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP",
                    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16",
                ):
                    self.assertIn(env.get(off), ("0",), off)
                # Cleared (None: the launcher drops the key, inherited or not):
                # the prohibited flag, the draft expert format, and the mHC
                # dispatch threshold back to the image default.
                for cleared in (
                    "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE",
                    "SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT",
                    "SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS",
                ):
                    self.assertIn(cleared, env, cleared)
                    self.assertIsNone(env[cleared], cleared)
                self.assertEqual(env["SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS"], "1")
                if _on(base_env.get("SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE")):
                    self.assertEqual(env["SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE"], "1")
                if _on(base_env.get("SGLANG_SHARED_EXPERT_TP1")):
                    self.assertEqual(
                        env["SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP"], "1"
                    )

    def test_a_contaminated_parent_environment_does_not_leak(self):
        """The launcher's child environment (launch_server.child_env) with every
        draft-relevant key set badly in the parent."""
        from benchmark.tpu.launch_server import child_env

        parent = {
            "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE": "1",
            "SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT": "k32z",
            "SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS": "1",
            "SGLANG_SHARED_EXPERT_TP1": "1",
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP": "1",
            "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "1",
            "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "1",
            "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16": "1",
            "SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS": "0",
        }
        layout2_parent = {
            "SGLANG_TPU_DSV41_FUSED_EP": "1",
            "SGLANG_TPU_DSV41_EXPERT_FORMAT": "k32z",
            "SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS": "1",
        }
        dp8_parent = {"SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE": "1"}
        for point, base_name in POINTS.items():
            with self.subTest(point=point):
                runtime = _mod(f"deepseek_v41_flash_draft_default_{point}").CONFIG[
                    "runtime_env"
                ]
                extra = layout2_parent if point in LAYOUT2 else dp8_parent
                env = child_env({**parent, **extra}, runtime)
                for key in extra:
                    self.assertNotIn(key, env, key)
                for key in (
                    "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE",
                    "SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT",
                    "SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS",
                ):
                    self.assertNotIn(key, env, key)
                for key in (
                    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP",
                    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ",
                    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD",
                    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16",
                ):
                    self.assertEqual(env[key], "0", key)
                self.assertEqual(env["SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS"], "1")
                if point in LAYOUT2:
                    self.assertNotIn("SGLANG_SHARED_EXPERT_TP1", env)
                else:
                    # The target keeps it for fused EP; the draft switch is set.
                    self.assertEqual(env["SGLANG_SHARED_EXPERT_TP1"], "1")
                    self.assertEqual(
                        env["SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP"], "1"
                    )

    def test_cleared_keys_never_override_a_base_setting(self):
        """A cleared key changes the target only where intended: the mHC dispatch
        threshold; every other cleared key is unset in the served base recipe."""
        common = _mod("deepseek_v41_flash_draft_default_common")
        for point, base_name in POINTS.items():
            with self.subTest(point=point):
                base_env = _mod(base_name).CONFIG["runtime_env"]
                env = (
                    common.LAYOUT2_DRAFT_DEFAULT_ENV
                    if point in LAYOUT2
                    else common.DP8_DRAFT_DEFAULT_ENV
                )
                for key, value in env.items():
                    if value is None and key != "SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS":
                        self.assertIsNone(base_env.get(key), key)

    def test_matched_recipes_are_the_default_ones_with_the_matched_fused_ep(self):
        for point in ("c32", "c64", "c128", "c192", "c256", "c320", "c352"):
            with self.subTest(point=point):
                default = _mod(f"deepseek_v41_flash_draft_default_{point}").CONFIG
                matched = _mod(f"deepseek_v41_flash_draft_matched_{point}").CONFIG
                self.assertEqual(matched["server_args"], default["server_args"])
                d, m = default["runtime_env"], matched["runtime_env"]
                changed = {k for k in set(d) | set(m) if d.get(k) != m.get(k)}
                common = _mod("deepseek_v41_flash_draft_default_common")
                # (A None entry clears an absent key: the same .get() value.)
                submission = (
                    set()
                    if point == "c32"
                    else {
                        k for k, v in common.DP8_SUBMISSION_ENV.items() if v is not None
                    }
                )
                self.assertEqual(
                    changed,
                    {
                        "SGLANG_TPU_DSV41_DRAFT_FUSED_EP",
                        "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED",
                        "SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP",
                    }
                    | submission,
                )
                if point == "c32":  # not a submission point: unchanged
                    self.assertNotIn("SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION", m)
                else:
                    self.assertEqual(m["SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION"], "1")
                    self.assertNotEqual(m.get("SGLANG_TPU_DSV41_VERIFY_TOP1"), "0")
                    self.assertEqual(m.get("SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8"), "1")
                    for key, value in common.DP8_SUBMISSION_ENV.items():
                        self.assertIn(key, m)
                        self.assertEqual(m[key], value, key)
                self.assertEqual(m["SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED"], "1")
                self.assertIsNone(m["SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP"])
                self.assertIn("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K", m)
                self.assertIsNone(m["SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K"])
                # The served GMM2 tiling the matched op's k tiles resolve from
                # (test_tile_k_under_the_recipe_gmm2_tiling: (5120, 2560)).
                self.assertEqual(m.get("SGLANG_TPU_FP4_GMM2_CALC_TILING"), "1")

    def test_the_keys_are_known_switches(self):
        from sglang_tpu.envs import envs as tpu_envs

        common = _mod("deepseek_v41_flash_draft_default_common")
        from sglang.srt.environ import envs as core_envs

        for key in {
            **common.LAYOUT2_DRAFT_DEFAULT_ENV,
            **common.DP8_DRAFT_DEFAULT_ENV,
            **common.DP8_DRAFT_MATCHED_ENV,
            **common.DP8_SUBMISSION_ENV,
        }:
            self.assertTrue(hasattr(tpu_envs, key) or hasattr(core_envs, key), key)


if __name__ == "__main__":
    unittest.main()
