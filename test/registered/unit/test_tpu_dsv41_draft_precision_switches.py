"""DSV4.1 recipes, inventory of the draft precision switches (CPU only): every recipe
key that changes the DSpark draft's precision is listed with its switch, and each
switch's off-path behaviour test exists (BEHAVIOUR_TESTS)."""

import importlib
import pkgutil
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

PACKAGE = "benchmark.tpu.recipe.configs.deepseek_v41_flash_agx"

# Recipe key that lowers the draft's precision -> (switch env, its default-path value).
# The key itself is the switch where both names match.
DRAFT_PRECISION_SWITCHES = {
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": ("SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ", "0"),
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": ("SGLANG_TPU_DSV41_MARKOV_FP8_HEAD", "0"),
    "SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER": (
        "SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER",
        "0",
    ),
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP": ("SGLANG_TPU_DSV41_DRAFT_FUSED_EP", "0"),
    # The target's FP8 vocab copy also scores the draft's base logits.
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8": ("SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS", "1"),
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16": (
        "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16",
        "0",
    ),
}
# Draft-side keys that keep the draft's outputs bitwise (or change only layout,
# scheduling or host work).
DRAFT_EXACT_KEYS = {
    "SGLANG_TPU_DSV41_DRAFT_QB_ROPE",
    "SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS",
    "SGLANG_TPU_DSV41_QB_ROPE_PAIR_DRAFT_ONLY",
    "SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN",
    "SGLANG_TPU_DSV41_DSPARK_MARKOV_SHARD",
    "SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR",
    "SGLANG_TPU_DSV41_MARKOV_ROW_ALL_GATHER",
    "SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN",
    "SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS",
    "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS",
    "SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN",
    "SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS",
    "SGLANG_TPU_SYNC_DRAFT_TAIL_D2H",
    "SGLANG_TPU_DSV41_DRAFT_STEP_START",
    "SGLANG_TPU_DSV41_STEP_START_IN_DRAFT",
    # The layout-2 recipes' draft keys: the same batches and parallel state, and the
    # gathered path's drafts (each rank scores its own replicated rows).
    "SGLANG_TPU_DSV41_DRAFT_FB_MEMO",
    "SGLANG_TPU_DSV41_DRAFT_CONTEXT_PP_FAST",
    "SGLANG_TPU_DSV41_MARKOV_REPLICATED_ROWS",
    # Carried in the layout-2 c32 trial env; no code reads it.
    "SGLANG_TPU_DSV41_DRAFT_QA_EPILOGUE",
    # AgentX v3 layout-2 draft keys (whole-draft MK with BF16 head, lean host replay,
    # and SWA-bounded extend KV write skip).
    "SGLANG_TPU_DSV41_L2_DRAFT_MK",
    "SGLANG_TPU_DSV41_LEAN_DRAFT",
    "SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD",
}
# Draft keys that put the draft back on the default path (switches of the target
# settings above: the FP8 vocab copy, and SHARED_DRAFT_NUMERICS). DRAFT_FUSED_EP_MATCHED
# keeps the draft on fused EP with the default path's MoE arithmetic (and its k tiles).
DRAFT_DEFAULT_PATH_KEYS = {
    "SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS",
    "SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE",
    "SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K",
}
DRAFT_MARKERS = ("DRAFT", "MARKOV")
# Keys without a draft marker whose code the draft also runs, and that change its
# numerics (the mHC stream collapse of every draft stage) -> (switch, default path).
SHARED_DRAFT_NUMERICS = {
    "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE": ("SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE", "0"),
    "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16": (
        "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16",
        "0",
    ),
    # The layout-2 local expert loop also converts the draft's routed MoE (whole-row
    # FP8 activations); the draft switch keeps it on gmm_v2.
    "SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE": ("SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE", "1"),
    # A core key: replicated shared experts (FP8 scales over all of K) for the draft
    # too; the draft switch builds the draft's TP-sharded.
    "SGLANG_SHARED_EXPERT_TP1": ("SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP", "1"),
}
# Switch -> the tests that run its off and on paths.
BEHAVIOUR_TESTS = {
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": (
        "test/registered/unit/hardware_backend/tpu/test_dsv41_draft_fused_oproj.py",
        (
            "test_env_off_leaves_the_draft_unprepared",
            "test_env_off_forward_is_the_einsum",
        ),
    ),
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": (
        "test/registered/unit/hardware_backend/tpu/test_dsv41_markov_fp8_head.py",
        ("test_public_entry_passes_the_fp8_slice_only_when_used",),
    ),
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP": (
        "test/registered/unit/hardware_backend/tpu/test_dsv41_fused_ep_op.py",
        (
            "test_draft_switch_engages_only_dspark_draft_stages",
            "test_draft_fused_ep_off_leaves_the_draft_experts_k512",
        ),
    ),
    "SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT": (
        "test/registered/unit/hardware_backend/tpu/test_dsv41_fused_ep_op.py",
        (
            "test_draft_expert_format_default_follows_the_target",
            "test_draft_k32z_only_keeps_the_target_k512",
        ),
    ),
    "SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS": (
        "test/registered/tpu/unit/test_dsv41_vocab_parallel_head.py",
        ("test_draft_bf16_logits_switch",),
    ),
    "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE": (
        "test/registered/unit/models/test_dsv41_mhc_dispatch.py",
        ("test_flat_collapse_matches_view_reduce",),
    ),
    "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16": (
        "test/registered/unit/models/test_dsv41_mhc_dispatch.py",
        ("test_flat_collapse_bf16_rounds_each_product",),
    ),
    "SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE": (
        "test/registered/unit/hardware_backend/tpu/test_dsv41_draft_default_paths.py",
        (
            "test_only_marked_draft_experts_skip_the_local_loop",
            "test_moe_preparation_keeps_the_draft_on_gmm_v2",
        ),
    ),
    "SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP": (
        "test/registered/unit/hardware_backend/tpu/test_dsv41_draft_default_paths.py",
        (
            "test_draft_shared_experts_tp_sharded_target_replicated",
            "test_off_leaves_the_draft_replicated",
        ),
    ),
    "SGLANG_TPU_DSV41_VERIFY_TOP1": (
        "test/registered/unit/hardware_backend/tpu/test_dsv41_verify_top1.py",
        ("test_gate", "test_width_is_one_only_with_the_op"),
    ),
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED": (
        "test/registered/unit/hardware_backend/tpu/test_dsv41_draft_fused_ep_matched_op.py",
        (
            "test_switch_off_keeps_every_op_key_and_name",
            "test_target_layer_never_takes_the_matched_op",
            "test_matched_op_against_the_default_path_reference",
        ),
    ),
}


def _recipes():
    pkg = importlib.import_module(PACKAGE)
    for info in pkgutil.iter_modules(pkg.__path__):
        mod = importlib.import_module(f"{PACKAGE}.{info.name}")
        if hasattr(mod, "CONFIG"):
            yield info.name, mod.CONFIG


def _on(value) -> bool:
    return str(value).strip().lower() not in ("", "0", "false", "none")


class TestDraftPrecisionSwitches(unittest.TestCase):
    def test_switches_exist_with_the_default_path_off(self):
        from sglang.srt.environ import envs as core_envs
        from sglang_tpu.envs import envs as tpu_envs

        table = {**DRAFT_PRECISION_SWITCHES, **SHARED_DRAFT_NUMERICS}
        for key, (switch, default_path) in table.items():
            with self.subTest(key=key):
                self.assertTrue(hasattr(tpu_envs, key) or hasattr(core_envs, key), key)
                self.assertTrue(hasattr(tpu_envs, switch), switch)
                default = str(int(bool(getattr(tpu_envs, switch).get())))
                if switch == key:
                    # The key is its own switch: unset is the default path.
                    self.assertEqual(default, default_path, key)
                else:
                    # A separate switch: unset keeps the current behaviour.
                    self.assertNotEqual(default, default_path, key)
        self.assertEqual(
            str(tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT.get() or ""), ""
        )

    def test_every_draft_key_in_every_recipe_has_a_switch(self):
        recipes = list(_recipes())
        self.assertGreater(len(recipes), 10)
        for name, config in recipes:
            env = config.get("runtime_env", {})
            for key, value in env.items():
                if not _on(value) or not any(m in key for m in DRAFT_MARKERS):
                    continue
                with self.subTest(recipe=name, key=key):
                    self.assertTrue(
                        key in DRAFT_PRECISION_SWITCHES
                        or key in DRAFT_EXACT_KEYS
                        or key in DRAFT_DEFAULT_PATH_KEYS,
                        f"{name}: {key} changes the draft without a listed switch",
                    )

    def test_draft_k512_experts_have_the_draft_format_switch(self):
        for name, config in _recipes():
            env = config.get("runtime_env", {})
            if not _on(env.get("SGLANG_TPU_DSV41_DRAFT_FUSED_EP")):
                continue
            with self.subTest(recipe=name):
                fmt = env.get("SGLANG_TPU_DSV41_EXPERT_FORMAT", "k512")
                self.assertIn(fmt, ("k512", "k32z"))
                self.assertNotIn(
                    env.get("SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT", ""), ("k512",)
                )

    def test_matched_draft_moe_recipes_are_consistent(self):
        """A recipe with the matched draft MoE runs the draft's push fused EP on
        K512 experts, with the shared experts replicated (in the op)."""
        from sglang_tpu.envs import envs as tpu_envs

        self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED.get())
        for name, config in _recipes():
            env = config.get("runtime_env", {})
            if not _on(env.get("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED")):
                continue
            with self.subTest(recipe=name):
                self.assertTrue(_on(env.get("SGLANG_TPU_DSV41_DRAFT_FUSED_EP")))
                self.assertEqual(env.get("SGLANG_TPU_DSV41_FUSED_EP_DISPATCH"), "push")
                self.assertFalse(
                    _on(env.get("SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP"))
                )
                self.assertNotEqual(
                    env.get("SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT", ""), "k32z"
                )

    def test_every_switch_has_its_behaviour_tests(self):
        switches = {sw for sw, _ in DRAFT_PRECISION_SWITCHES.values()}
        switches |= {
            "SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT",
            "SGLANG_TPU_DSV41_VERIFY_TOP1",
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED",
        }
        switches |= {sw for sw, _ in SHARED_DRAFT_NUMERICS.values()}
        for switch in sorted(switches):
            if switch in (
                "SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER",
                "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16",
            ):
                continue  # off in every recipe
            with self.subTest(switch=switch):
                path, names = BEHAVIOUR_TESTS[switch]
                text = (ROOT / path).read_text()
                for name in names:
                    self.assertIn(f"def {name}(", text, (path, name))


if __name__ == "__main__":
    unittest.main()
