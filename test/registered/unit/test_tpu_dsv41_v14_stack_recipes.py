"""DSV4.1 v14 high-c stack recipe variants = the FP8 Engram recipe + exactly the stack set (CPU only)."""

import importlib
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

PACKAGE = "benchmark.tpu.recipe.configs.deepseek_v41_flash_agx"
# Stack variant -> (base recipe, the stack env pinned literally).
STACKS = {
    "v14_c128": (
        "fp8e_c128",
        {
            "SGLANG_TPU_DSV41_MHC_SIX_ROWS_40": "1",
            "SGLANG_TPU_DSV41_OPROJ_PAIR_ROW_MASK": "1",
            "SGLANG_TPU_PDI_LIVE_HIGH": "24",
            "SGLANG_TPU_PDI_LIVE_LOW": "14",
            "SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN": "1",
            "SGLANG_TPU_DSV41_SWA_SC_PACK": "1",
            "SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED": "1",
            "SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND": "1",
            "SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN": "1",
            "SGLANG_TPU_DSV41_ROUTER_1024_ROW_TILE": "1",
            "SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL": "1",
            "SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE": "1",
            "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "49",
            "SGLANG_TPU_DSV41_OPROJ_EXTEND_TILE_352": "1",
            "SGLANG_TPU_DSV41_FUSED_EP_PUSH_TABLES_EP_MAJOR": "1",
            "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM": "1",
            "SGLANG_TPU_DP_PROMPT_BACKLOG_UNROUTED": "1",
            "SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE": "1",
            "SGLANG_TPU_DSV41_EXTEND_HOST_ROWS": "1",
            "SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA": "1",
            "SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE": "1",
            "SGLANG_TPU_DSV41_RELAY_PAD": "1",
            "SGLANG_TPU_DSV41_RELAY_PAD_MIXED": "1",
            "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS": "1",
            "SGLANG_TPU_DSV41_RELAY_AT_STEP_START": "1",
            "SGLANG_TPU_FUSED_EP_COMBINE_SMEM_BUDGET": "589824",
            "SGLANG_TPU_DSV41_ENGRAM_STAGE_PER_LAYER": "1",
            "SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT": "1",
            "SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED": "1",
            "SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT": "1",
            "SGLANG_TPU_DSV41_DRAFT_QB_ROPE": "1",
            "SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS": "1",
            "SGLANG_TPU_DSV41_QB_ROPE_PAIR_DRAFT_ONLY": "1",
            "SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS": "80",
            "SGLANG_TPU_DSV41_ENGRAM_EXTEND_SLICED_WINDOWS": "1",
            "SGLANG_TPU_DSV41_SHARED_ROPE_ROWS": "1",
            "SGLANG_TPU_DSV41_MHC_EXACT_POST": "1",
            "SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS": "1024",
            "SGLANG_TPU_DSV41_CSA2_SWA_TILE_MAX": "1",
            "SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS": "1",
            "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED": "1",
            "SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR": "1",
            "SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO": "1",
            "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "1",
            "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "1",
            "SGLANG_TPU_CHUNK_GRID": "128",
            "SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT": "1",
            "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS": "16,32",
            "SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED": "1",
            "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_LIVE": "8",
            "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_PENDING_CAP": "-1",
            "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_QUEUE_GUARD": "1",
            "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_SLACK_TOKENS": "256",
            "SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES": "1",
            "SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES_MAX_ROWS": "384",
            "SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD": "1",
            "SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT": "1",
            "SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM": "1",
            "SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM": "1",
            "SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT": "1",
            "SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT": "1",
            "SGLANG_TPU_PDI_COST_AWARE": "1",
            "SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES": "1",
            "SGLANG_TPU_DSV41_ZERO_TAIL_LEAVES": "1",
            "SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN": "1",
            "SGLANG_TPU_DSV41_PUBLISH_MASK_IN_CONSUMER": "1",
            "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16": "1",
            "SGLANG_TPU_DSV41_FUSED_EP_PUSH_WIDE_PAD": "144",
            "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM_FOLD": "1",
            "SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS": "1",
            "SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER": "1",
            "SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW": "1",
            "SGLANG_TPU_EARLY_ADMIT_PREMATCH": "1",
        },
    ),
    "v14_c64": (
        "fp8e_c64",
        {
            "SGLANG_TPU_DSV41_MHC_SIX_ROWS_40": "1",
            "SGLANG_TPU_DSV41_OPROJ_PAIR_ROW_MASK": "1",
            "SGLANG_TPU_DSV41_FUSED_EP_LAYOUT": "dsv41_flash_dp8_c64_visit.json",
            "SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS": "80",
            "SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS": "1",
            "SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL": "1",
            "SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE": "1",
            "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "49",
            "SGLANG_TPU_DSV41_OPROJ_EXTEND_TILE_352": "1",
            "SGLANG_TPU_DSV41_FUSED_EP_PUSH_TABLES_EP_MAJOR": "1",
            "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM": "1",
            "SGLANG_TPU_DP_PROMPT_BACKLOG_UNROUTED": "1",
            "SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE": "1",
            "SGLANG_TPU_DSV41_EXTEND_HOST_ROWS": "1",
            "SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA": "1",
            "SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE": "1",
            "SGLANG_TPU_PDI_LIVE_THRESHOLD": "17",
            "SGLANG_TPU_PDI_LIVE_HIGH": "48",
            "SGLANG_TPU_PDI_LIVE_LOW": "28",
            "SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS": "1",
            "SGLANG_TPU_DSV41_RELAY_PAD_MIXED": "1",
            "SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES": "1",
            "SGLANG_TPU_DSV41_ZERO_TAIL_LEAVES": "1",
            "SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP": "1",
            "SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS": "1",
            "SGLANG_TPU_DSV41_ENGRAM_EXTEND_SLICED_WINDOWS": "1",
            "SGLANG_TPU_DSV41_FUSED_ID_CLAMP_EXTEND": "1",
            "SGLANG_TPU_EARLY_ADMIT_PREMATCH": "1",
            "SGLANG_TPU_DSV41_MIXED_RELAY_AT_STEP_START": "1",
            "SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS": "1",
            "SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER": "1",
            "SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW": "1",
            "SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR": "1",
            "SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO": "1",
            "SGLANG_TPU_DSV41_EXTEND_SLOT_MIRROR": "1",
            "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "1",
            "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "1",
            "SGLANG_TPU_CHUNK_GRID": "128",
            "SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT": "1",
            "SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT": "1",
            "SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT": "1",
            "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY": "0",
            "SGLANG_TPU_DSV41_ENGRAM_STAGE_PER_LAYER": "1",
            "SGLANG_TPU_DSV41_MHC_EXACT_POST": "1",
            "SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS": "1024",
            "SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT": "1",
            "SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM": "1",
            "SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND": "1",
            "SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS": "1",
            "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_LIVE": "4",
            "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_PENDING_CAP": "-1",
            "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_QUEUE_GUARD": "1",
            "SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_SLACK_TOKENS": "256",
            "SGLANG_TPU_DSV41_PUBLISH_MASK_IN_CONSUMER": "1",
            "SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN": "1",
            "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16": "1",
            "SGLANG_TPU_DSV41_FUSED_EP_PUSH_WIDE_PAD": "144",
            "SGLANG_TPU_DSV41_SHARED_ROPE_ROWS": "1",
            "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED": "1",
        },
    ),
}
STACKS["v14_c256"] = (
    "fp8e_c256",
    {
        "SGLANG_TPU_DSV41_MHC_SIX_ROWS_40": "1",
        "SGLANG_TPU_DSV41_OPROJ_PAIR_ROW_MASK": "1",
        "SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS": "1",
        "SGLANG_TPU_DSV41_B24_FUSED_PATHS": "1",
        "SGLANG_TPU_DSV41_SWA_PACK_144": "1",
        "SGLANG_TPU_DSV41_QB_ROPE_ROWS_4096": "1",
        "SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS": "1",
        "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS": "1",
        "SGLANG_TPU_DSV41_INT32_FUTURE_MAP": "1",
        "SGLANG_TPU_DSV41_MHC_LATE_PREP_LARGE": "1",
        "SGLANG_TPU_DSV41_PUBLISH_MASK_IN_CONSUMER": "1",
        "SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES": "1",
        "SGLANG_TPU_DP_PROMPT_BACKLOG_UNROUTED": "1",
        "SGLANG_TPU_DSV41_SWA_SC_PACK": "1",
        "SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED": "1",
        "SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND": "1",
        "SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE": "1",
        "SGLANG_TPU_DSV41_EXTEND_HOST_ROWS": "1",
        "SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA": "1",
        "SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE": "1",
        "SGLANG_TPU_DSV41_ENGRAM_STAGE_PER_LAYER": "1",
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_TABLES_EP_MAJOR": "1",
        "SGLANG_TPU_DSV41_ENGRAM_EXTEND_SLICED_WINDOWS": "1",
        "SGLANG_TPU_DSV41_MHC_QA_WIDE_ROWS": "144,192",
        "SGLANG_TPU_DSV41_SHARED_ROPE_ROWS": "1",
        "SGLANG_TPU_DSV41_MHC_EXACT_POST": "1",
        "SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS": "1024",
        "SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_MAX_ROWS": "4352",
        "SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_ZERO_Y": "1",
        "SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM": "1",
        "SGLANG_TPU_DSV41_MAIN_RECORDS_WIDE": "1",
        "SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED_MIN_ROWS": "385",
        "SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK": "1",
        "SGLANG_DP_ATTN_WORK_CAP": "2400000000",
        "SGLANG_TPU_PDI_LIVE_LOW": "18",
        "SGLANG_TPU_PDI_LIVE_HIGH": "24",
        "SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT": "1",
        "SGLANG_TPU_DSV41_QB_ROPE_VMEM_ROW_PAD": "1",
        "SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED": "1",
        "SGLANG_TPU_DSV41_CSA2_SWA_TILE_MAX": "1",
        "SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS": "1",
        "SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT": "1",
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS": "16,32,48",
        "SGLANG_TPU_DSV41_WRITER_IN_TAIL": "1",
        "SGLANG_TPU_DSV41_OPROJ_TILE_384": "1",
        "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_SPREAD": "1",
        "SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM": "1",
        "SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS": "144",
        "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED": "1",
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "49",
        "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "1",
        "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "1",
        "SGLANG_TPU_CHUNK_GRID": "128",
        "SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR": "1",
        "SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO": "1",
        "SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN": "1",
        "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16": "1",
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_WIDE_PAD": "144",
        "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM_FOLD": "1",
        "SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS": "1",
        "SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER": "1",
        "SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW": "1",
        "SGLANG_TPU_DSV41_CSA2_DMA_SWA_BLOCKS": "1",
    },
)
# Server args a stack variant sets differently from its base.
SERVER_ARG_OVERRIDES = {
    "v14_c64": {"enable_mixed_chunk": True, "mem_fraction_static": 0.848},
    "v14_c128": {"chunked_prefill_size": 16384, "max_prefill_tokens": 16384},
}
# Keys the stack changes from a value the base already sets.
OVERRIDES = {
    "v14_c64": {
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "33",
        "SGLANG_TPU_PDI_LIVE_THRESHOLD": "20",
        "SGLANG_TPU_PDI_LIVE_HIGH": "44",
        "SGLANG_TPU_PDI_LIVE_LOW": "26",
        "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY": "1",
        "SGLANG_TPU_DSV41_FUSED_EP_LAYOUT": "dsv41_flash_dp8_c128_visit.json",
    },
    "v14_c256": {
        "SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS": "96",
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS": "16,32",
        "SGLANG_DP_ATTN_WORK_CAP": "1600000000",
        "SGLANG_TPU_PDI_LIVE_LOW": "14",
        "SGLANG_TPU_PDI_LIVE_HIGH": "18",
    },
    "v14_c128": {
        "SGLANG_TPU_PDI_LIVE_HIGH": "20",
        "SGLANG_TPU_PDI_LIVE_LOW": "12",
    },
}


def _module(name):
    return importlib.import_module(f"{PACKAGE}.deepseek_v41_flash_{name}")


class TestV14StackRecipes(unittest.TestCase):
    def test_stack_is_base_plus_exactly_the_stack_env(self):
        for name, (base_name, env) in STACKS.items():
            with self.subTest(recipe=name):
                base = _module(base_name).CONFIG
                stack = _module(name).CONFIG
                sa = dict(stack["server_args"])
                for k, v in SERVER_ARG_OVERRIDES.get(name, {}).items():
                    self.assertEqual(sa.pop(k), v, k)
                    self.assertNotEqual(base["server_args"].get(k), v, k)
                self.assertEqual(
                    sa,
                    {
                        k: v
                        for k, v in base["server_args"].items()
                        if k not in SERVER_ARG_OVERRIDES.get(name, {})
                    },
                )
                keys = set(base["runtime_env"]) | set(stack["runtime_env"])
                diff = {
                    k: (base["runtime_env"].get(k), stack["runtime_env"].get(k))
                    for k in keys
                    if base["runtime_env"].get(k) != stack["runtime_env"].get(k)
                }
                old = OVERRIDES.get(name, {})
                self.assertEqual(diff, {k: (old.get(k), v) for k, v in env.items()})
                for k in env:
                    self.assertEqual(base["runtime_env"].get(k), old.get(k), k)

    def test_base_recipe_is_not_modified(self):
        for name, (base_name, env) in STACKS.items():
            with self.subTest(recipe=name):
                base = _module(base_name).CONFIG
                _module(name)
                old = OVERRIDES.get(name, {})
                for k in env:
                    self.assertEqual(base["runtime_env"].get(k), old.get(k), k)

    def test_unrouted_affinity_only_in_stack_variants(self):
        for name, (base_name, _) in STACKS.items():
            with self.subTest(recipe=name):
                base = _module(base_name).CONFIG["runtime_env"]
                stack = _module(name).CONFIG["runtime_env"]
                self.assertNotIn("SGLANG_TPU_DP_PROMPT_BACKLOG_UNROUTED", base)
                self.assertEqual(stack["SGLANG_TPU_DP_PROMPT_BACKLOG_UNROUTED"], "1")
                # It acts only with the backlog margin on (inherited from the base).
                self.assertGreater(
                    float(stack["SGLANG_TPU_DP_PROMPT_BACKLOG_MARGIN"]), 0
                )

    def test_c128_spec_group_sets_the_relay_pad(self):
        m = _module("v14_c128")
        env = m.CONFIG["runtime_env"]
        self.assertEqual(env["SGLANG_TPU_DSV41_RELAY_PAD"], "1")
        self.assertFalse(set(m.V14_C128_SPEC_ENV) & set(m.V14_C128_ENV))
        self.assertFalse(set(m.V14_C128_EXTEND_META_ENV) & set(m.V14_C128_ENV))

    def test_c256_keeps_ep_major_tables_and_the_relay_pad_off(self):
        env = _module("v14_c256").CONFIG["runtime_env"]
        self.assertNotIn("SGLANG_TPU_DSV41_RELAY_PAD", env)

    def test_c64_pdi_group_is_separable(self):
        m = _module("v14_c64")
        self.assertEqual(
            set(m.V14_C64_PDI_ENV),
            {
                "SGLANG_TPU_PDI_LIVE_THRESHOLD",
                "SGLANG_TPU_PDI_LIVE_HIGH",
                "SGLANG_TPU_PDI_LIVE_LOW",
            },
        )
        self.assertFalse(set(m.V14_C64_PDI_ENV) & set(m.V14_C64_ENV))
        self.assertFalse(set(m.V14_C64_EXTEND_META_ENV) & set(m.V14_C64_ENV))
        self.assertEqual(m.CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_HYSTERESIS"], "3")

    def test_c64_qb_rope_pair_rows_have_their_pair_path(self):
        env = _module("v14_c64").CONFIG["runtime_env"]
        for k in ("CHIP_SPLIT", "PAIR_FUSED", "PAIR_FLAT"):
            self.assertEqual(env.get(f"SGLANG_TPU_DSV41_QB_ROPE_{k}"), "1", k)
        # 80 admits the T40 draft rows (wide draft rows); the c64 target buckets are
        # 6 / 12 / 24 / 48 / 96 tokens, so no target forward lands in 49..80.
        self.assertLessEqual(int(env["SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS"]), 80)
        self.assertEqual(env.get("SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS"), "1")

    def test_draft_fp8_group_everywhere(self):
        # The v14 recipes run the draft in FP8 (Markov head, fused wo_a), unlike
        # the dspark bases (test_tpu_dsv41_agentx_universal_recipe keeps those at
        # stored precision).
        for name in ("v14_c64", "v14_c128", "v14_c256"):
            with self.subTest(recipe=name):
                env = _module(name).CONFIG["runtime_env"]
                self.assertEqual(env.get("SGLANG_TPU_DSV41_MARKOV_FP8_HEAD"), "1")
                self.assertEqual(env.get("SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ"), "1")

    def test_points_above_c256_take_the_c256_recipe(self):
        base = _module("v14_c256").CONFIG
        self.assertEqual(_module("v14_c192").CONFIG, base)
        for name, (high, low) in {
            "v14_c320": ("16", "12"),
            "v14_c352": ("12", "8"),
        }.items():
            with self.subTest(recipe=name):
                cfg = _module(name).CONFIG
                self.assertEqual(cfg["server_args"], base["server_args"])
                env, base_env = dict(cfg["runtime_env"]), dict(base["runtime_env"])
                self.assertEqual(env.pop("SGLANG_TPU_PDI_LIVE_HIGH"), high)
                self.assertEqual(env.pop("SGLANG_TPU_PDI_LIVE_LOW"), low)
                base_env.pop("SGLANG_TPU_PDI_LIVE_HIGH")
                base_env.pop("SGLANG_TPU_PDI_LIVE_LOW")
                self.assertEqual(env, base_env)
                self.assertEqual(
                    {k: v for k, v in cfg.items() if k != "runtime_env"},
                    {k: v for k, v in base.items() if k != "runtime_env"},
                )


if __name__ == "__main__":
    unittest.main()
