"""DSV4.1 FP8-Engram recipe variants = the shipped per-c recipe + exactly the FP8 set (CPU only)."""

import importlib
import json
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx import (  # noqa: E402
    deepseek_v41_flash_fp8_engram as fp8,
)

PACKAGE = "benchmark.tpu.recipe.configs.deepseek_v41_flash_agx"
# Variant -> (base recipe, expected mem_fraction_static).
VARIANTS = {
    "c1": ("c1", 0.83),
    "c8": ("c8", 0.83),
    "c16": ("c16_dp8", 0.83),
    "c32": ("c32_dp8", 0.83),
    "c64": ("c64", 0.858),
    "c128": ("c128", 0.849),
}
# Variants that set prefill_max_requests on a base that leaves it unset.
SETS_PMR = {"c1": 1, "c8": 4}
# Extra env per variant beyond the FP8 set (layout 2 keeps the FP8 words packed).
_LAYOUT2_ENV = {
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD": "1",
}
EXTRA_ENV = {"c1": _LAYOUT2_ENV, "c8": _LAYOUT2_ENV}
# The runtime env the FP8 variant adds, pinned literally so the test does not check the helper against itself.
EXPECTED_FP8_ENV = {
    "SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_HOST_ASSEMBLE": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES": "1",
    "SGLANG_TPU_DSV41_DECODER_TAIL_CAP": "1",
}


def _module(name):
    return importlib.import_module(f"{PACKAGE}.deepseek_v41_flash_{name}")


def _diff(a, b):
    keys = set(a) | set(b)
    return {k: (a.get(k), b.get(k)) for k in keys if a.get(k) != b.get(k)}


class TestFp8EngramRecipes(unittest.TestCase):
    def test_variant_is_base_plus_exactly_the_fp8_set(self):
        for name, (base_name, mf) in VARIANTS.items():
            with self.subTest(recipe=name):
                base = _module(f"dspark_{base_name}").CONFIG
                variant = _module(f"fp8e_{name}").CONFIG
                env_diff = _diff(base["runtime_env"], variant["runtime_env"])
                added = {**EXPECTED_FP8_ENV, **EXTRA_ENV.get(name, {})}
                self.assertEqual(env_diff, {k: (None, v) for k, v in added.items()})
                arg_diff = _diff(base["server_args"], variant["server_args"])
                expected = {"json_model_override_args"}
                if name in SETS_PMR:
                    self.assertIsNone(base["server_args"].get("prefill_max_requests"))
                    self.assertEqual(
                        variant["server_args"]["prefill_max_requests"], SETS_PMR[name]
                    )
                    expected.add("prefill_max_requests")
                if mf != base["server_args"]["mem_fraction_static"]:
                    expected.add("mem_fraction_static")
                self.assertEqual(set(arg_diff), expected)
                self.assertEqual(variant["server_args"]["mem_fraction_static"], mf)
                quant_base = json.loads(base["server_args"]["json_model_override_args"])
                quant_var = json.loads(
                    variant["server_args"]["json_model_override_args"]
                )
                self.assertEqual(
                    quant_base["quantization_config"].pop("engram_embed_quant"), "mxfp4"
                )
                self.assertEqual(quant_var, quant_base)

    def test_tail_cap_precondition_holds(self):
        for name in VARIANTS:
            with self.subTest(recipe=name):
                pmr = _module(f"fp8e_{name}").CONFIG["server_args"][
                    "prefill_max_requests"
                ]
                self.assertLessEqual(int(pmr), 4)

    def test_apply_refuses_non_mxfp4_and_large_pmr(self):
        base = _module("dspark_c16_dp8").CONFIG
        once = fp8.apply_fp8_engram(base)
        with self.assertRaises(ValueError):
            fp8.apply_fp8_engram(once)  # already FP8
        bad = fp8.apply_fp8_engram.__globals__["deepcopy"](base)
        bad["server_args"]["prefill_max_requests"] = 8
        with self.assertRaises(ValueError):
            fp8.apply_fp8_engram(bad)
        for top, ok in ((512, True), (513, False), (1024, False)):
            bs = fp8.apply_fp8_engram.__globals__["deepcopy"](base)
            bs["server_args"]["tpu_compile_bs"] = [1, 64, top]
            if ok:
                fp8.apply_fp8_engram(bs)
            else:
                with self.assertRaises(ValueError):
                    fp8.apply_fp8_engram(bs)
        unset = fp8.apply_fp8_engram.__globals__["deepcopy"](base)
        unset["server_args"].pop("prefill_max_requests", None)
        with self.assertRaises(ValueError):
            fp8.apply_fp8_engram(unset)

    def test_base_recipes_unchanged(self):
        base = _module("dspark_c16_dp8").CONFIG
        fp8.apply_fp8_engram(base)
        quant = json.loads(base["server_args"]["json_model_override_args"])
        self.assertEqual(quant["quantization_config"]["engram_embed_quant"], "mxfp4")
        for key in fp8.FP8_ENGRAM_RUNTIME_ENV:
            self.assertNotIn(key, base["runtime_env"])


# The c256 split-cut variant's runtime env on top of dspark_c256, pinned literally:
# the FP8 set plus layer 0 in HBM, the cut layer staged from the host and the guard.
EXPECTED_C256_ENV = {
    **EXPECTED_FP8_ENV,
    "SGLANG_TPU_DSV41_ENGRAM_HBM": "first",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH": "1",
    "SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT": "1",
    "SGLANG_TPU_DSV41_ENGRAM_SPLIT_STAGING_EARLY": "1",
    "SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD": "1",
    "SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD_DEADLINE_S": "5.0",
}


class TestFp8EngramSplitC256(unittest.TestCase):
    def test_c256_is_base_plus_exactly_the_split_set(self):
        base = _module("dspark_c256").CONFIG
        variant = _module("fp8e_c256").CONFIG
        rendered = dict(base["runtime_env"], **EXPECTED_C256_ENV)
        self.assertEqual(variant["runtime_env"], rendered)
        self.assertIn(
            variant["runtime_env"].get("SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY"),
            (None, "0"),
        )
        arg_diff = _diff(base["server_args"], variant["server_args"])
        self.assertEqual(set(arg_diff), {"json_model_override_args"})
        quant_base = json.loads(base["server_args"]["json_model_override_args"])
        quant_var = json.loads(variant["server_args"]["json_model_override_args"])
        self.assertEqual(
            quant_base["quantization_config"].pop("engram_embed_quant"), "mxfp4"
        )
        self.assertEqual(quant_var, quant_base)
        self.assertEqual(variant["server_args"]["mem_fraction_static"], 0.85)
        self.assertLessEqual(int(variant["server_args"]["prefill_max_requests"]), 4)


if __name__ == "__main__":
    unittest.main()
