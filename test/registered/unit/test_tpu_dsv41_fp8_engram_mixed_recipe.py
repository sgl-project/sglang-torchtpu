"""The FP8 mixed-placement Engram recipe differs from c256 only in Engram (CPU only)."""

import importlib
import json
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

PACKAGE = "benchmark.tpu.recipe.configs.deepseek_v41_flash_agx"


def _load(name):
    return importlib.import_module(f"{PACKAGE}.deepseek_v41_flash_dspark_{name}")


class TestFp8EngramMixedRecipe(unittest.TestCase):
    def setUp(self):
        self.a = _load("c256").CONFIG
        self.mod = _load("fp8_engram_mixed_c256")
        self.b = self.mod.CONFIG

    def test_runtime_env_differs_only_in_engram_placement(self):
        a, b = self.a["runtime_env"], self.b["runtime_env"]
        self.assertEqual(set(a), set(b))
        changed = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
        self.assertEqual(
            changed,
            {
                "SGLANG_TPU_DSV41_ENGRAM_HBM": ("all", "first"),
                "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY": ("1", "0"),
                "SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER": ("1", "0"),
            },
        )
        # Kept as c256 sets them: device hash, shared host table, K32Z + push.
        self.assertEqual(b["SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH"], "1")
        self.assertEqual(b["SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE"], "1")
        self.assertEqual(b["SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT"], "shared")
        self.assertEqual(b["SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD"], "1")
        self.assertEqual(b["SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS"], "65536")
        self.assertEqual(b["SGLANG_TPU_DSV41_EXPERT_FORMAT"], "k32z")

    def test_server_args_differ_only_in_engram_quant(self):
        a, b = self.a["server_args"], self.b["server_args"]
        self.assertEqual(set(a), set(b))
        key = "json_model_override_args"
        self.assertEqual({k for k in a if a[k] != b[k]}, {key})
        qa = json.loads(a[key])["quantization_config"]
        qb = json.loads(b[key])["quantization_config"]
        self.assertEqual(qa.pop("engram_embed_quant"), "mxfp4")
        self.assertNotIn("engram_embed_quant", qb)
        self.assertEqual(qa, qb)
        self.assertEqual(qb["expert_dtype"], "fp4")
        self.assertEqual(self.a["extra_args"], self.b["extra_args"])

    def test_c256_default_is_untouched(self):
        env = self.a["runtime_env"]
        self.assertEqual(env["SGLANG_TPU_DSV41_ENGRAM_HBM"], "all")
        self.assertEqual(env["SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY"], "1")

    def test_engram_modes_pass_the_runtime_checks(self):
        from sglang_tpu.models.deepseek_v41 import engram_hbm

        env = self.b["runtime_env"]
        mode = env["SGLANG_TPU_DSV41_ENGRAM_HBM"]
        engram_hbm.check_mode(
            mode=mode,
            device_hash=env["SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH"] == "1",
            device_history=env["SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY"] == "1",
        )
        # Hash index 0 is the first entry of engram_layer_ids [1, 14]: model Layer 1.
        self.assertEqual(engram_hbm.hbm_hash_indices(mode, (0, 1)), (0,))


if __name__ == "__main__":
    unittest.main()
