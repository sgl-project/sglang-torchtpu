import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.configs.model_config import ModelConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="stage-b-test-cpu-intel")


class TestQuantLogString(CustomTestCase):
    def test_qwen_fp8_config(self):
        # Example from Qwen/Qwen3-4B-Thinking-2507-FP8
        quant_config = {
            "activation_scheme": "dynamic",
            "modules_to_not_convert": ["lm_head"],
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        }

        # Create a raw instance
        model_config = ModelConfig.__new__(ModelConfig)
        model_config._parse_quant_hf_config = MagicMock(return_value=quant_config)

        expected = "quant=fp8, fmt=e4m3"
        result = model_config.get_quantization_config_log_str()
        print(f"\n[Test Qwen FP8] Result: {result}")
        self.assertEqual(result, expected)

    def test_llama_gptq_int4_config(self):
        # Example from hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4
        quant_config = {"bits": 4, "quant_method": "gptq", "group_size": 128}
        model_config = ModelConfig.__new__(ModelConfig)
        model_config._parse_quant_hf_config = MagicMock(return_value=quant_config)

        expected = "quant=gptq, bits=4"
        result = model_config.get_quantization_config_log_str()
        print(f"\n[Test Llama GPTQ] Result: {result}")
        self.assertEqual(result, expected)

    def test_awq_config(self):
        quant_config = {
            "quant_method": "awq",
            "bits": 4,
            "group_size": 128,
        }
        model_config = ModelConfig.__new__(ModelConfig)
        model_config._parse_quant_hf_config = MagicMock(return_value=quant_config)

        expected = "quant=awq, bits=4"
        result = model_config.get_quantization_config_log_str()
        print(f"\n[Test AWQ] Result: {result}")
        self.assertEqual(result, expected)

    def test_modelopt_nvfp4(self):
        quant_config = {"quant_method": "modelopt_fp4", "quant_algo": "NVFP4"}
        model_config = ModelConfig.__new__(ModelConfig)
        model_config._parse_quant_hf_config = MagicMock(return_value=quant_config)

        expected = "quant=modelopt_fp4, quant_algo=NVFP4"
        result = model_config.get_quantization_config_log_str()
        print(f"\n[Test ModelOpt] Result: {result}")
        self.assertEqual(result, expected)

    def test_no_quant_config(self):
        model_config = ModelConfig.__new__(ModelConfig)
        model_config._parse_quant_hf_config = MagicMock(return_value=None)

        result = model_config.get_quantization_config_log_str()
        print(f"\n[Test No Quant] Result: {result}")
        self.assertIsNone(result)


class TestInkling2HfQuantConfig(CustomTestCase):
    """Inkling2 checkpoints ship a modelopt entry in config.json and the inkling2
    precision groups in hf_quant_config.json; the latter must win."""

    CONFIG_JSON_QUANT = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    HF_QUANT_CONFIG = {
        "quant_method": "inkling2",
        "model": {"parameter_groups": []},
        "mtp": {"parameter_groups": []},
    }

    def _model_config(self, model_type, hf_quant_config=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        if hf_quant_config is not None:
            with open(os.path.join(tmp.name, "hf_quant_config.json"), "w") as f:
                json.dump(hf_quant_config, f)
        model_config = ModelConfig.__new__(ModelConfig)
        model_config.model_path = tmp.name
        model_config.hf_config = SimpleNamespace(
            model_type=model_type, quantization_config=dict(self.CONFIG_JSON_QUANT)
        )
        return model_config

    def test_inkling2_prefers_hf_quant_config(self):
        for model_type in ("inkling2", "inkling2_loop"):
            with self.subTest(model_type=model_type):
                model_config = self._model_config(model_type, self.HF_QUANT_CONFIG)
                self.assertEqual(
                    model_config._parse_quant_hf_config(), self.HF_QUANT_CONFIG
                )

    def test_inkling2_without_hf_quant_config_keeps_modelopt(self):
        model_config = self._model_config("inkling2_loop")
        quant_cfg = model_config._parse_quant_hf_config()
        self.assertEqual(quant_cfg["quant_method"], "modelopt_fp4")

    def test_other_model_ignores_hf_quant_config(self):
        model_config = self._model_config("llama", self.HF_QUANT_CONFIG)
        quant_cfg = model_config._parse_quant_hf_config()
        self.assertEqual(quant_cfg["quant_method"], "modelopt_fp4")


if __name__ == "__main__":
    unittest.main()
