import importlib
import sys
import types
import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class FakeTpuPlatform:
    device_type = "tpu"

    def is_cpu(self):
        return False

    def is_npu(self):
        return False

    def is_out_of_tree(self):
        return False

    def is_tpu(self):
        return True

    def get_default_vision_attention_backend(self):
        return "tpu"


def _without_the_plugin():
    # A None entry makes importing that module raise ImportError.
    plugin = [name for name in sys.modules if name.split(".")[0] == "sglang_tpu"]
    return {name: None for name in ["sglang_tpu", *plugin]}


class TestQwen3VLTpuCompileAnnotation(CustomTestCase):
    def test_qwen3_vl_imports_without_the_plugin_and_takes_the_platform_vit_backend(
        self,
    ):
        import sglang.srt.platforms as platforms
        import sglang.srt.utils.device as device_utils

        module_name = "sglang.srt.models.qwen3_vl"
        # Import qwen3_vl's dependencies on the real platform first, so only
        # qwen3_vl itself is evaluated under the fake TPU platform.
        importlib.import_module("sglang.srt.layers.attention.vision")
        old_module = sys.modules.pop(module_name, None)
        device_utils.is_cpu.cache_clear()
        device_utils.is_npu.cache_clear()
        device_utils.is_tpu.cache_clear()

        try:
            fake_platform = FakeTpuPlatform()
            with (
                patch.object(platforms, "_current_platform", fake_platform),
                # device.is_tpu() reads the platform bound at its import.
                patch.object(device_utils, "current_platform", fake_platform),
                # Core must not import sglang_tpu, even on TPU: the plugin
                # attaches qwen3_vl's compile policies and ViT runner.
                patch.dict(sys.modules, _without_the_plugin()),
            ):
                importlib.import_module(module_name)

                vision = sys.modules["sglang.srt.layers.attention.vision"]
                attention = object.__new__(vision.VisionAttention)
                with (
                    # #30493 retired get_global_server_args; vision.py now reads
                    # the backend override through runtime_context.get_mm().
                    patch.object(
                        vision,
                        "get_mm",
                        return_value=types.SimpleNamespace(mm_attention_backend=None),
                    ),
                    patch.object(vision, "is_cuda", return_value=False),
                    patch.object(vision, "current_platform", FakeTpuPlatform()),
                    patch.multiple(
                        vision,
                        _is_musa=False,
                        _is_hip=False,
                        _is_cpu=False,
                        _is_xpu=False,
                    ),
                ):
                    self.assertEqual(
                        attention._determine_attention_backend(None), "tpu"
                    )
                    self.assertEqual(
                        attention._determine_attention_backend("sdpa"), "sdpa"
                    )
        finally:
            sys.modules.pop(module_name, None)
            if old_module is not None:
                sys.modules[module_name] = old_module
            device_utils.is_cpu.cache_clear()
            device_utils.is_npu.cache_clear()
            device_utils.is_tpu.cache_clear()


if __name__ == "__main__":
    unittest.main()
