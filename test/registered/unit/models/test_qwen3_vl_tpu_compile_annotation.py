import importlib
import sys
import types
import unittest
from unittest.mock import patch

from sglang.srt.compilation.support_torch_compile import (
    CompilePolicy,
    get_torch_compile_policy,
)
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)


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

    def supports_torch_compile(self):
        return True


class FakeViTTpuCompileRunner:
    pass


class FakeQwen3VLVisionTpuCompilePolicy(CompilePolicy):
    platform = "tpu"
    backend = "tpu"


class FakeQwen3VLDecoderTpuCompilePolicy(CompilePolicy):
    platform = "tpu"


def _stub_tpu_modules():
    attention_module = types.ModuleType("sglang_tpu.attention_pallas")
    attention_module._get_vision_flash_op = lambda: None

    vit_module = types.ModuleType("sglang_tpu.graph_runner.vit_tpu_compile_runner")
    vit_module.ViTTpuCompileRunner = FakeViTTpuCompileRunner
    vit_module.VisionTpuCompilePolicy = FakeQwen3VLVisionTpuCompilePolicy
    vit_module.Qwen3VLVisionTpuCompilePolicy = FakeQwen3VLVisionTpuCompilePolicy

    decoder_policy_module = types.ModuleType(
        "sglang_tpu.compilation.decoder_compile_policy"
    )
    decoder_policy_module.DecoderTpuCompilePolicy = FakeQwen3VLDecoderTpuCompilePolicy
    decoder_policy_module.Qwen3VLDecoderTpuCompilePolicy = (
        FakeQwen3VLDecoderTpuCompilePolicy
    )

    return {
        attention_module.__name__: attention_module,
        vit_module.__name__: vit_module,
        decoder_policy_module.__name__: decoder_policy_module,
    }


class TestQwen3VLTpuCompileAnnotation(CustomTestCase):
    def test_qwen3_vl_decoder_policy_is_attached_to_class_forward(self):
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
                patch.dict(sys.modules, _stub_tpu_modules()),
            ):
                qwen3_vl = importlib.import_module(module_name)

                policy = get_torch_compile_policy(qwen3_vl.Qwen3LLMModel)
                self.assertIs(policy, FakeQwen3VLDecoderTpuCompilePolicy)
                self.assertEqual(policy.platform, "tpu")

                vision_policy = get_torch_compile_policy(qwen3_vl.Qwen3VLMoeVisionModel)
                self.assertIs(vision_policy, FakeQwen3VLVisionTpuCompilePolicy)
                self.assertEqual(vision_policy.platform, "tpu")
                self.assertIs(
                    qwen3_vl.graph_runners_dict["tpu"], FakeViTTpuCompileRunner
                )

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
                    patch.multiple(
                        vision,
                        _is_tpu=True,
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
