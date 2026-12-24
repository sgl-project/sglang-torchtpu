"""The plugin attaches TPU compile policies to core model classes it lists."""

import importlib
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.compilation.support_torch_compile import (
    _COMPILE_POLICY_ATTR,
    CompilePolicy,
    get_torch_compile_policy,
    support_torch_compile,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation import core_compile_annotations
from sglang_tpu.hooks.compile_boundaries import hook_specs as compile_boundary_hooks

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

QWEN3_VL = "sglang.srt.models.qwen3_vl"
QWEN3_5 = "sglang.srt.models.qwen3_5"
QWEN3_VL_MOE = "sglang.srt.models.qwen3_vl_moe"
GLM5_NEXT = "sglang.srt.models.glm5_next"


class FakeQwen3VLDecoderTpuCompilePolicy(CompilePolicy):
    pass


class FakeKimiK3VLDecoderTpuCompilePolicy(CompilePolicy):
    pass


class FakeQwen3VLVisionTpuCompilePolicy(CompilePolicy):
    pass


class FakeGlm5NextVisionTpuCompilePolicy(CompilePolicy):
    pass


class OtherPolicy(CompilePolicy):
    pass


def _fake_policy_module():
    # The real policy module imports TorchTPU; the annotator only needs the name.
    module = types.ModuleType("sglang_tpu.compilation.decoder_compile_policy")
    module.Qwen3VLDecoderTpuCompilePolicy = FakeQwen3VLDecoderTpuCompilePolicy
    module.KimiK3VLDecoderTpuCompilePolicy = FakeKimiK3VLDecoderTpuCompilePolicy
    vit_module = types.ModuleType("sglang_tpu.graph_runner.vit_tpu_compile_runner")
    vit_module.Qwen3VLVisionTpuCompilePolicy = FakeQwen3VLVisionTpuCompilePolicy
    glm_vit_module = types.ModuleType(
        "sglang_tpu.graph_runner.glm5_next_vit_tpu_compile_runner"
    )
    glm_vit_module.Glm5NextVisionTpuCompilePolicy = FakeGlm5NextVisionTpuCompilePolicy
    return {
        module.__name__: module,
        vit_module.__name__: vit_module,
        glm_vit_module.__name__: glm_vit_module,
    }


def _drop_policy(cls):
    if _COMPILE_POLICY_ATTR in vars(cls):
        delattr(cls, _COMPILE_POLICY_ATTR)


class TestCoreCompileAnnotations(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.qwen3_vl = importlib.import_module(QWEN3_VL)
        cls.qwen3_5 = importlib.import_module(QWEN3_5)
        cls.qwen3_vl_moe = importlib.import_module(QWEN3_VL_MOE)
        cls.glm5_next = importlib.import_module(GLM5_NEXT)

    def setUp(self):
        # Annotations are class attributes: undo them so other tests in this
        # process see the core classes as core defines them.
        for cls in (
            self.qwen3_vl.Qwen3LLMModel,
            self.qwen3_vl.Qwen3VLMoeVisionModel,
            self.qwen3_5.Qwen3_5ForCausalLM,
            self.qwen3_vl_moe.Qwen3MoeLLMModel,
            self.qwen3_vl_moe.Qwen3MoeModel,
            self.glm5_next.Glm5NextVisionModel,
            self.glm5_next.Glm5NextModel,
        ):
            self.assertNotIn(_COMPILE_POLICY_ATTR, vars(cls))
            self.addCleanup(_drop_policy, cls)
        modules_patch = patch.dict(sys.modules, _fake_policy_module())
        modules_patch.start()
        self.addCleanup(modules_patch.stop)
        # Only the Qwen3-VL, Qwen3.5 and GLM-5.x-Next boundaries are under test:
        # hide the other listed model modules an earlier test may have loaded
        # (restored with sys.modules).
        for boundary in core_compile_annotations.CORE_COMPILE_BOUNDARIES:
            if boundary.module not in (QWEN3_VL, QWEN3_5, QWEN3_VL_MOE, GLM5_NEXT):
                sys.modules.pop(boundary.module, None)

    def test_qwen3_vl_moe_decoder_gets_the_vl_decoder_policy(self):
        core_compile_annotations.annotate_core_compile_boundaries()

        self.assertIs(
            get_torch_compile_policy(self.qwen3_vl_moe.Qwen3MoeLLMModel),
            FakeQwen3VLDecoderTpuCompilePolicy,
        )
        # The text-only Qwen3-MoE decoder stays unannotated, so it keeps
        # TpuGraphRunner's whole-model fallback.
        self.assertIsNone(get_torch_compile_policy(self.qwen3_vl_moe.Qwen3MoeModel))

    def test_qwen3_vl_and_qwen3_5_decoders_get_the_vl_decoder_policy(self):
        core_compile_annotations.annotate_core_compile_boundaries()

        for cls in (self.qwen3_vl.Qwen3LLMModel, self.qwen3_5.Qwen3_5ForCausalLM):
            self.assertIs(
                get_torch_compile_policy(cls), FakeQwen3VLDecoderTpuCompilePolicy
            )
        # A class-level boundary: subclasses inherit it, including ones whose
        # __init__ bypasses Qwen3_5ForCausalLM's.
        self.assertIs(
            get_torch_compile_policy(self.qwen3_5.Qwen3_5MoeForCausalLM),
            FakeQwen3VLDecoderTpuCompilePolicy,
        )
        # The text-only Qwen3 decoder keeps TpuGraphRunner's fallback.
        self.assertIsNone(get_torch_compile_policy(self.qwen3_vl.Qwen3Model))

    def test_glm5_next_vision_encoder_gets_the_vision_policy(self):
        core_compile_annotations.annotate_core_compile_boundaries()

        self.assertIs(
            get_torch_compile_policy(self.glm5_next.Glm5NextVisionModel),
            FakeGlm5NextVisionTpuCompilePolicy,
        )
        # Glm5NextModel stays unannotated at class level so --language-model-only
        # keeps TpuGraphRunner's whole-model fallback.
        self.assertIsNone(get_torch_compile_policy(self.glm5_next.Glm5NextModel))

    def test_unloaded_model_module_is_not_imported(self):
        with patch.dict(sys.modules):
            sys.modules.pop(QWEN3_VL_MOE)
            core_compile_annotations.annotate_core_compile_boundaries()
            self.assertNotIn(QWEN3_VL_MOE, sys.modules)
        self.assertIsNone(get_torch_compile_policy(self.qwen3_vl_moe.Qwen3MoeLLMModel))

    def test_a_policy_core_already_declares_wins(self):
        support_torch_compile(self.qwen3_vl_moe.Qwen3MoeLLMModel, policy=OtherPolicy)

        core_compile_annotations.annotate_core_compile_boundaries()

        self.assertIs(
            get_torch_compile_policy(self.qwen3_vl_moe.Qwen3MoeLLMModel), OtherPolicy
        )

    def test_every_listed_boundary_names_a_real_class(self):
        for boundary in (
            *core_compile_annotations.CORE_COMPILE_BOUNDARIES,
            *core_compile_annotations.CORE_INSTANCE_COMPILE_BOUNDARIES,
        ):
            module = importlib.import_module(boundary.module)
            self.assertTrue(
                isinstance(getattr(module, boundary.class_name, None), type),
                f"{boundary.module}.{boundary.class_name} is not a class",
            )


class TestCoreInstanceCompileBoundaries(CustomTestCase):
    """The AFTER hooks on the multimodal wrappers' __init__ annotate the
    language model they built, never its class: the text-only models that
    share that class keep TpuGraphRunner's generic fallback."""

    def setUp(self):
        modules_patch = patch.dict(sys.modules, _fake_policy_module())
        modules_patch.start()
        self.addCleanup(modules_patch.stop)
        self.hooks = {target: hook for target, hook, _ in compile_boundary_hooks()}
        # Kimi-K3's policy getter reads the published server args.
        server_args = get_context().override_server_args()
        server_args.install()
        self.addCleanup(server_args.restore)

    def _hook(self, boundary):
        return self.hooks[f"{boundary.module}.{boundary.class_name}.__init__"]

    def test_each_wrapper_hook_annotates_its_language_model_instance(self):
        expected = {
            "KimiK25ForConditionalGeneration": FakeQwen3VLDecoderTpuCompilePolicy,
            "KimiK3ForConditionalGeneration": FakeKimiK3VLDecoderTpuCompilePolicy,
            "Gemma4ForConditionalGeneration": FakeQwen3VLDecoderTpuCompilePolicy,
        }
        boundaries = core_compile_annotations.CORE_INSTANCE_COMPILE_BOUNDARIES
        self.assertEqual({b.class_name for b in boundaries}, set(expected))
        for boundary in boundaries:
            with self.subTest(owner=boundary.class_name):
                language_model_cls = type("LanguageModel", (torch.nn.Module,), {})
                owner = SimpleNamespace(language_model=language_model_cls())

                self._hook(boundary)(None, owner)

                self.assertIs(
                    get_torch_compile_policy(owner.language_model),
                    expected[boundary.class_name],
                )
                self.assertIsNone(get_torch_compile_policy(language_model_cls))

    def test_an_encoder_only_wrapper_is_left_alone(self):
        for boundary in core_compile_annotations.CORE_INSTANCE_COMPILE_BOUNDARIES:
            with self.subTest(owner=boundary.class_name):
                self._hook(boundary)(None, SimpleNamespace(language_model=None))


if __name__ == "__main__":
    unittest.main()
