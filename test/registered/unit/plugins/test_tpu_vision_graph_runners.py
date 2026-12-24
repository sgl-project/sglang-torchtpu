"""The plugin supplies the TPU compile runner of each core vision encoder that
asks the vision graph runner registry for one, and annotates the encoder's class
when it builds the runner (the EPD encode server reads the annotation without
TpuGraphRunner)."""

import importlib
import inspect
import re
import sys
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.compilation.support_torch_compile import (
    _COMPILE_POLICY_ATTR,
    CompilePolicy,
    get_torch_compile_policy,
)
from sglang.srt.multimodal import vision_graph_runner_registry as registry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation import core_compile_annotations
from sglang_tpu.graph_runner.vision_graph_runners import (
    register_vision_graph_runners,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# model kind -> (core module, encoder class, plugin runner module, runner, policy)
ENCODERS = {
    "qwen3_vl": (
        "sglang.srt.models.qwen3_vl",
        "Qwen3VLMoeVisionModel",
        "sglang_tpu.graph_runner.vit_tpu_compile_runner",
        "ViTTpuCompileRunner",
        "Qwen3VLVisionTpuCompilePolicy",
    ),
    "kimi_k25": (
        "sglang.srt.models.kimi_k25",
        "MoonViT3dEncoder",
        "sglang_tpu.graph_runner.moonvit_tpu_compile_runner",
        "MoonVitTpuCompileRunner",
        "MoonVitTpuCompilePolicy",
    ),
    "gemma4_vision": (
        "sglang.srt.models.gemma4_vision",
        "Gemma4VisionEncoder",
        "sglang_tpu.graph_runner.gemma4_vision_tpu_compile_runner",
        "Gemma4VisionTpuCompileRunner",
        "Gemma4VisionTpuCompilePolicy",
    ),
}


class _FakeRunner:
    supports_segment_ids = True

    def __init__(self, encoder):
        self.encoder = encoder


def _fake_runner_modules():
    # The real runner modules import TorchTPU; the factories only need names.
    modules = {}
    for _, _, runner_module, runner_name, policy_name in ENCODERS.values():
        module = types.ModuleType(runner_module)
        setattr(module, runner_name, type(runner_name, (_FakeRunner,), {}))
        setattr(module, policy_name, type(policy_name, (CompilePolicy,), {}))
        modules[runner_module] = module
    return modules


def _drop_policy(cls):
    if _COMPILE_POLICY_ATTR in vars(cls):
        delattr(cls, _COMPILE_POLICY_ATTR)


class TestTpuVisionGraphRunners(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.encoder_classes = {
            kind: getattr(importlib.import_module(module), class_name)
            for kind, (module, class_name, *_) in ENCODERS.items()
        }

    def setUp(self):
        factories = patch.dict(registry._FACTORIES, clear=True)
        factories.start()
        self.addCleanup(factories.stop)
        self.runner_modules = _fake_runner_modules()
        modules = patch.dict(sys.modules, self.runner_modules)
        modules.start()
        self.addCleanup(modules.stop)
        # Only these encoders are under test: hide the other annotated model
        # modules an earlier test may have loaded (restored with sys.modules).
        under_test = {module for module, *_ in ENCODERS.values()}
        for boundary in core_compile_annotations.CORE_COMPILE_BOUNDARIES:
            if boundary.module not in under_test:
                sys.modules.pop(boundary.module, None)
        for cls in self.encoder_classes.values():
            # Core no longer annotates the class itself, on any platform.
            self.assertNotIn(_COMPILE_POLICY_ATTR, vars(cls))
            self.addCleanup(_drop_policy, cls)
        register_vision_graph_runners()

    def _build(self, kind):
        return registry.create_vision_graph_runner(
            kind, torch.nn.Identity(), device_type="tpu"
        )

    def test_core_encoders_ask_for_the_kinds_the_plugin_registers(self):
        asked = set()
        for module, *_ in ENCODERS.values():
            source = inspect.getsource(importlib.import_module(module))
            asked.update(re.findall(r'create_vision_graph_runner\(\s*"(\w+)"', source))
        # Every pair is TPU-only: other devices keep the in-tree runner.
        self.assertEqual(set(registry._FACTORIES), {(kind, "tpu") for kind in asked})

    def test_each_runner_is_built_and_its_encoder_class_annotated(self):
        built = []
        for kind, (_, _, runner_module, runner_name, policy_name) in ENCODERS.items():
            with self.subTest(kind=kind):
                runner = self._build(kind)
                built.append(kind)
                module = self.runner_modules[runner_module]
                self.assertIsInstance(runner, getattr(module, runner_name))
                self.assertIs(
                    get_torch_compile_policy(self.encoder_classes[kind]),
                    getattr(module, policy_name),
                )
                # Only the encoder's own model module is annotated, as when the
                # annotation ran at that module's import.
                for other in ENCODERS.keys() - built:
                    self.assertIsNone(
                        get_torch_compile_policy(self.encoder_classes[other])
                    )

    def test_moonvit_without_segment_id_attention_gets_no_runner(self):
        _, _, runner_module, runner_name, _ = ENCODERS["kimi_k25"]
        runner_cls = getattr(self.runner_modules[runner_module], runner_name)
        with patch.object(runner_cls, "supports_segment_ids", False):
            self.assertIsNone(self._build("kimi_k25"))


if __name__ == "__main__":
    unittest.main()
