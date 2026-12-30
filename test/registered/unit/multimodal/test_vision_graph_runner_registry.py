"""A platform plugin supplies vision-encoder graph runners per (model kind, device
type); every pair it did not register keeps the encoder's in-tree default."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.multimodal import vision_graph_runner_registry as registry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _InTreeRunner:
    def __init__(self, encoder):
        self.encoder = encoder


class _PluginRunner:
    def __init__(self, encoder):
        self.encoder = encoder


class _FakePlatformPlugin:
    """Stands in for a non-CUDA platform plugin's init_backend()."""

    device_type = "fake_accel"

    def init_backend(self):
        registry.register_vision_graph_runner(
            "fake_vl", self.device_type, _PluginRunner
        )
        registry.register_vision_graph_runner(
            "fake_declining_vl", self.device_type, lambda encoder: None
        )


class TestVisionGraphRunnerRegistry(CustomTestCase):
    def setUp(self):
        factories = patch.dict(registry._FACTORIES, clear=True)
        factories.start()
        self.addCleanup(factories.stop)
        self.encoder = torch.nn.Identity()

    def test_unregistered_pair_uses_the_in_tree_default(self):
        _FakePlatformPlugin().init_backend()
        runner = registry.create_vision_graph_runner(
            "fake_vl", self.encoder, device_type="cuda", default=_InTreeRunner
        )
        self.assertIsInstance(runner, _InTreeRunner)
        self.assertIs(runner.encoder, self.encoder)

    def test_without_a_default_the_encoder_gets_no_runner(self):
        self.assertIsNone(
            registry.create_vision_graph_runner(
                "fake_vl", self.encoder, device_type="fake_accel"
            )
        )

    def test_registered_runner_replaces_the_default_on_its_device(self):
        _FakePlatformPlugin().init_backend()
        runner = registry.create_vision_graph_runner(
            "fake_vl", self.encoder, device_type="fake_accel", default=_InTreeRunner
        )
        self.assertIsInstance(runner, _PluginRunner)
        self.assertIs(runner.encoder, self.encoder)

    def test_registration_is_per_model_kind(self):
        _FakePlatformPlugin().init_backend()
        runner = registry.create_vision_graph_runner(
            "other_vl", self.encoder, device_type="fake_accel", default=_InTreeRunner
        )
        self.assertIsInstance(runner, _InTreeRunner)

    def test_a_factory_may_decline(self):
        _FakePlatformPlugin().init_backend()
        self.assertIsNone(
            registry.create_vision_graph_runner(
                "fake_declining_vl",
                self.encoder,
                device_type="fake_accel",
                default=_InTreeRunner,
            )
        )


if __name__ == "__main__":
    unittest.main()
