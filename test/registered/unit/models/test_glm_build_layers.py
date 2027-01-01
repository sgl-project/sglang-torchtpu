"""The GLM models give make_pp_layers a function that it can call."""

from types import SimpleNamespace
from unittest.mock import patch

from torch import nn

from sglang.srt.layers.utils import layer_list
from sglang.srt.models import glm5_next, glm_loop
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

ONE_STAGE = SimpleNamespace(pp_rank=0, pp_size=1)


class StubLayer(nn.Module):
    def __init__(self, config, layer_id, quant_config, prefix, alt_stream):
        super().__init__()
        self.built_as = (layer_id, prefix)


class TestGlmBuildLayers(CustomTestCase):
    def check(self, module, layer_name, model_cls, **attrs):
        config = SimpleNamespace(num_hidden_layers=3)
        model = SimpleNamespace(config=config, alt_stream=None, **attrs)
        with (
            patch.object(module, layer_name, StubLayer),
            patch.object(layer_list, "get_parallel", return_value=ONE_STAGE),
        ):
            layers, start, end = model_cls._build_layers(model, config, None, "model")
        self.assertEqual((start, end), (0, 3))
        self.assertEqual(
            [layer.built_as for layer in layers],
            [(idx, f"model.layers.{idx}") for idx in range(3)],
        )

    def test_glm5_next(self):
        self.check(glm5_next, "Glm5NextDecoderLayer", glm5_next.Glm5NextModel)

    def test_glm_loop(self):
        self.check(
            glm_loop,
            "GlmLoopDecoderLayer",
            glm_loop.GlmLoopModel,
            loop_layout=SimpleNamespace(is_loop_slot=lambda idx: False),
            _loop_alias_of={},
        )


if __name__ == "__main__":
    import unittest

    unittest.main()
