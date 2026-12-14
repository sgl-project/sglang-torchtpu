# SPDX-License-Identifier: Apache-2.0
"""In-tree defaults of the MoE method hooks a platform plugin may override."""

import unittest
from unittest.mock import patch

import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationStrategy

from sglang.srt.layers.quantization import fp8
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe import (
    CompressedTensorsWNA16MoE,
)
from sglang.srt.plugins import oot_classes
from sglang.srt.plugins.oot_classes import (
    clear_oot_replacements,
    oot_base_class,
    register_oot_replacement,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _PluginWNA16MoE(CompressedTensorsWNA16MoE):
    pass


def _wna16_scheme():
    config = CompressedTensorsConfig({}, [], "pack-quantized", {}, [])
    weight_quant = QuantizationArgs(
        num_bits=4, strategy=QuantizationStrategy.GROUP, group_size=128
    )
    return config._get_wna16_moe_scheme(weight_quant, None)


class TestMoeMethodSeams(CustomTestCase):
    def setUp(self):
        # Test on an empty registry; put back what an earlier test registered.
        saved = dict(oot_classes._OOT_REPLACEMENTS)

        def restore():
            clear_oot_replacements()
            for base, replacement in saved.items():
                register_oot_replacement(base, replacement)

        clear_oot_replacements()
        self.addCleanup(restore)

    def test_wna16_scheme_selection_keeps_the_in_tree_scheme(self):
        self.assertIs(type(_wna16_scheme()), CompressedTensorsWNA16MoE)

    def test_loader_names_a_replaced_scheme_by_its_in_tree_class(self):
        register_oot_replacement(CompressedTensorsWNA16MoE, _PluginWNA16MoE)
        scheme = _wna16_scheme()
        self.assertIs(type(scheme), _PluginWNA16MoE)
        # FusedMoE's transposed-weight check compares this name.
        self.assertEqual(
            oot_base_class(type(scheme)).__name__, "CompressedTensorsWNA16MoE"
        )

    def test_fp8_moe_hooks_keep_the_in_tree_behaviour(self):
        method = fp8.Fp8MoEMethod(fp8.Fp8Config(is_checkpoint_fp8_serialized=True))
        self.assertFalse(method.keep_fp4_weights_packed)
        weight = torch.ones(2, 2)
        with patch.object(fp8, "scaled_fp8_quant", return_value="quantized") as quant:
            self.assertEqual(method._quantize_weight(weight), "quantized")
        quant.assert_called_once_with(weight, None)
        self.assertIsNone(method._prepare_weights_for_backend(torch.nn.Module()))


if __name__ == "__main__":
    unittest.main()
