# SPDX-License-Identifier: Apache-2.0
"""Ling-3.3 checkpoint names that do not map one to one onto parameters."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.models import bailing_moe_v3
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PREFIX = "model.layers.3.attention."
CONFIG = BailingHybridConfig(
    architectures=["BailingMoeV3ForCausalLM"],
    hidden_size=8,
    q_lora_rank=4,
    index_compress_ratio=4,
    index_topk=2048,
    index_n_heads=2,
    num_experts=0,
    num_attention_heads=2,
    qk_nope_head_dim=2,
    v_head_dim=3,
    kv_lora_rank=4,
)


def load(weights):
    target = torch.nn.Parameter(torch.zeros(10, 4), requires_grad=False)
    params = {PREFIX + "kv_b_proj.weight": target}
    model = SimpleNamespace(
        config=CONFIG,
        num_fused_shared_experts=0,
        quant_config=None,
        model=SimpleNamespace(start_layer=0, end_layer=4, layer_group_size=4),
        named_parameters=params.items,
        post_load_weights=Mock(),
    )
    with patch.object(bailing_moe_v3, "is_linear_layer", return_value=False):
        bailing_moe_v3.BailingMoeV3ForCausalLM.load_weights(model, weights)
    return target


class TestLing33Weights(CustomTestCase):
    k = torch.arange(16, dtype=torch.bfloat16).view(2, 2, 4)
    v = torch.arange(24, dtype=torch.bfloat16).view(2, 4, 3) + 20

    def test_split_mla_projections_interleave_by_head(self):
        """The checkpoint stores w_kc / w_vc, in either order, and no kv_b_proj."""
        want = torch.cat([self.k[0], self.v[0].T, self.k[1], self.v[1].T]).float()
        split = [(PREFIX + "w_vc", self.v), (PREFIX + "w_kc", self.k)]
        torch.testing.assert_close(load(split), want)
        torch.testing.assert_close(load(split[::-1]), want)

    def test_half_a_projection_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "Incomplete Ling MLA projections"):
            load([(PREFIX + "w_kc", self.k)])

    def test_exclusions_match_whole_modules(self):
        """mlp.gate must not unquantize gate_up_proj, and the experts regex, which
        names the container, must not unquantize the experts."""
        quant = Fp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "modules_to_not_convert": [
                    "model.layers.7.attention.indexer",
                    "model.layers.7.attention.kv_b_proj",
                    "model.layers.7.mlp.gate",
                    "^model\\.layers\\.[0-9]+\\.mlp\\.experts$",
                ],
            }
        )
        # The VL wrapper nests the decoder one "model." deeper.
        layer = "model.model.layers.7."
        for name, skipped in (
            ("attention.indexer.wq_b", True),
            ("attention.kv_b_proj", True),
            ("attention.q_b_proj", False),
            ("mlp.gate", True),
            ("mlp.gate_up_proj", False),
            ("mlp.experts", False),
            ("mlp.shared_experts.gate_up_proj", False),
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    is_layer_skipped(layer + name, quant.ignored_layers), skipped
                )


class TestLingSparseAttentionOutput(CustomTestCase):
    def test_the_indexer_selection_stays_inside_the_layer(self):
        """The decoder's residual boundary takes one tensor, not (output, top-k)."""
        mla = bailing_moe_v3.DsV3MLA
        attention = object.__new__(mla)
        output = torch.ones(2, 4)
        state = (None, None, None, ("q",))
        for core_output in ((output, None), (output, torch.zeros(2, 1)), output):
            with (
                patch.object(mla, "forward_prepare", return_value=state),
                patch.object(mla, "_forward_gated", return_value="gate"),
                patch.object(mla, "forward_core", return_value=core_output) as core,
            ):
                got = mla.forward(attention, None, None, None, None)
            self.assertIs(got, output)
            self.assertEqual(core.call_args.args[0][3], ("q", "gate"))


if __name__ == "__main__":
    unittest.main()
