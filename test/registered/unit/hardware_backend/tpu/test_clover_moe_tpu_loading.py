# SPDX-License-Identifier: Apache-2.0
"""CloverMoeModelLM construction and BD-GDN weight loading through the TPU layer arm.

Qwen3.5's TPU arm builds its GDN layers from portable torch modules, so patching
``_is_tpu`` lets the model build and load weights on a CPU-only runner.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.configs.clover_moe import CloverMoeConfig
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.models import qwen3_5
from sglang.srt.models.clover_moe import (
    CloverAttentionDecoderLayer,
    CloverGatedDeltaNet,
    CloverLinearDecoderLayer,
    CloverMoeModelLM,
    CloverSparseMoeBlock,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


def _tiny_clover_config(num_hidden_layers: int = 4) -> CloverMoeConfig:
    return CloverMoeConfig(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_shared_experts=1,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=1024,
        full_attention_interval=4,
        block_size=32,
        mask_token_id=100,
    )


def _synthetic_hf_weights(cfg: CloverMoeConfig) -> dict[str, torch.Tensor]:
    torch.manual_seed(42)
    dtype = torch.bfloat16
    weights: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(
            cfg.vocab_size, cfg.hidden_size, dtype=dtype
        ),
        "model.norm.weight": torch.randn(cfg.hidden_size, dtype=dtype),
        "lm_head.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=dtype),
    }

    kh, vh = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    kd, vd = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    channels = 2 * kh * kd + vh * vd
    width = cfg.linear_conv_kernel_dim

    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = torch.randn(
            cfg.hidden_size, dtype=dtype
        )
        weights[f"{p}.post_attention_layernorm.weight"] = torch.randn(
            cfg.hidden_size, dtype=dtype
        )
        weights[f"{p}.mlp.gate.weight"] = torch.randn(
            cfg.num_experts, cfg.hidden_size, dtype=dtype
        )
        weights[f"{p}.mlp.experts.gate_up_proj"] = torch.randn(
            cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size, dtype=dtype
        )
        weights[f"{p}.mlp.experts.down_proj"] = torch.randn(
            cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, dtype=dtype
        )
        weights[f"{p}.mlp.shared_expert.gate_proj.weight"] = torch.randn(
            cfg.shared_expert_intermediate_size, cfg.hidden_size, dtype=dtype
        )
        weights[f"{p}.mlp.shared_expert.up_proj.weight"] = torch.randn(
            cfg.shared_expert_intermediate_size, cfg.hidden_size, dtype=dtype
        )
        weights[f"{p}.mlp.shared_expert.down_proj.weight"] = torch.randn(
            cfg.hidden_size, cfg.shared_expert_intermediate_size, dtype=dtype
        )
        weights[f"{p}.mlp.shared_expert_gate.weight"] = torch.randn(
            1, cfg.hidden_size, dtype=dtype
        )

        if cfg.layer_types[i] == "linear_attention":
            lp = f"{p}.linear_attn"
            weights[f"{lp}.conv1d.weight"] = torch.randn(
                channels, 1, width, dtype=dtype
            )
            weights[f"{lp}.conv_right_weight"] = torch.randn(
                channels, 1, width - 1, dtype=dtype
            )
            weights[f"{lp}.in_proj_qkv.weight"] = torch.randn(
                channels, cfg.hidden_size, dtype=dtype
            )
            weights[f"{lp}.in_proj_z.weight"] = torch.randn(
                vh * vd, cfg.hidden_size, dtype=dtype
            )
            weights[f"{lp}.in_proj_a.weight"] = torch.randn(
                vh, cfg.hidden_size, dtype=dtype
            )
            weights[f"{lp}.in_proj_b.weight"] = torch.randn(
                vh, cfg.hidden_size, dtype=dtype
            )
            weights[f"{lp}.A_log"] = torch.randn(vh, dtype=torch.float32)
            weights[f"{lp}.dt_bias"] = torch.randn(vh, dtype=dtype)
            weights[f"{lp}.bd_softmax_logit_scale"] = torch.linspace(
                8.0, 12.0, vh, dtype=torch.float32
            )
            weights[f"{lp}.bd_softmax_history_bias"] = torch.linspace(
                3.0, 7.0, vh, dtype=torch.float32
            )
            weights[f"{lp}.bd_softmax_history_c"] = torch.linspace(
                0.5, 2.5, vh, dtype=torch.float32
            )
            weights[f"{lp}.norm.weight"] = torch.randn(vd, dtype=dtype)
            weights[f"{lp}.out_proj.weight"] = torch.randn(
                cfg.hidden_size, vh * vd, dtype=dtype
            )
        else:
            ap = f"{p}.self_attn"
            weights[f"{ap}.q_proj.weight"] = torch.randn(
                cfg.num_attention_heads * cfg.head_dim * 2,
                cfg.hidden_size,
                dtype=dtype,
            )
            weights[f"{ap}.k_proj.weight"] = torch.randn(
                cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size, dtype=dtype
            )
            weights[f"{ap}.v_proj.weight"] = torch.randn(
                cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size, dtype=dtype
            )
            weights[f"{ap}.o_proj.weight"] = torch.randn(
                cfg.hidden_size,
                cfg.num_attention_heads * cfg.head_dim,
                dtype=dtype,
            )
            weights[f"{ap}.q_norm.weight"] = torch.randn(cfg.head_dim, dtype=dtype)
            weights[f"{ap}.k_norm.weight"] = torch.randn(cfg.head_dim, dtype=dtype)

    return weights


class TestCloverMoeTpuArmLoading(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist()
        override = get_context().override_server_args(tp_size=1, device="cpu")
        override.install()
        cls.addClassCleanup(override.restore)
        for target in (
            "sglang.srt.models.qwen3_5._is_tpu",
            "sglang.srt.layers.rotary_embedding.base._is_tpu",
        ):
            p = patch(target, True)
            p.start()
            cls.addClassCleanup(p.stop)

    def test_full_weight_loading_and_bd_gdn_params(self):
        cfg = _tiny_clover_config()
        hf_weights = _synthetic_hf_weights(cfg)

        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = CloverMoeModelLM(config=cfg, quant_config=None)
        finally:
            torch.set_default_dtype(default_dtype)

        self.assertIsInstance(model.model.layers[0], CloverLinearDecoderLayer)
        self.assertIsInstance(model.model.layers[0].linear_attn, CloverGatedDeltaNet)
        self.assertIsInstance(model.model.layers[3], CloverAttentionDecoderLayer)

        loaded = model.load_weights(hf_weights.items())
        expected_params = set(dict(model.named_parameters()).keys())
        self.assertEqual(loaded, expected_params)

        gdn0 = model.model.layers[0].linear_attn
        torch.testing.assert_close(
            gdn0.conv_right_weight,
            hf_weights["model.layers.0.linear_attn.conv_right_weight"],
        )
        torch.testing.assert_close(
            gdn0.bd_softmax_logit_scale,
            hf_weights["model.layers.0.linear_attn.bd_softmax_logit_scale"],
        )
        torch.testing.assert_close(
            gdn0.bd_softmax_history_bias,
            hf_weights["model.layers.0.linear_attn.bd_softmax_history_bias"],
        )
        torch.testing.assert_close(
            gdn0.bd_softmax_history_c,
            hf_weights["model.layers.0.linear_attn.bd_softmax_history_c"],
        )

    def test_missing_bd_gdn_weight_fails_loading(self):
        cfg = _tiny_clover_config()
        hf_weights = _synthetic_hf_weights(cfg)
        del hf_weights["model.layers.1.linear_attn.bd_softmax_history_c"]

        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = CloverMoeModelLM(config=cfg, quant_config=None)
        finally:
            torch.set_default_dtype(default_dtype)

        with self.assertRaisesRegex(
            ValueError, "layers.1.linear_attn.bd_softmax_history_c"
        ):
            model.load_weights(hf_weights.items())

    def test_tp_sharded_bd_gdn_weight_loading(self):
        cfg = _tiny_clover_config()
        hf_weights = _synthetic_hf_weights(cfg)
        full_right = hf_weights["model.layers.0.linear_attn.conv_right_weight"]
        full_scale = hf_weights["model.layers.0.linear_attn.bd_softmax_logit_scale"]
        key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        q_full, k_full, v_full = full_right.split([key_dim, key_dim, val_dim], dim=0)

        tp_size = 2
        for tp_rank in range(tp_size):
            default_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                with patch(
                    "sglang.srt.layers.linear.get_parallel",
                    return_value=type(
                        "P",
                        (),
                        {
                            "attn_tp_group": None,
                            "tp_group": None,
                            "attn_tp_rank": tp_rank,
                            "attn_tp_size": tp_size,
                            "tp_rank": tp_rank,
                            "tp_size": tp_size,
                        },
                    )(),
                ):
                    gdn = CloverGatedDeltaNet(config=cfg, layer_id=0)
            finally:
                torch.set_default_dtype(default_dtype)
            gdn.conv_right_weight.weight_loader(gdn.conv_right_weight, full_right)
            gdn.bd_softmax_logit_scale.weight_loader(
                gdn.bd_softmax_logit_scale, full_scale
            )

            expected_right = torch.cat(
                [
                    q_full.chunk(tp_size, dim=0)[tp_rank],
                    k_full.chunk(tp_size, dim=0)[tp_rank],
                    v_full.chunk(tp_size, dim=0)[tp_rank],
                ],
                dim=0,
            )
            torch.testing.assert_close(gdn.conv_right_weight, expected_right)
            torch.testing.assert_close(
                gdn.bd_softmax_logit_scale,
                full_scale.chunk(tp_size, dim=0)[tp_rank],
            )

    def test_preview_wiring(self):
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = CloverMoeModelLM(config=_tiny_clover_config(), quant_config=None)
        finally:
            torch.set_default_dtype(default_dtype)

        attn_layer = model.model.layers[3]
        self.assertIs(
            attn_layer.attn_preview.attn_type, AttentionType.DECODER_BIDIRECTIONAL
        )
        self.assertIsInstance(attn_layer.mlp, CloverSparseMoeBlock)
        self.assertIsInstance(model.model.layers[0].mlp, CloverSparseMoeBlock)
        self.assertTrue(model.logits_processor.return_full_logits)

    def test_gdn_cpu_fusion_flag_settled_off_cpu(self):
        cfg = _tiny_clover_config()
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with patch.object(qwen3_5, "_is_cpu", False):
                gdn_tpu = CloverGatedDeltaNet(config=cfg, layer_id=0)
            with patch.object(qwen3_5, "_is_cpu", True):
                gdn_cpu = CloverGatedDeltaNet(config=cfg, layer_id=0)
        finally:
            torch.set_default_dtype(default_dtype)

        self.assertIsNone(gdn_tpu._fused_input_proj_cpu_enabled._creator)
        self.assertFalse(gdn_tpu._fused_input_proj_cpu_enabled.value)
        self.assertIsNotNone(gdn_cpu._fused_input_proj_cpu_enabled._creator)


if __name__ == "__main__":
    unittest.main()
