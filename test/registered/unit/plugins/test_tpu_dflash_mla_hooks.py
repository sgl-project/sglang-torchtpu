"""CPU contracts for the MLA DFlash draft hooks (sglang_tpu.hooks.dflash_mla)."""

from __future__ import annotations

import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

from transformers import PretrainedConfig

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.models.dflash import (
    DFlash2DraftModel,
    DFlashAttention,
    DFlashDecoderLayer,
)
from sglang.srt.plugins.hook_registry import HookRegistry
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import hooks
from sglang_tpu.hooks.dflash_mla import dflash_mla_head_dims
from sglang_tpu.models.dflash_mla import DFlashMLAAttention

register_tpu_ci(est_time=3, suite="stage-a-test-tpu-unit", chips=1)


_LAYER_INIT = "sglang.srt.models.dflash.DFlashDecoderLayer.__init__"


def _draft_config(modes: dict, archs=("DFlash2DraftModel",)):
    return SimpleNamespace(
        architectures=list(archs),
        num_hidden_layers=1,
        dflash_config={"block_size": 8, **modes},
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        num_attention_heads=64,
        num_key_value_heads=64,
    )


def _model_config(hf_config):
    # _derive_model_shapes' result for the Kimi-K3.1 draft: config.head_dim is the rope dim.
    return SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_config,
        attention_arch=AttentionArch.MLA,
        head_dim=64,
        v_head_dim=128,
        swa_head_dim=64,
        swa_v_head_dim=128,
        get_total_num_kv_heads=lambda: hf_config.num_key_value_heads,
    )


def _tiny_draft_config(modes: dict):
    # DFlash2 with SpecForge MLA fields; GQA layers read head_dim / num_key_value_heads.
    return PretrainedConfig(
        architectures=["DFlash2DraftModel"],
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        rope_theta=10000.0,
        max_position_embeddings=64,
        q_lora_rank=None,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        rope_interleave=True,
        dflash_config={
            "block_size": 4,
            "target_layer_ids": [0],
            "selector_rank": 2,
            "selector_top_k": 2,
            **modes,
        },
    )


class TestDFlashMlaHooks(CustomTestCase):
    def test_head_dims(self):
        """Only an MLA DFlash draft takes the expanded (nope + rope) head dims."""
        mha, mla = AttentionArch.MHA, AttentionArch.MLA
        for hf_config, want, arch in (
            (_draft_config({"attention_mode": "mla"}), (192, 128), mha),
            (_draft_config({"attention_modes": ["mla"]}), (192, 128), mha),
            (_draft_config({}), (64, 128), mla),
            (_draft_config({"attention_mode": "gqa"}), (64, 128), mla),
            (
                _draft_config(
                    {"attention_mode": "mla"},
                    archs=("KimiK31ForConditionalGeneration",),
                ),
                (64, 128),
                mla,
            ),
        ):
            with self.subTest(hf_config=hf_config):
                mc = _model_config(hf_config)
                dflash_mla_head_dims(None, mc)
                self.assertEqual((mc.head_dim, mc.v_head_dim), want)
                self.assertEqual((mc.swa_head_dim, mc.swa_v_head_dim), want)
                self.assertIs(mc.attention_arch, arch)

    def test_mla_draft_needs_one_kv_head_per_attention_head(self):
        hf_config = _draft_config({"attention_mode": "mla"})
        hf_config.num_key_value_heads = 8
        with self.assertRaisesRegex(ValueError, "num_key_value_heads"):
            dflash_mla_head_dims(None, _model_config(hf_config))

    def test_draft_model_builds_tpu_attention(self):
        """Core's DFlash2DraftModel built under the registered hook serves an MLA
        draft (either mode spelling) with the TPU MHA attention, a GQA draft with
        core's."""
        self.enterContext(get_context().override_server_args())
        self.enterContext(get_parallel().override(tp_size=1, tp_rank=0, tp_group=None))
        # CPU runners have no CUDA rope kernel; keep RoPE on the native path.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        self.enterContext(patch.object(HookRegistry, "_hooks", defaultdict(list)))
        self.enterContext(patch.object(HookRegistry, "_patched", set()))
        # Restores the unhooked constructor when the test ends.
        self.enterContext(
            patch.object(DFlashDecoderLayer, "__init__", DFlashDecoderLayer.__init__)
        )
        for target, hook, hook_type in hooks.HOOKS:
            if target == _LAYER_INIT:
                HookRegistry.register(target, hook, hook_type)
        HookRegistry.apply_hooks()
        self.assertIn(_LAYER_INIT, HookRegistry._patched)

        for modes, is_mla, want in (
            ({"attention_mode": "mla"}, True, DFlashMLAAttention),
            ({"attention_modes": ["mla"]}, True, DFlashMLAAttention),
            ({}, False, DFlashAttention),
        ):
            with self.subTest(modes=modes):
                model = DFlash2DraftModel(_tiny_draft_config(modes))
                self.assertIs(model.draft_config.is_mla, is_mla)
                self.assertIs(type(model.layers[0].self_attn), want)


if __name__ == "__main__":
    unittest.main()
