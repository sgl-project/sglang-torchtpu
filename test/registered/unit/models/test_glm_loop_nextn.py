"""Unit tests for GLM LoopLM: the MTP/NextN draft head (srt/models/glm_loop_nextn),
the attention-backend capability check and the EP placement alias check."""

from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.configs.glm_loop import GlmLoopTextConfig, resolve_glm_loop_layout
from sglang.srt.configs.model_config import is_deepseek_dsa
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.models.glm_loop import (
    check_glm_loop_expert_location,
    iter_glm_loop_nextn_weights,
    iter_glm_loop_weights,
    require_loop_prefix_attention,
)
from sglang.srt.models.glm_loop_nextn import GlmLoopForConditionalGenerationNextN
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

PRELUDE, LOOP, CYCLES, CODA = 3, 4, 2, 2
PHYSICAL = PRELUDE + LOOP + CODA
# Slot 9 is a later-cycle slot, and also the MTP head's physical id.
MTP = PHYSICAL
EFFECTIVE = PRELUDE + CYCLES * LOOP + CODA


def make_config(quantization_config=None):
    return GlmLoopTextConfig(
        architectures=["GlmLoopForConditionalGeneration"],
        num_hidden_layers=PHYSICAL,
        hidden_size=8,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        qk_rope_head_dim=8,
        loop_prelude_layers=PRELUDE,
        loop_layers=LOOP,
        loop_cycles=CYCLES,
        loop_coda_layers=CODA,
        loop_swa_window=128,
        layer_types=["indexed_attention"] * PHYSICAL,
        mlp_layer_types=["dense"] * 2 + ["sparse"] * (PHYSICAL - 2),
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [1, 1, 2],
            "rope_theta": 1000000,
        },
        quantization_config=quantization_config,
    )


class TestGlmLoopNextNWeights(CustomTestCase):
    def test_draft_keeps_only_the_physical_mtp_layer_at_the_effective_id(self):
        layout = resolve_glm_loop_layout(make_config())
        self.assertEqual((layout.physical_layers, layout.effective_layers), (MTP, 13))
        names = [
            f"model.language_model.layers.{MTP}.eh_proj.weight",
            f"model.layers.{MTP}.self_attn.indexer.wk.weight",
            "model.language_model.layers.5.self_attn.q_a_proj.weight",
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
        ]
        draft = [
            n
            for n, _ in iter_glm_loop_nextn_weights([(n, None) for n in names], layout)
        ]
        self.assertEqual(
            draft,
            [
                f"model.layers.{EFFECTIVE}.eh_proj.weight",
                f"model.layers.{EFFECTIVE}.self_attn.indexer.wk.weight",
            ],
        )
        # The target never loads the MTP layer into the later-cycle slot of that id.
        target = [
            n for n, _ in iter_glm_loop_weights([(n, None) for n in names], layout)
        ]
        self.assertNotIn(f"model.layers.{MTP}.self_attn.indexer.wk.weight", target)
        self.assertNotIn(f"model.layers.{MTP}.eh_proj.weight", target)

    def test_draft_loader_fuses_the_query_and_kv_down_projections(self):
        """The shared loader fills the fused q_a/kv_a projection only with that
        fusion on; without it the draft attention reads uninitialized memory."""
        config = make_config()
        draft = object.__new__(GlmLoopForConditionalGenerationNextN)
        nn.Module.__init__(draft)
        draft.config = config
        calls = []

        def shared_loader(model, weights, is_nextn=False):
            fused = getattr(model, "fuse_qkv_a_proj", False)
            calls.append((fused, [name for name, _ in weights], is_nextn))

        ckpt = f"model.language_model.layers.{MTP}.self_attn"
        with patch.object(
            Glm5NextForConditionalGeneration, "load_weights", shared_loader
        ):
            draft.load_weights(
                [
                    (f"{ckpt}.q_a_proj.weight", None),
                    (f"{ckpt}.kv_a_proj_with_mqa.weight", None),
                    ("model.language_model.layers.0.self_attn.q_a_proj.weight", None),
                ]
            )

        layer = f"model.layers.{EFFECTIVE}.self_attn"
        self.assertEqual(
            calls,
            [
                (
                    True,
                    [f"{layer}.q_a_proj.weight", f"{layer}.kv_a_proj_with_mqa.weight"],
                    True,
                )
            ],
        )


class TestGlmLoopNextNQuantExclusions(CustomTestCase):
    def test_physical_mtp_exclusions_name_the_draft_modules(self):
        """Exclusions keep the MTP head's physical id; the draft must still find
        its BF16 modules, or they are built FP8 and load garbage."""
        config = make_config(
            quantization_config={
                "quant_method": "fp8",
                "ignore": [
                    f"model.language_model.layers.{MTP}.eh_proj",
                    f"model.language_model.layers.{MTP}.self_attn.indexer.weights_proj",
                    f"model.language_model.layers.{MTP}.mlp.gate",
                ],
            }
        )
        mapper = GlmLoopForConditionalGenerationNextN.get_hf_to_sglang_mapper(config)
        mapped = mapper.apply_list(config.quantization_config["ignore"])
        for module in (
            "model.eh_proj",
            "model.decoder.self_attn.indexer.weights_proj",
            "model.decoder.mlp.gate",
        ):
            self.assertIn(module, mapped)

    def test_draft_architecture_is_dsa(self):
        config = make_config()
        config.architectures = ["GlmLoopForConditionalGenerationNextN"]
        self.assertTrue(is_deepseek_dsa(config))


class TestLoopPrefixAttentionBackend(CustomTestCase):
    def test_a_backend_without_it_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "loop_prefix_layer_id"):
            require_loop_prefix_attention(AttentionBackend())

    def test_a_backend_declaring_it_is_accepted(self):
        class LoopBackend(AttentionBackend):
            supports_loop_prefix_attention = True

        require_loop_prefix_attention(LoopBackend())


class TestGlmLoopExpertPlacement(CustomTestCase):
    def test_alias_slots_must_share_their_source_row(self):
        """A later-cycle slot runs on its cycle-0 slot's expert weights, placed by
        that slot's row; routing it by a different row picks the wrong experts."""
        layout = resolve_glm_loop_layout(make_config())
        rows = torch.arange(8).repeat(EFFECTIVE, 1)
        for dst_slot, src_slot in layout.alias_pairs:
            rows[src_slot] = rows[dst_slot] = torch.arange(8).roll(src_slot)
        check_glm_loop_expert_location(layout, rows)

        dst_slot, src_slot = layout.alias_pairs[-1]
        rows[dst_slot] = rows[src_slot].roll(1)
        with self.assertRaisesRegex(
            ValueError, f"slot {dst_slot} shares the expert weights of slot {src_slot}"
        ):
            check_glm_loop_expert_location(layout, rows)


if __name__ == "__main__":
    import unittest

    unittest.main()
