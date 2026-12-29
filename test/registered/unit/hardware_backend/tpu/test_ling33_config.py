# SPDX-License-Identifier: Apache-2.0
"""Ling-3.3 configuration: layer map, pooled-index aliases, RoPE and startup checks."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from parameterized import parameterized

from sglang.srt.arg_groups.model_overrides import bailing_moe_v3 as overrides
from sglang.srt.configs.bailing_hybrid import BailingMoeV3VLConfig
from sglang.srt.configs.ling import resolve_ling_sparse_config
from sglang.srt.configs.model_config import (
    get_dsa_index_kpool,
    is_deepseek_dsa,
)
from sglang.srt.layers.rotary_embedding.bailing_mrope import (
    BailingMRotaryEmbedding,
    TableFreeBailingMRotaryEmbedding,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

NUM_LAYERS = 72


def ling33_config(**text_overrides) -> BailingMoeV3VLConfig:
    """The fields of inclusionAI/Ling-3.3-flash's config.json these checks read."""
    text = dict(
        num_hidden_layers=NUM_LAYERS,
        hidden_size=4096,
        num_attention_heads=64,
        num_key_value_heads=64,
        q_lora_rank=1536,
        kv_lora_rank=512,
        rope_theta=20000000,
        partial_rotary_factor=0.5,
        max_position_embeddings=1048576,
        layer_group_size=[0 if (i + 1) % 8 == 0 else 1 for i in range(NUM_LAYERS)],
        short_conv_kernel_size=4,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
        index_compress_ratio=4,
        index_weighted_pooling=True,
        index_k_norm_type="LayerNorm",
        index_k_norm_eps=1e-6,
        indexer_rope_interleave=True,
        mrope_section=[8, 12, 12],
    )
    text.update(text_overrides)
    return BailingMoeV3VLConfig(
        architectures=["BailingMoeV3VLForConditionalGeneration"], text_config=text
    )


class TestLing33Config(CustomTestCase):
    def test_wrapper_and_text_config_describe_the_pooled_indexer(self):
        config = ling33_config()
        for cfg in (config, config.text_config):
            self.assertTrue(is_deepseek_dsa(cfg))
            self.assertEqual(get_dsa_index_kpool(cfg), 4)
            self.assertEqual(
                (cfg.index_topk, cfg.index_head_dim, cfg.index_n_heads),
                (2048, 128, 32),
            )
        sparse = resolve_ling_sparse_config(config)
        self.assertEqual((sparse.block_budget, sparse.max_valid_tokens), (512, 2051))
        self.assertEqual(sparse.k_norm_type, "layernorm")

    def test_seven_kda_layers_precede_each_sparse_layer(self):
        text = ling33_config().text_config
        self.assertEqual(text.full_attention_layer_ids, list(range(7, NUM_LAYERS, 8)))
        self.assertEqual(len(text.linear_layer_ids), 63)

    def test_checkpoints_without_an_indexer_stay_dense(self):
        """Ling-3.0 shares the architectures, so only the pooling ratio tells."""
        config = BailingMoeV3VLConfig(
            architectures=["BailingMoeV3VLForConditionalGeneration"]
        )
        for cfg in (config, config.text_config):
            self.assertFalse(is_deepseek_dsa(cfg))
            self.assertEqual(get_dsa_index_kpool(cfg), 1)
            self.assertFalse(hasattr(cfg, "index_topk"))

    def test_checkpoint_rope_becomes_video_rope(self):
        config = ling33_config()
        rope = config.text_config.rope_parameters
        self.assertEqual(rope["mrope_section"], [8, 12, 12])
        self.assertTrue(rope["video_rope"])
        self.assertEqual(rope["rope_theta"], 20000000)

    @parameterized.expand(
        [
            ("dcp", {"dcp_size": 2}, "decode context parallelism"),
            ("pd", {"disaggregation_mode": "prefill"}, "disaggregation"),
            ("hicache", {"enable_hierarchical_cache": True}, "HiCache"),
            ("mixed", {"enable_mixed_chunk": True}, "mixed"),
            ("lora", {"enable_lora": True}, "LoRA"),
            ("eagle", {"speculative_algorithm": "EAGLE"}, "DSPARK"),
        ]
    )
    def test_refuses_unserved_features(self, _, changed, message):
        args = {name: off for name, off, _ in overrides._LING_CSA_UNSUPPORTED}
        args.update(
            enable_lora=None,
            lora_paths=None,
            kv_cache_dtype="fp8_e4m3",
            speculative_algorithm="DSPARK",
        )
        model_config = SimpleNamespace(hf_config=ling33_config(), dtype=torch.bfloat16)
        with patch.object(overrides, "model_config_of", return_value=model_config):
            resolve = overrides._ling_csa_overrides
            self.assertEqual(resolve(SimpleNamespace(**args), None), {})
            with self.assertRaisesRegex(ValueError, message):
                resolve(SimpleNamespace(**{**args, **changed}), None)


class TestLing33CompileBoundary(CustomTestCase):
    def test_each_vl_decoder_carries_its_own_policy(self):
        """Ling-3.0's policy refuses the direct tracer Ling-3.3 is served with, so
        Ling-3.3's decoder must not inherit it."""
        from sglang.srt.compilation.support_torch_compile import (
            get_torch_compile_policy,
        )
        from sglang.srt.models import bailing_mm_v3
        from sglang_tpu.compilation import decoder_compile_policy as policies
        from sglang_tpu.compilation.core_compile_annotations import (
            annotate_core_compile_boundaries,
        )

        annotate_core_compile_boundaries(bailing_mm_v3.__name__)
        for cls, policy in (
            (
                bailing_mm_v3.BailingMoeV3VLModel,
                policies.BailingVLDecoderTpuCompilePolicy,
            ),
            (bailing_mm_v3.LingCSAVLModel, policies.LingCSAVLDecoderTpuCompilePolicy),
        ):
            self.assertIs(get_torch_compile_policy(cls), policy)


class TestTableFreeRope(CustomTestCase):
    @parameterized.expand([("interleaved", False), ("split_half", True)])
    def test_matches_the_table(self, _, is_neox_style):
        """Same rotation as the cos/sin table, negative height and width included."""
        table = object.__new__(BailingMRotaryEmbedding)
        torch.nn.Module.__init__(table)
        table.rotary_dim = table.head_size = 64
        table.is_neox_style = is_neox_style
        table.mrope_section = [12, 12, 8]  # its [height, width, time] order
        start, end = -4096, 1 << 17
        inv_freq = 1.0 / (20000000 ** (torch.arange(0, 64, 2).float() / 64))
        angles = torch.arange(start, end).float()[:, None] * inv_freq
        table.cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1)

        rope = TableFreeBailingMRotaryEmbedding(
            64, 20000000, [8, 12, 12], is_neox_style=is_neox_style
        )
        gen = torch.Generator().manual_seed(0)
        positions = torch.randint(start, end, (3, 33), generator=gen)
        q = torch.randn(33, 4, 64, generator=gen)
        k = torch.randn(33, 1, 64, generator=gen)
        got_q, got_k = rope(positions, q, k)
        want_q, want_k = q.flatten(1).clone(), k.flatten(1).clone()
        table._ernie45_rope_fused_inplace_native(want_q, want_k, positions - start)
        torch.testing.assert_close(got_q, want_q.view_as(q))
        torch.testing.assert_close(got_k, want_k.view_as(k))

    def test_text_positions_drive_every_axis(self):
        rope = TableFreeBailingMRotaryEmbedding(
            64, 20000000, [8, 12, 12], is_neox_style=False
        )
        text = torch.arange(1048570, 1048576)
        q = torch.randn(6, 2, 64).bfloat16()
        one_axis = rope(text, q, q[:, :1])
        three_axes = rope(text.expand(3, -1), q, q[:, :1])
        for got, want in zip(one_axis, three_axes):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
            self.assertEqual(got.dtype, torch.bfloat16)


class TestLingDistributionWarmup(CustomTestCase):
    def test_serving_finds_every_live_batch_size_cached(self):
        from sglang_tpu.attention_kda_pallas import TpuKDAAttnBackend
        from sglang_tpu.attention_pallas_rpa_v3 import TpuPallasRpaV3AttnBackend
        from sglang_tpu.compilation import decoder_compile_policy as policies

        backend = object.__new__(TpuPallasRpaV3AttnBackend)
        kda = object.__new__(TpuKDAAttnBackend)
        backend._distribution_cache, kda._distribution_cache = {}, {}
        policy = object.__new__(policies.LingCSAVLDecoderTpuCompilePolicy)
        policy.model_runner = SimpleNamespace(
            attn_backend=SimpleNamespace(
                full_attn_backend=backend, linear_attn_backend=kda
            ),
            max_running_requests=5,
            device="cpu",
        )
        base = policies.Glm5NextVLDecoderTpuCompilePolicy
        with patch.object(base, "precompile", return_value=[]):
            for warmup in policy.precompile():
                warmup.wait()
        want = {(decode, live) for decode in (False, True) for live in range(1, 6)}
        for cache in (backend._distribution_cache, kda._distribution_cache):
            self.assertEqual({(decode, live) for decode, live, _ in cache}, want)


if __name__ == "__main__":
    unittest.main()
