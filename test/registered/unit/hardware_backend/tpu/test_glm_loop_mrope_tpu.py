# SPDX-License-Identifier: Apache-2.0
"""GLM LoopLM 3-D MRoPE positions on the TPU rope path: the MLA and DSA indexer
rope (DeepSeek YaRN tables) and the precompile batches that feed it."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import contextlib
import os
import socket
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.layers.rotary_embedding import base as rope_base
from sglang.srt.layers.rotary_embedding import rope_variant
from sglang.srt.layers.rotary_embedding.factory import get_rope
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.test_utils import CustomTestCase, publish_build_topology
from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
from sglang_tpu.dsa_indexer_tpu import rope_query_key

_ROPE_DIM, _INDEX_DIM, _HEADS = 64, 128, 4
# The text config's rope dict after DeepseekV2AttentionMLA rewrites rope_type
# (configs/glm_loop.py adds the MRoPE keys; mrope_section 8/12/12).
_GLM_ROPE = {
    "rope_type": "deepseek_yarn",
    "mrope_section": [8, 12, 12],
    "rope_theta": 1_000_000,
    "partial_rotary_factor": 1.0,
    "mrope_interleaved": True,
    "mrope_interleaved_glm": True,
}
_GLM_LANE_AXES = [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]


def _tpu_rope(rope_scaling=_GLM_ROPE):
    # The TPU tables built on CPU tensors, as the glm_loop MLA and indexer get them.
    with (
        patch.object(rope_base, "_is_tpu", True),
        patch.object(rope_variant, "_is_tpu", True),
        patch.object(rope_variant, "get_device", return_value="cpu"),
    ):
        return get_rope(
            _ROPE_DIM,
            _ROPE_DIM,
            4096,
            1_000_000,
            is_neox_style=False,
            rope_scaling=dict(rope_scaling),
            dtype=torch.float32,
        )


def _indexer(rope):
    return SimpleNamespace(rope_head_dim=_ROPE_DIM, rotary_emb=rope, skip_rope=False)


def _reference_rope(rope, positions, x):
    """GPT-J rotation of x[..., :64], pair i at position axis _GLM_LANE_AXES[i]."""
    cos, sin = rope.cos_sin_cache[positions].chunk(2, dim=-1)  # [3, T, 32]
    lanes = range(_ROPE_DIM // 2)
    cos = torch.stack([cos[_GLM_LANE_AXES[i], :, i] for i in lanes], dim=-1)
    sin = torch.stack([sin[_GLM_LANE_AXES[i], :, i] for i in lanes], dim=-1)
    rotated = apply_rotary_emb(x[..., :_ROPE_DIM], cos, sin, False)
    return torch.cat([rotated, x[..., _ROPE_DIM:]], dim=-1)


def _call_tpu(fn):
    with patch.object(rope_variant, "_is_tpu", True):
        return fn()


class TestGlmMRoPEOnTpuTables(CustomTestCase):
    def test_indexer_ropes_image_positions_per_axis(self):
        """3-D positions through the TPU indexer rope: each lane at its GLM axis
        (it used to broadcast the three rows and fail to reshape the key)."""
        rope = _tpu_rope()
        torch.manual_seed(0)
        positions = torch.tensor(
            [[4, 4, 4, 4, 9], [4, 4, 5, 5, 9], [4, 5, 4, 5, 9]]
        )  # a 2x2 image, then a text token
        query = torch.randn(5, _HEADS, _INDEX_DIM)
        key = torch.randn(5, _INDEX_DIM)
        out_q, out_k = _call_tpu(
            lambda: rope_query_key(
                _indexer(rope), positions=positions, query=query, key=key
            )
        )
        torch.testing.assert_close(out_q, _reference_rope(rope, positions, query))
        torch.testing.assert_close(
            out_k, _reference_rope(rope, positions, key.unsqueeze(1)).squeeze(1)
        )

    def test_text_rows_match_1d_positions_bitwise(self):
        # A text token's three equal rows rope exactly as a language-only
        # server's 1-D position, on the forward and the fused-query tables.
        rope = _tpu_rope()
        torch.manual_seed(1)
        flat = torch.arange(100, 131)
        query = torch.randn(flat.numel(), _HEADS, _INDEX_DIM)
        key = torch.randn(flat.numel(), _INDEX_DIM)
        one_d = _call_tpu(
            lambda: rope_query_key(_indexer(rope), positions=flat, query=query, key=key)
        )
        three_d = _call_tpu(
            lambda: rope_query_key(
                _indexer(rope), positions=flat.repeat(3, 1), query=query, key=key
            )
        )
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(one_d, three_d)))
        self.assertTrue(
            torch.equal(
                rope.tpu_rope_tables(flat)[0],
                rope.tpu_rope_tables(flat.repeat(3, 1))[0],
            )
        )

    def test_non_mrope_deepseek_yarn_rope_gets_no_columns(self):
        # Without the MRoPE keys (other DeepSeek-YaRN models) nothing is added.
        rope = _tpu_rope(
            {k: v for k, v in _GLM_ROPE.items() if not k.startswith("mrope")}
        )
        self.assertIsNone(rope._mrope_expanded_columns)
        self.assertIsNone(rope._mrope_cache_columns)


class TestPrecompileBatchesReachTheRope(CustomTestCase):
    def test_warmup_mrope_positions_rope_in_every_mode(self):
        """The [3, T] positions the target warmups build (verify, extend, decode)
        must pass the MLA rope, the fused-query tables and the indexer rope."""
        runner = SimpleNamespace(
            device="cpu",
            model_config=SimpleNamespace(model_is_mrope=True, vocab_size=64),
            token_to_kv_pool_allocator=SimpleNamespace(
                free_pages=torch.zeros(1, dtype=torch.int32)
            ),
            spec_algorithm=None,
            is_draft_worker=False,
            pp_group=None,
            model=SimpleNamespace(),
            req_to_token_pool=None,
        )
        compile_policy = DecoderTpuCompilePolicy(
            model_runner=runner, owner=runner.model
        )
        rope = _tpu_rope()
        rows = 24
        q_pe = torch.randn(rows, _HEADS, _ROPE_DIM)
        k_pe = torch.randn(rows, 1, _ROPE_DIM)
        index_q = torch.randn(rows, _HEADS, _INDEX_DIM)
        index_k = torch.randn(rows, _INDEX_DIM)
        for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.EXTEND, ForwardMode.DECODE):
            with self.subTest(mode=mode.name), contextlib.ExitStack() as stack:
                stack.enter_context(get_context().override_server_args())
                batch = compile_policy._make_dummy_forward_batch(
                    num_tokens=rows, bs=rows, mode=mode
                )
                positions = batch.mrope_positions
                self.assertEqual(tuple(positions.shape), (3, rows))
                q, k = _call_tpu(lambda: rope(positions, q_pe, k_pe))
                self.assertEqual((q.shape, k.shape), (q_pe.shape, k_pe.shape))
                cos_sin, _ = rope.tpu_rope_tables(positions)
                self.assertEqual(tuple(cos_sin.shape), (rows, 2 * _ROPE_DIM))
                q, k = _call_tpu(
                    lambda: rope_query_key(
                        _indexer(rope), positions=positions, query=index_q, key=index_k
                    )
                )
                self.assertEqual((q.shape, k.shape), (index_q.shape, index_k.shape))


def _tiny_glm_loop_text(**overrides):
    # One prelude, one loop and one coda layer; the rope dict as the checkpoint
    # writes it (default type, MRoPE section, no YaRN keys).
    layers = 3
    fields = dict(
        architectures=["GlmLoopForConditionalGeneration"],
        num_hidden_layers=layers,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        num_attention_heads=4,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=_ROPE_DIM,
        v_head_dim=16,
        index_topk=2048,
        index_head_dim=_INDEX_DIM,
        index_n_heads=4,
        loop_prelude_layers=1,
        loop_layers=1,
        loop_cycles=1,
        loop_coda_layers=1,
        loop_swa_window=128,
        layer_types=["indexed_attention"] * layers,
        mlp_layer_types=["dense"] * layers,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [8, 12, 12],
            "rope_theta": 1_000_000,
        },
        max_position_embeddings=4096,
        vocab_size=128,
    )
    fields.update(overrides)
    return fields


class TestGlmLoopLayerRope(CustomTestCase):
    """The rope a real GlmLoopDecoderLayer builds, not one built from a dict."""

    @classmethod
    def setUpClass(cls):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="gloo",
        )
        publish_build_topology(tp_size=1)
        initialize_model_parallel(backend="gloo")

    @classmethod
    def tearDownClass(cls):
        destroy_model_parallel()
        destroy_distributed_environment()

    def _build_layer(self, *, language_model_only: bool):
        from sglang.srt.configs.glm_loop import GlmLoopConfig
        from sglang.srt.layers.layer_boundary.factories import layer_stack
        from sglang.srt.models.glm_loop import GlmLoopDecoderLayer

        config = GlmLoopConfig(
            text_config=_tiny_glm_loop_text(), language_model_only=language_model_only
        )
        with (
            get_context().override_server_args(),
            patch.object(rope_base, "_is_tpu", True),
            patch.object(rope_variant, "_is_tpu", True),
            patch.object(rope_variant, "get_device", return_value="cpu"),
            layer_stack(),
        ):
            return GlmLoopDecoderLayer(
                config=config.text_config, layer_id=0, prefix="model.layers.0"
            )

    def test_rope_is_deepseek_yarn_with_glm_mrope_in_both_modes(self):
        """F-0162's fused token-split query needs the DeepSeek-YaRN rope, and
        the vision server's [3, T] positions need its GLM MRoPE columns: both
        must come out of the real layer, with and without the vision tower."""
        from sglang_tpu.attention_pallas_mla_sparse import (
            TpuPallasSparseMlaAttnBackend,
        )

        backend = SimpleNamespace(
            _padded_query_op=object(),
            _window_query_unpack_op=object(),
            _attention_split_rows=lambda forward_batch, num_tokens: [num_tokens],
        )
        positions = torch.tensor([[4, 4, 9], [4, 5, 9], [5, 4, 9]])
        for language_model_only in (True, False):
            with self.subTest(language_model_only=language_model_only):
                attn = self._build_layer(
                    language_model_only=language_model_only
                ).self_attn
                rope = attn.rotary_emb
                self.assertIs(type(rope), rope_variant.DeepseekScalingRotaryEmbedding)
                self.assertIs(attn.indexer.rotary_emb, rope)
                self.assertIsNotNone(rope._mrope_expanded_columns)
                self.assertTrue(
                    TpuPallasSparseMlaAttnBackend.padded_query_eligible(
                        backend, None, 8192, rope
                    )
                )
                query = torch.randn(3, _HEADS, _INDEX_DIM)
                key = torch.randn(3, _INDEX_DIM)
                out_q, _ = _call_tpu(
                    lambda: rope_query_key(
                        attn.indexer, positions=positions, query=query, key=key
                    )
                )
                torch.testing.assert_close(
                    out_q, _reference_rope(rope, positions, query)
                )


if __name__ == "__main__":
    unittest.main()
