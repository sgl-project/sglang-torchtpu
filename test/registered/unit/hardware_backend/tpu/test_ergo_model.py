"""CPU tests for Amazon Ergo config, weight loading, MoE, and numerical parity."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import nn

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.configs.model_config import mixed_sliding_layer_types
from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY
from sglang.srt.hf_transformers.tokenizer import ErgoTokenizer, get_tokenizer
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config, Mxfp4MoEMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.ergo import (
    ErgoAttention,
    ErgoBlock,
    ErgoForCausalLM,
    ErgoInterleavedRope,
    ErgoModel,
    ErgoMoEFeedForward,
    ErgoNormScale,
    ErgoReluSquaredFeedForward,
    ErgoResidual,
    ErgoRMSNorm,
    ErgoSwiGLUFeedForward,
    _belongs_to_other_pp_stage,
    _validate_quant_config,
)
from sglang_tpu.moe.mxfp4_tpu_util import (
    prepare_tpu_mxfp4_moe_weights,
    process_mxfp4_moe_weights_native,
)
from sglang_tpu.quantization.moe import TpuMxfp4MoEMethod, TpuUnquantizedFusedMoEMethod

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _tiny_config(**overrides) -> ErgoConfig:
    defaults = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "global_attention_every_n_layers": 4,
        "local_attention_window": 4,
        "global_attention_scale": 1.25,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-12,
        "num_dense_blocks": 1,
        "first_dense_intermediate_size": 48,
        "intermediate_size": 32,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 24,
        "shared_intermediate_size": 32,
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_expert_output_rms_norm": True,
    }
    defaults.update(overrides)
    return ErgoConfig(**defaults)


def _hf_interleaved_rope(
    q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor, base: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent HF Ergo interleaved RoPE reference (float64 angles, float32 rot)."""
    head_dim = q.shape[-1]
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    freqs = positions[:, None].double() * inv_freq.double()
    emb = torch.repeat_interleave(freqs, 2, dim=-1)
    cos = emb.cos().float()[:, None, :]
    sin = emb.sin().float()[:, None, :]

    def _rot_half(x: torch.Tensor) -> torch.Tensor:
        return torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).flatten(-2)

    q_rot = (q.float() * cos + _rot_half(q.float()) * sin).to(q.dtype)
    k_rot = (k.float() * cos + _rot_half(k.float()) * sin).to(k.dtype)
    return q_rot, k_rot


def _eager_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    sliding_window_size: int,
) -> torch.Tensor:
    """Reference causal (+ optional sliding window) GQA attention on [T, H, D]."""
    seq_len, num_heads, _head_dim = q.shape
    num_kv_heads = k.shape[1]
    q_h = q.transpose(0, 1)  # [H, T, D]
    k_h = k.transpose(0, 1).repeat_interleave(num_heads // num_kv_heads, dim=0)
    v_h = v.transpose(0, 1).repeat_interleave(num_heads // num_kv_heads, dim=0)
    scores = torch.matmul(q_h.float(), k_h.float().transpose(-1, -2)) * scale
    idx = torch.arange(seq_len, device=q.device)
    diff = idx[:, None] - idx[None, :]
    mask = diff < 0
    if sliding_window_size >= 0:
        mask = mask | (diff > sliding_window_size)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = F.softmax(scores, dim=-1).to(q.dtype)
    return torch.matmul(probs, v_h).transpose(0, 1).reshape(seq_len, -1)


def _hf_ergo_residual_step(
    branch_out: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    res_scale: torch.Tensor,
    hidden_size: int,
    eps: float,
) -> torch.Tensor:
    branch_normed = F.rms_norm(branch_out.float(), (hidden_size,), norm_weight, eps)
    s = res_scale.float()
    g = torch.sigmoid(s)
    r = torch.sqrt(1.0 + g) * torch.exp(-0.5 * F.softplus(s))
    return g * branch_normed + r * residual


def _hf_ergo_attention_step(
    config: ErgoConfig,
    weights: dict[str, torch.Tensor],
    prefix: str,
    layer_idx: int,
    residual: torch.Tensor,
    positions: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    eps = config.rms_norm_eps
    head_dim = config.head_dim
    num_heads = config.num_attention_heads
    num_kv = config.num_key_value_heads

    attn_in = F.rms_norm(
        residual, (config.hidden_size,), weights[f"{prefix}attention_norm.weight"], eps
    ).to(compute_dtype)
    qkv = F.linear(attn_in, weights[f"{prefix}attention.wqkv.weight"])
    q, k, v = qkv.split(
        [num_heads * head_dim, num_kv * head_dim, num_kv * head_dim], dim=-1
    )
    q = F.rms_norm(
        q.reshape(-1, num_heads, head_dim).float(),
        (head_dim,),
        weights[f"{prefix}attention.q_norm.weight"],
        eps,
    ).to(compute_dtype)
    k = F.rms_norm(
        k.reshape(-1, num_kv, head_dim).float(),
        (head_dim,),
        weights[f"{prefix}attention.k_norm.weight"],
        eps,
    ).to(compute_dtype)
    v = v.reshape(-1, num_kv, head_dim)

    is_local = config.layer_types[layer_idx] == "sliding_attention"
    if is_local:
        q, k = _hf_interleaved_rope(q, k, positions, config.rope_theta)
    scale = head_dim**-0.5
    if not is_local and config.global_attention_scale is not None:
        scale *= config.global_attention_scale
    attn_out = _eager_causal_attention(
        q,
        k,
        v,
        scale=scale,
        sliding_window_size=config.sliding_window - 1 if is_local else -1,
    )
    return F.linear(attn_out, weights[f"{prefix}attention.wo.weight"])


def _hf_ergo_moe_step(
    config: ErgoConfig,
    weights: dict[str, torch.Tensor],
    prefix: str,
    ffn_in: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    eps = config.rms_norm_eps
    # Native checkpoint stores gate_kernel [H, E], shared_* [in, out],
    # and BF16 up_proj/down_proj [E, in, out].
    gate_w = weights[f"{prefix}feed_forward.gate_kernel"].t().float()
    scores = torch.sigmoid(F.linear(ffn_in.float(), gate_w))
    topk_ids = (
        (scores + weights[f"{prefix}feed_forward.router_bias"])
        .topk(config.num_experts_per_tok, dim=-1)
        .indices
    )
    topk_w = scores.gather(1, topk_ids)
    topk_w = (
        (
            topk_w
            / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
            * config.moe_routed_scaling_factor
        )
        .to(compute_dtype)
        .float()
    )
    up_all = weights[f"{prefix}feed_forward.up_proj"]
    down_all = weights[f"{prefix}feed_forward.down_proj"]
    exp_norm = weights[f"{prefix}feed_forward.expert_output_norm.scale"]
    routed = torch.zeros_like(ffn_in, dtype=torch.float32)
    for t in range(ffn_in.shape[0]):
        for k_i in range(config.num_experts_per_tok):
            e = int(topk_ids[t, k_i])
            h = F.relu(ffn_in[t] @ up_all[e]).square()
            y = h @ down_all[e]
            y_norm = F.rms_norm(y.float(), (config.hidden_size,), exp_norm[e], eps)
            routed[t] = routed[t] + topk_w[t, k_i] * y_norm

    shared = F.relu(ffn_in @ weights[f"{prefix}feed_forward.shared_up_proj"]).square()
    shared = shared @ weights[f"{prefix}feed_forward.shared_down_proj"]
    shared_norm = F.rms_norm(
        shared.float(),
        (config.hidden_size,),
        weights[f"{prefix}feed_forward.shared_expert_output_norm.scale"],
        eps,
    )
    return (routed + shared_norm).to(compute_dtype)


def _hf_ergo_forward(
    config: ErgoConfig,
    weights: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Independent reference forward matching HF `modeling_ergo.py`."""
    compute_dtype = weights["output.weight"].dtype
    eps = config.rms_norm_eps
    residual = F.embedding(input_ids, weights["tok_embeddings.weight"]).float()

    for layer_idx in range(config.num_hidden_layers):
        p = f"layers.{layer_idx}."
        attn_out = _hf_ergo_attention_step(
            config, weights, p, layer_idx, residual, positions, compute_dtype
        )
        residual = _hf_ergo_residual_step(
            attn_out,
            residual,
            weights[f"{p}post_attention_norm.weight"],
            weights[f"{p}post_attention_residual.scale"],
            config.hidden_size,
            eps,
        )

        ffn_in = F.rms_norm(
            residual, (config.hidden_size,), weights[f"{p}ffn_norm.weight"], eps
        ).to(compute_dtype)
        if layer_idx < config.num_dense_blocks:
            up = F.linear(ffn_in, weights[f"{p}feed_forward.up.weight"])
            ffn_out = F.linear(
                F.relu(up).square(), weights[f"{p}feed_forward.down.weight"]
            )
        else:
            ffn_out = _hf_ergo_moe_step(config, weights, p, ffn_in, compute_dtype)

        residual = _hf_ergo_residual_step(
            ffn_out,
            residual,
            weights[f"{p}post_ffn_norm.weight"],
            weights[f"{p}post_ffn_residual.scale"],
            config.hidden_size,
            eps,
        )

    final_hidden = F.rms_norm(
        residual, (config.hidden_size,), weights["norm.weight"], eps
    ).to(compute_dtype)
    return F.linear(final_hidden.float(), weights["output.weight"].float())


def _make_native_checkpoint(
    config: ErgoConfig, *, dtype: torch.dtype = torch.bfloat16, seed: int = 0
) -> dict[str, torch.Tensor]:
    """Generate a synthetic checkpoint using exact Amazon-FMR/Ergo key names & layouts."""
    gen = torch.Generator().manual_seed(seed)

    def _randn(shape, dt):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05).to(dt)

    h = config.hidden_size
    qkv_out = (
        config.num_attention_heads + 2 * config.num_key_value_heads
    ) * config.head_dim
    weights: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": _randn((config.vocab_size, h), torch.float32),
        "norm.weight": torch.ones(h, dtype=torch.float32) + _randn((h,), torch.float32),
        "output.weight": _randn((config.vocab_size, h), dtype),
    }
    for i in range(config.num_hidden_layers):
        p = f"layers.{i}."
        weights[f"{p}attention_norm.weight"] = torch.ones(h, dtype=torch.float32)
        weights[f"{p}attention.wqkv.weight"] = _randn((qkv_out, h), dtype)
        weights[f"{p}attention.q_norm.weight"] = torch.ones(
            config.head_dim, dtype=torch.float32
        ) + _randn((config.head_dim,), torch.float32)
        weights[f"{p}attention.k_norm.weight"] = torch.ones(
            config.head_dim, dtype=torch.float32
        ) + _randn((config.head_dim,), torch.float32)
        weights[f"{p}attention.wo.weight"] = _randn((h, h), dtype)
        weights[f"{p}post_attention_norm.weight"] = torch.ones(h, dtype=torch.float32)
        weights[f"{p}post_attention_residual.scale"] = _randn((h,), torch.float32)
        weights[f"{p}ffn_norm.weight"] = torch.ones(h, dtype=torch.float32)
        weights[f"{p}post_ffn_norm.weight"] = torch.ones(h, dtype=torch.float32)
        weights[f"{p}post_ffn_residual.scale"] = _randn((h,), torch.float32)
        if i < config.num_dense_blocks:
            d = config.first_dense_intermediate_size
            weights[f"{p}feed_forward.up.weight"] = _randn((d, h), dtype)
            weights[f"{p}feed_forward.down.weight"] = _randn((h, d), dtype)
        else:
            e = config.num_experts
            m = config.moe_intermediate_size
            s = config.shared_intermediate_size
            weights[f"{p}feed_forward.gate_kernel"] = _randn((h, e), dtype)
            weights[f"{p}feed_forward.router_bias"] = _randn((e,), torch.float32)
            weights[f"{p}feed_forward.shared_up_proj"] = _randn((h, s), dtype)
            weights[f"{p}feed_forward.shared_down_proj"] = _randn((s, h), dtype)
            weights[f"{p}feed_forward.shared_expert_output_norm.scale"] = torch.ones(
                h, dtype=torch.float32
            ) + _randn((h,), torch.float32)
            weights[f"{p}feed_forward.expert_output_norm.scale"] = torch.ones(
                (e, h), dtype=torch.float32
            ) + _randn((e, h), torch.float32)
            weights[f"{p}feed_forward.up_proj"] = _randn((e, h, m), dtype)
            weights[f"{p}feed_forward.down_proj"] = _randn((e, m, h), dtype)
    return weights


class TestErgoConfig(CustomTestCase):
    def test_registry_and_real_hf_config_dict(self):
        self.assertIs(_CONFIG_REGISTRY["ergo"], ErgoConfig)
        cfg = ErgoConfig.from_dict(
            {
                "architectures": ["ErgoForCausalLM"],
                "model_type": "ergo",
                "model_flavor": "55b",
                "vocab_size": 262144,
                "hidden_size": 8192,
                "num_hidden_layers": 64,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "max_position_embeddings": 1048576,
                "global_attention_every_n_layers": 4,
                "local_attention_window": 512,
                "global_attention_scale": None,
                "rope_theta": 1000000.0,
                "rms_norm_eps": 1e-12,
                "num_dense_blocks": 1,
                "first_dense_intermediate_size": 32768,
                "intermediate_size": 4096,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 4096,
                "shared_intermediate_size": 8192,
                "moe_routing_method": "sigmoid_topk",
                "moe_load_balance_strategy": "deepseek",
                "moe_routed_scaling_factor": 2.8284271247461903,
                "moe_expert_output_rms_norm": True,
                "moe_latent_size": 0,
                "tie_word_embeddings": False,
                "torch_dtype": "bfloat16",
            }
        )
        self.assertEqual(cfg.sliding_window, 512)
        self.assertEqual(len(cfg.layer_types), 64)
        self.assertEqual(cfg.layer_types.count("sliding_attention"), 48)
        self.assertEqual(cfg.layer_types.count("full_attention"), 16)
        self.assertEqual(
            [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"],
            list(range(3, 64, 4)),
        )
        self.assertEqual(mixed_sliding_layer_types(cfg), cfg.layer_types)
        self.assertIsNone(
            mixed_sliding_layer_types(ErgoConfig(num_hidden_layers=4, sliding_window=0))
        )
        self.assertIsNone(
            mixed_sliding_layer_types(
                ErgoConfig(
                    num_hidden_layers=2,
                    global_attention_every_n_layers=4,
                    local_attention_window=512,
                )
            )
        )

    def test_invalid_layer_types_rejected(self):
        with self.assertRaises(ValueError):
            ErgoConfig(num_hidden_layers=4, layer_types=["full_attention"] * 3)
        with self.assertRaises(ValueError):
            ErgoConfig(
                num_hidden_layers=2,
                layer_types=["linear_attention", "full_attention"],
            )
        with self.assertRaises(ValueError):
            ErgoConfig(num_experts=4, moe_intermediate_size=None)
        with self.assertRaises(ValueError):
            ErgoConfig(num_experts=4, shared_intermediate_size=0)


class TestErgoTokenizer(CustomTestCase):
    def test_ergo_tokenizer_loads_from_local_config_without_native_transformers_class(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "ergo",
                        "architectures": ["ErgoForCausalLM"],
                    }
                )
            )
            (root / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "tokenizer_class": "ErgoTokenizer",
                        "bos_token": "<bos>",
                        "eos_token": "<ctrl100>",
                        "unk_token": "<unk>",
                        "pad_token": "<pad>",
                    }
                )
            )
            raw_tok = Tokenizer(
                WordLevel(
                    {
                        "<pad>": 0,
                        "<eos>": 1,
                        "<bos>": 2,
                        "<unk>": 3,
                        "<ctrl100>": 248,
                        "Hello": 10,
                    },
                    unk_token="<unk>",
                )
            )
            raw_tok.pre_tokenizer = Whitespace()
            raw_tok.save(str(root / "tokenizer.json"))

            tok = get_tokenizer(tmp_dir)
            self.assertIsInstance(tok, ErgoTokenizer)
            self.assertEqual(tok.bos_token_id, 2)
            self.assertEqual(tok.eos_token, "<ctrl100>")
            self.assertEqual(tok.eos_token_id, 248)
            self.assertEqual(tok.pad_token_id, 0)
            self.assertEqual(tok.encode("Hello", add_special_tokens=False), [10])


class TestErgoInterleavedRope(CustomTestCase):
    def test_long_position_parity_vs_hf_reference(self):
        head_dim = 128
        rope = ErgoInterleavedRope(head_dim, max_position=100_005, base=1_000_000.0)
        positions = torch.tensor([0, 1, 511, 100_000], dtype=torch.long)
        q = torch.randn(4, 4 * head_dim, dtype=torch.bfloat16)
        k = torch.randn(4, 2 * head_dim, dtype=torch.bfloat16)

        q_out, k_out = rope(positions, q, k)
        q_ref, k_ref = _hf_interleaved_rope(
            q.reshape(4, 4, head_dim),
            k.reshape(4, 2, head_dim),
            positions,
            1_000_000.0,
        )
        self.assertEqual(q_out.dtype, torch.bfloat16)
        self.assertEqual(k_out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(q_out, q_ref.reshape(q.shape)))
        self.assertTrue(torch.equal(k_out, k_ref.reshape(k.shape)))


class TestErgoResidual(CustomTestCase):
    def test_numerical_stability_and_refresh(self):
        scales = torch.tensor([-50.0, -10.0, 0.0, 1.0, 10.0, 20.0, 50.0])
        res = ErgoResidual(scales.numel())
        res.scale.data.copy_(scales)
        res.refresh_coefficients()

        s64 = scales.double()
        expected_b = torch.sigmoid(s64)
        expected_r = torch.sqrt(1.0 + expected_b) * torch.exp(-0.5 * F.softplus(s64))
        self.assertTrue(torch.isfinite(res.branch_coefficient).all())
        self.assertTrue(torch.isfinite(res.residual_coefficient).all())
        self.assertTrue(
            torch.allclose(
                res.branch_coefficient.double(), expected_b, rtol=1e-6, atol=1e-7
            )
        )
        self.assertTrue(
            torch.allclose(
                res.residual_coefficient.double(), expected_r, rtol=1e-6, atol=1e-7
            )
        )


class TestErgoMoESlotCombineAndNonGatedPad(CustomTestCase):
    def test_per_expert_norm_before_weighted_sum_and_ep_tp_parity(self):
        num_experts, top_k, hidden = 4, 2, 8
        eps = 1e-12
        scale = torch.linspace(0.5, 2.0, num_experts * hidden).reshape(
            num_experts, hidden
        )
        slots = torch.randn(3, top_k, hidden, dtype=torch.bfloat16)
        topk_ids = torch.tensor([[0, 2], [1, 3], [0, 3]], dtype=torch.int32)
        topk_w = torch.tensor([[0.6, 0.4], [0.3, 0.7], [0.8, 0.2]], dtype=torch.float32)

        def _make_moe(moe_ep_size: int, moe_tp_size: int) -> nn.Module:
            moe = nn.Module()
            moe.moe_ep_size = moe_ep_size
            moe.moe_tp_size = moe_tp_size
            moe.rms_norm_eps = eps
            moe.use_expert_output_norm = True
            moe.expert_output_norm = ErgoNormScale((num_experts, hidden))
            moe.expert_output_norm.scale.data.copy_(scale)
            return moe

        # Single-rank exact reference
        ref = ErgoMoEFeedForward._combine_slots(
            _make_moe(1, 1), slots, topk_ids, topk_w
        )
        # Verify per-expert norm before weighted sum differs from post-sum norm.
        post_sum = F.rms_norm(
            (slots.float() * topk_w.unsqueeze(-1)).sum(dim=1),
            (hidden,),
            scale[0],
            eps,
        )
        self.assertFalse(torch.allclose(ref, post_sum, atol=1e-2))

        # DP-attn with replicated experts (ep=1, moe_tp=1) must NOT all-reduce.
        with patch(
            "sglang_tpu.models.ergo.tensor_model_parallel_all_reduce"
        ) as no_reduce:
            replicated = ErgoMoEFeedForward._combine_slots(
                _make_moe(1, 1), slots, topk_ids, topk_w
            )
        no_reduce.assert_not_called()
        self.assertTrue(torch.equal(replicated, ref))

        # Pure EP=2: rank 0 owns experts {0, 1}, rank 1 owns experts {2, 3}.
        mask0 = (topk_ids < 2).unsqueeze(-1)
        slots_r0 = torch.where(mask0, slots, torch.zeros_like(slots))
        slots_r1 = torch.where(~mask0, slots, torch.zeros_like(slots))
        r0_local = ErgoMoEFeedForward._combine_slots(
            _make_moe(1, 1), slots_r0, topk_ids, topk_w
        )
        r1_local = ErgoMoEFeedForward._combine_slots(
            _make_moe(1, 1), slots_r1, topk_ids, topk_w
        )
        self.assertTrue(torch.allclose(r0_local + r1_local, ref, atol=1e-5))
        with patch(
            "sglang_tpu.models.ergo.tensor_model_parallel_all_reduce",
            side_effect=lambda x: x + r1_local,
        ) as ep_reduce:
            ep_out = ErgoMoEFeedForward._combine_slots(
                _make_moe(2, 1), slots_r0, topk_ids, topk_w
            )
        ep_reduce.assert_called_once()
        self.assertTrue(torch.allclose(ep_out, ref, atol=1e-5))

        # Expert TP=2: partial sums must be all-reduced BEFORE per-expert RMSNorm.
        half0 = slots.float() * 0.3
        half1 = slots.float() - half0
        with patch(
            "sglang_tpu.models.ergo.tensor_model_parallel_all_reduce",
            side_effect=lambda x: x + half1.float(),
        ) as all_reduce:
            tp_out = ErgoMoEFeedForward._combine_slots(
                _make_moe(1, 2), half0, topk_ids, topk_w
            )
        all_reduce.assert_called_once()
        self.assertTrue(torch.allclose(tp_out, ref, atol=1e-5))

    def test_unsupported_quant_and_tied_embeddings_fail_fast(self):
        cfg = _tiny_config(num_hidden_layers=2)
        with self.assertRaises(NotImplementedError):
            ErgoForCausalLM(cfg, quant_config=SimpleNamespace(name="mxfp8"))
        with self.assertRaises(NotImplementedError):
            _validate_quant_config(Mxfp4Config(is_checkpoint_mxfp4_serialized=False))
        # Serialized MXFP4 is accepted.
        _validate_quant_config(Mxfp4Config(is_checkpoint_mxfp4_serialized=True))
        with self.assertRaises(NotImplementedError):
            ErgoForCausalLM(_tiny_config(num_hidden_layers=2, tie_word_embeddings=True))

    def test_moe_startup_guards_fail_fast(self):
        with self.assertRaises(NotImplementedError):
            ErgoMoEFeedForward(
                _tiny_config(moe_routing_method="softmax"),
                layer_id=1,
                quant_config=None,
                prefix="test",
            )
        with self.assertRaises(NotImplementedError):
            ErgoMoEFeedForward(
                _tiny_config(moe_latent_size=64),
                layer_id=1,
                quant_config=None,
                prefix="test",
            )
        with patch(
            "sglang_tpu.models.ergo.get_parallel",
            return_value=SimpleNamespace(
                tp_size=4,
                moe_ep_size=1,
                moe_tp_size=2,
                moe_ep_rank=0,
                moe_tp_rank=0,
                attn_dp_size=1,
                attn_cp_size=1,
            ),
        ):
            with self.assertRaises(NotImplementedError):
                ErgoMoEFeedForward(
                    _tiny_config(), layer_id=1, quant_config=None, prefix="test"
                )
        for overrides in ({"attn_dp_size": 2}, {"attn_cp_size": 2}):
            par = SimpleNamespace(
                tp_size=2,
                moe_ep_size=2,
                moe_tp_size=1,
                moe_ep_rank=0,
                moe_tp_rank=0,
                attn_dp_size=overrides.get("attn_dp_size", 1),
                attn_cp_size=overrides.get("attn_cp_size", 1),
            )
            with patch("sglang_tpu.models.ergo.get_parallel", return_value=par):
                with self.assertRaises(NotImplementedError):
                    ErgoMoEFeedForward(
                        _tiny_config(), layer_id=1, quant_config=None, prefix="test"
                    )
                with self.assertRaises(NotImplementedError):
                    ErgoModel(_tiny_config(), quant_config=None, prefix="model")

    def test_mxfp4_nongated_native_weight_processing_aligned(self):
        self._check_mxfp4_nongated_native_weight_processing(256, 256)

    def test_mxfp4_nongated_native_weight_processing_padded(self):
        self._check_mxfp4_nongated_native_weight_processing(96, 128)

    def _check_mxfp4_nongated_native_weight_processing(
        self, inter: int, expected_inter: int
    ):
        e, h = 2, 256
        w13_packed = (
            torch.arange(e * inter * (h // 2), dtype=torch.int64)
            .remainder(251)
            .to(torch.uint8)
            .reshape(e, inter, h // 2)
        )
        # UE8M0 biased exponents: 127 -> 1.0, 128 -> 2.0
        w13_scale = torch.full((e, inter, h // 32), 128, dtype=torch.uint8)
        w2_packed = (
            torch.arange(e * h * (inter // 2), dtype=torch.int64)
            .remainder(241)
            .to(torch.uint8)
            .reshape(e, h, inter // 2)
        )
        w2_scale = torch.full((e, h, inter // 32), 127, dtype=torch.uint8)

        w13_w, w13_s, w13_b, w2_w, w2_s, w2_b = process_mxfp4_moe_weights_native(
            w13_packed,
            w13_scale,
            None,
            w2_packed,
            w2_scale,
            None,
            w13_interleaved=False,
            is_gated=False,
        )
        self.assertEqual(tuple(w13_w.shape), (e, h // 2, expected_inter))
        self.assertEqual(tuple(w13_s.shape), (e, h // 32, 1, expected_inter))
        self.assertIsNone(w13_b)
        self.assertEqual(tuple(w2_w.shape), (e, expected_inter // 2, h))
        self.assertEqual(tuple(w2_s.shape), (e, expected_inter // 32, 1, h))
        self.assertIsNone(w2_b)

        # Unpadded region matches permuted weights and exact 2**(exp - 127) scales.
        self.assertTrue(torch.equal(w13_w[:, :, :inter], w13_packed.permute(0, 2, 1)))
        self.assertTrue(
            torch.equal(
                w13_s[:, :, 0, :inter],
                torch.full((e, h // 32, inter), 2.0, dtype=torch.float32),
            )
        )
        self.assertTrue(
            torch.equal(w2_w[:, : inter // 2, :], w2_packed.permute(0, 2, 1))
        )
        self.assertTrue(
            torch.equal(
                w2_s[:, : inter // 32, 0, :],
                torch.full((e, inter // 32, h), 1.0, dtype=torch.float32),
            )
        )
        if expected_inter > inter:
            self.assertTrue((w13_w[:, :, inter:] == 0).all())
            self.assertTrue((w2_w[:, inter // 2 :, :] == 0).all())

    def test_prepare_tpu_mxfp4_moe_weights_gated_and_nongated(self):
        e, h, inter = 2, 128, 96

        def _make_layer(w13_rows: int, runner_cfg: SimpleNamespace) -> SimpleNamespace:
            layer = SimpleNamespace()
            layer.w13_weight = nn.Parameter(
                torch.randint(0, 256, (e, w13_rows, h // 2), dtype=torch.uint8),
                requires_grad=False,
            )
            layer.w13_weight_scale = nn.Parameter(
                torch.full((e, w13_rows, h // 32), 127, dtype=torch.uint8),
                requires_grad=False,
            )
            layer.w2_weight = nn.Parameter(
                torch.randint(0, 256, (e, h, inter // 2), dtype=torch.uint8),
                requires_grad=False,
            )
            layer.w2_weight_scale = nn.Parameter(
                torch.full((e, h, inter // 32), 127, dtype=torch.uint8),
                requires_grad=False,
            )
            layer.moe_runner_config = runner_cfg
            return layer

        gated_layer = _make_layer(
            2 * inter, SimpleNamespace(activation="silu", is_gated=True)
        )
        prepare_tpu_mxfp4_moe_weights(gated_layer, with_bias=False)
        self.assertEqual(tuple(gated_layer.w13_weight.shape), (e, h // 2, 2 * 128))
        self.assertEqual(
            tuple(gated_layer.w13_weight_scale.shape), (e, h // 32, 1, 2 * 128)
        )
        self.assertEqual(tuple(gated_layer.w2_weight.shape), (e, 128 // 2, h))
        self.assertIsNone(gated_layer.w13_weight_bias)
        self.assertIsNone(gated_layer.w2_weight_bias)

        nongated_layer = _make_layer(
            inter, SimpleNamespace(activation="relu2", is_gated=False)
        )
        prepare_tpu_mxfp4_moe_weights(nongated_layer, with_bias=False)
        self.assertEqual(tuple(nongated_layer.w13_weight.shape), (e, h // 2, 128))
        self.assertEqual(
            tuple(nongated_layer.w13_weight_scale.shape), (e, h // 32, 1, 128)
        )
        self.assertEqual(tuple(nongated_layer.w2_weight.shape), (e, 128 // 2, h))
        self.assertIsNone(nongated_layer.w13_weight_bias)
        self.assertIsNone(nongated_layer.w2_weight_bias)

    def test_tpu_mxfp4_moe_method_aligns_intermediate_to_32(self):
        def _make_method(cls):
            method = cls.__new__(cls)
            method.use_marlin = False
            method.use_mega_moe = False
            method.use_deep_gemm = False
            method.use_flashinfer = False
            method._fi_kernel = None
            method.use_aiter_moe = False
            return method

        tpu_method = _make_method(TpuMxfp4MoEMethod)
        base_method = _make_method(Mxfp4MoEMethod)
        self.assertEqual(tpu_method._dequant_padding_alignment, 32)
        self.assertEqual(base_method._dequant_padding_alignment, 64)

        def _make_layer():
            layer = nn.Module()
            layer.num_local_experts = 2
            layer.moe_runner_config = SimpleNamespace(is_gated=False)
            return layer

        with (
            patch("sglang.srt.layers.quantization.mxfp4._is_cpu", False),
            patch("sglang.srt.layers.quantization.mxfp4._is_xpu", False),
            patch("sglang.srt.layers.quantization.mxfp4._is_hip", False),
            patch(
                "sglang.srt.layers.quantization.mxfp4.get_platform",
                return_value=SimpleNamespace(is_sm100=False),
            ),
        ):
            tpu_layer = _make_layer()
            tpu_method.create_weights(
                tpu_layer,
                num_experts=2,
                hidden_size=128,
                intermediate_size_per_partition=96,
                params_dtype=torch.bfloat16,
            )
            self.assertEqual(tuple(tpu_layer.w13_weight.shape), (2, 96, 64))
            self.assertEqual(tuple(tpu_layer.w2_weight.shape), (2, 128, 48))

            base_layer = _make_layer()
            base_method.create_weights(
                base_layer,
                num_experts=2,
                hidden_size=128,
                intermediate_size_per_partition=96,
                params_dtype=torch.bfloat16,
            )
            self.assertEqual(tuple(base_layer.w13_weight.shape), (2, 128, 64))

    def test_unquant_tpu_nongated_pad_and_restore_roundtrip(self):
        layer = nn.Module()
        layer.moe_runner_config = SimpleNamespace(is_gated=False)
        w13_orig = torch.randn(4, 64, 128, dtype=torch.bfloat16)
        w2_orig = torch.randn(4, 128, 64, dtype=torch.bfloat16)
        layer.register_parameter("w13_weight", nn.Parameter(w13_orig.clone()))
        layer.register_parameter("w2_weight", nn.Parameter(w2_orig.clone()))
        method = TpuUnquantizedFusedMoEMethod()
        method.process_weights_after_loading(layer)
        self.assertEqual(layer.tpu_gmm_pad, 64)
        self.assertEqual(tuple(layer.w13_weight.shape), (4, 128, 128))
        self.assertEqual(tuple(layer.w2_weight.shape), (4, 128, 128))
        method.restore_weights_before_loading(layer)
        self.assertIsNone(layer.tpu_gmm_pad)
        self.assertTrue(torch.equal(layer.w13_weight.data, w13_orig))
        self.assertTrue(torch.equal(layer.w2_weight.data, w2_orig))


class _StubLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f, dtype=dtype))

    def weight_loader(self, param: nn.Parameter, loaded: torch.Tensor):
        param.data.copy_(loaded)

    def forward(self, x: torch.Tensor):
        return F.linear(x, self.weight), None


class _StubQKV(nn.Module):
    def __init__(self, config: ErgoConfig, dtype: torch.dtype):
        super().__init__()
        self.head_size = config.head_dim
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        self.q_proj_shard_size = self.total_num_heads * self.head_size
        self.kv_proj_shard_size = self.total_num_kv_heads * self.head_size
        out_f = self.q_proj_shard_size + 2 * self.kv_proj_shard_size
        self.weight = nn.Parameter(torch.empty(out_f, config.hidden_size, dtype=dtype))

    def forward(self, x: torch.Tensor):
        return F.linear(x, self.weight), None


class _StubExperts(nn.Module):
    def __init__(self, config: ErgoConfig, dtype: torch.dtype):
        super().__init__()
        self.w13_weight = nn.Parameter(
            torch.empty(
                config.num_experts,
                config.moe_intermediate_size,
                config.hidden_size,
                dtype=dtype,
            )
        )
        self.w2_weight = nn.Parameter(
            torch.empty(
                config.num_experts,
                config.hidden_size,
                config.moe_intermediate_size,
                dtype=dtype,
            )
        )

    def forward(self, x: torch.Tensor, topk_output):
        t, h = x.shape
        k = topk_output.topk_ids.shape[1]
        out = torch.zeros((t, k, h), dtype=x.dtype)
        for ti in range(t):
            for ki in range(k):
                e = int(topk_output.topk_ids[ti, ki])
                up = F.relu(F.linear(x[ti], self.w13_weight[e])).square()
                out[ti, ki] = F.linear(up, self.w2_weight[e])
        return out


def _build_cpu_attention(
    config: ErgoConfig,
    layer_id: int,
    rotary: ErgoInterleavedRope,
    dtype: torch.dtype,
) -> ErgoAttention:
    is_local = config.layer_types[layer_id] == "sliding_attention"
    scale = config.head_dim**-0.5
    if not is_local and config.global_attention_scale is not None:
        scale *= config.global_attention_scale
    sw = config.sliding_window - 1 if is_local else -1

    attn = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(attn)
    attn.head_dim = config.head_dim
    attn.wqkv = _StubQKV(config, dtype)
    attn.wo = _StubLinear(config.hidden_size, config.hidden_size, dtype)
    attn.q_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
    attn.k_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
    attn.rotary_emb = rotary if is_local else None
    attn.attn = lambda q, k, v, _fb, _s=scale, _sw=sw: _eager_causal_attention(
        q.reshape(q.shape[0], -1, config.head_dim),
        k.reshape(k.shape[0], -1, config.head_dim),
        v.reshape(v.shape[0], -1, config.head_dim),
        scale=_s,
        sliding_window_size=_sw,
    )
    return attn


def _build_cpu_moe(config: ErgoConfig, dtype: torch.dtype) -> ErgoMoEFeedForward:
    ff = ErgoMoEFeedForward.__new__(ErgoMoEFeedForward)
    nn.Module.__init__(ff)
    ff.moe_ep_size = 1
    ff.moe_tp_size = 1
    ff.moe_tp_rank = 0
    ff.num_experts = config.num_experts
    ff.top_k = config.num_experts_per_tok
    ff.rms_norm_eps = config.rms_norm_eps
    ff.use_expert_output_norm = config.moe_expert_output_rms_norm
    ff.route_scale = float(config.moe_routed_scaling_factor)
    ff.first_local_expert_id = 0
    ff.end_local_expert_id = config.num_experts
    ff.gate_kernel = nn.Parameter(
        torch.empty(config.num_experts, config.hidden_size, dtype=torch.float32)
    )
    ff.router_bias = nn.Parameter(torch.zeros(config.num_experts, dtype=torch.float32))
    ff.experts = _StubExperts(config, dtype)
    ff.expert_output_norm = ErgoNormScale((config.num_experts, config.hidden_size))
    ff.shared_up_proj = _StubLinear(
        config.hidden_size, config.shared_intermediate_size, dtype
    )
    ff.shared_down_proj = _StubLinear(
        config.shared_intermediate_size, config.hidden_size, dtype
    )
    ff.shared_expert_output_norm = ErgoNormScale((config.hidden_size,))
    return ff


class TestErgoWeightLoadingAndParity(CustomTestCase):
    def _build_cpu_ergo_model(self, config: ErgoConfig, dtype: torch.dtype):
        """Construct a lightweight CPU-testable ErgoForCausalLM with stubbed
        distributed/attention/FusedMoE leaves so tests run without GPU/TPU."""
        model = nn.Module()
        model.config = config
        model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        model.start_layer = 0
        model.end_layer = config.num_hidden_layers

        body = nn.Module()
        body.pp_group = model.pp_group
        body.start_layer = 0
        body.end_layer = config.num_hidden_layers
        body.compute_dtype = dtype
        body.tok_embeddings = nn.Embedding(
            config.vocab_size, config.hidden_size, dtype=torch.float32
        )
        body.layers = nn.ModuleList()
        rotary = ErgoInterleavedRope(
            config.head_dim, config.max_position_embeddings, config.rope_theta
        )
        for layer_id in range(config.num_hidden_layers):
            if layer_id < config.num_dense_blocks:
                ff = ErgoReluSquaredFeedForward.__new__(ErgoReluSquaredFeedForward)
                nn.Module.__init__(ff)
                ff.up = _StubLinear(
                    config.hidden_size, config.first_dense_intermediate_size, dtype
                )
                ff.down = _StubLinear(
                    config.first_dense_intermediate_size, config.hidden_size, dtype
                )
            else:
                ff = _build_cpu_moe(config, dtype)

            block = ErgoBlock.__new__(ErgoBlock)
            nn.Module.__init__(block)
            block.compute_dtype = dtype
            block.attention_norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
            block.attention = _build_cpu_attention(config, layer_id, rotary, dtype)
            block.post_attention_norm = ErgoRMSNorm(
                config.hidden_size, config.rms_norm_eps
            )
            block.post_attention_residual = ErgoResidual(config.hidden_size)
            block.ffn_norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
            block.feed_forward = ff
            block.post_ffn_norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
            block.post_ffn_residual = ErgoResidual(config.hidden_size)
            body.layers.append(block)

        body.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        model.model = body
        model.output = _StubLinear(config.hidden_size, config.vocab_size, dtype)
        model.post_load_weights = lambda: ErgoForCausalLM.post_load_weights(model)
        return model

    def test_native_weight_loading_transposes_and_loaded_set(self):
        cfg = _tiny_config(num_hidden_layers=2)
        ckpt = _make_native_checkpoint(cfg, dtype=torch.bfloat16)
        model = self._build_cpu_ergo_model(cfg, dtype=torch.bfloat16)

        loaded = ErgoForCausalLM.load_weights(model, ckpt.items())
        self.assertEqual(len(loaded), len(ckpt))

        ff1 = model.model.layers[1].feed_forward
        self.assertEqual(ff1.gate_kernel.dtype, torch.float32)
        self.assertTrue(
            torch.equal(
                ff1.gate_kernel.data,
                ckpt["layers.1.feed_forward.gate_kernel"].t().float(),
            )
        )
        self.assertTrue(
            torch.equal(
                ff1.shared_up_proj.weight.data,
                ckpt["layers.1.feed_forward.shared_up_proj"].t(),
            )
        )
        self.assertTrue(
            torch.equal(
                ff1.shared_down_proj.weight.data,
                ckpt["layers.1.feed_forward.shared_down_proj"].t(),
            )
        )
        self.assertTrue(
            torch.equal(
                ff1.experts.w13_weight.data,
                ckpt["layers.1.feed_forward.up_proj"].transpose(1, 2),
            )
        )
        self.assertTrue(
            torch.equal(
                ff1.experts.w2_weight.data,
                ckpt["layers.1.feed_forward.down_proj"].transpose(1, 2),
            )
        )

        with self.assertRaises(ValueError):
            ErgoForCausalLM.load_weights(
                model, [("layers.0.unexpected.weight", torch.zeros(1))]
            )

    def test_mxfp4_weight_loading_preserves_out_in_layout_and_scales(self):
        cfg = _tiny_config(
            num_hidden_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            moe_intermediate_size=64,
        )
        ckpt = _make_native_checkpoint(cfg, dtype=torch.bfloat16)
        e, h, inter = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        # Replace layer-1 BF16 experts with serialized MXFP4 [E, out, in] uint8 + scales.
        up_u8 = (
            torch.arange(e * inter * (h // 2), dtype=torch.int64)
            .remainder(251)
            .to(torch.uint8)
            .reshape(e, inter, h // 2)
        )
        up_s = torch.full((e, inter, h // 32), 128, dtype=torch.uint8)
        down_u8 = (
            torch.arange(e * h * (inter // 2), dtype=torch.int64)
            .remainder(241)
            .to(torch.uint8)
            .reshape(e, h, inter // 2)
        )
        down_s = torch.full((e, h, inter // 32), 127, dtype=torch.uint8)
        ckpt["layers.1.feed_forward.up_proj"] = up_u8
        ckpt["layers.1.feed_forward.up_proj_scale"] = up_s
        ckpt["layers.1.feed_forward.down_proj"] = down_u8
        ckpt["layers.1.feed_forward.down_proj_scale"] = down_s

        model = self._build_cpu_ergo_model(cfg, dtype=torch.bfloat16)
        exp = model.model.layers[1].feed_forward.experts
        exp.w13_weight = nn.Parameter(torch.zeros_like(up_u8), requires_grad=False)
        exp.w13_weight_scale = nn.Parameter(torch.zeros_like(up_s), requires_grad=False)
        exp.w2_weight = nn.Parameter(torch.zeros_like(down_u8), requires_grad=False)
        exp.w2_weight_scale = nn.Parameter(
            torch.zeros_like(down_s), requires_grad=False
        )

        loaded = ErgoForCausalLM.load_weights(model, ckpt.items())
        self.assertEqual(len(loaded), len(ckpt))
        self.assertTrue(torch.equal(exp.w13_weight.data, up_u8))
        self.assertTrue(torch.equal(exp.w13_weight_scale.data, up_s))
        self.assertTrue(torch.equal(exp.w2_weight.data, down_u8))
        self.assertTrue(torch.equal(exp.w2_weight_scale.data, down_s))

    def test_four_layer_full_forward_parity_vs_hf_reference(self):
        cfg = _tiny_config(num_hidden_layers=4)
        ckpt = _make_native_checkpoint(cfg, dtype=torch.bfloat16, seed=42)
        model = self._build_cpu_ergo_model(cfg, dtype=torch.bfloat16)
        ErgoForCausalLM.load_weights(model, ckpt.items())

        input_ids = torch.tensor([3, 17, 5, 42, 11, 29], dtype=torch.long)
        positions = torch.arange(input_ids.numel(), dtype=torch.long)

        ref_logits = _hf_ergo_forward(cfg, ckpt, input_ids, positions)

        with torch.no_grad():
            hidden = ErgoModel.forward(model.model, input_ids, positions, None)
            tpu_logits = F.linear(hidden.float(), model.output.weight.float())

        max_diff = (tpu_logits - ref_logits).abs().max().item()
        self.assertLess(max_diff, 1e-4, f"max logit diff {max_diff} exceeds tolerance")
        self.assertTrue(
            torch.equal(tpu_logits.argmax(dim=-1), ref_logits.argmax(dim=-1))
        )

    def test_belongs_to_other_pp_stage_rejects_out_of_range_layers(self):
        stub = SimpleNamespace(
            config=_tiny_config(num_hidden_layers=4),
            pp_group=SimpleNamespace(is_first_rank=False, is_last_rank=True),
            start_layer=2,
            end_layer=4,
        )
        self.assertTrue(
            _belongs_to_other_pp_stage(stub, "model.layers.0.attention.wo.weight")
        )
        self.assertTrue(_belongs_to_other_pp_stage(stub, "model.tok_embeddings.weight"))
        self.assertFalse(
            _belongs_to_other_pp_stage(stub, "model.layers.2.attention.wo.weight")
        )
        self.assertFalse(_belongs_to_other_pp_stage(stub, "output.weight"))
        self.assertFalse(
            _belongs_to_other_pp_stage(stub, "model.layers.4.attention.wo.weight")
        )
        self.assertFalse(
            _belongs_to_other_pp_stage(stub, "model.layers.99.attention.wo.weight")
        )

        cfg = _tiny_config(num_hidden_layers=2)
        model = self._build_cpu_ergo_model(cfg, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            ErgoForCausalLM.load_weights(
                model, [("layers.2.attention.wo.weight", torch.zeros(1))]
            )

    def test_swiglu_feed_forward_parity(self):
        hidden, inter = 16, 24
        gen = torch.Generator().manual_seed(7)
        x = torch.randn(3, hidden, generator=gen, dtype=torch.bfloat16)
        up_gate_w = torch.randn(2 * inter, hidden, generator=gen, dtype=torch.bfloat16)
        down_w = torch.randn(hidden, inter, generator=gen, dtype=torch.bfloat16)

        ff = ErgoSwiGLUFeedForward.__new__(ErgoSwiGLUFeedForward)
        nn.Module.__init__(ff)
        ff.up_gate = lambda h: (F.linear(h, up_gate_w), None)
        ff.down = lambda h: (F.linear(h, down_w), None)

        out = ff(x)
        up, gate = F.linear(x, up_gate_w).chunk(2, dim=-1)
        ref = F.linear(up * F.silu(gate), down_w)
        self.assertTrue(torch.equal(out, ref))


if __name__ == "__main__":
    unittest.main()
