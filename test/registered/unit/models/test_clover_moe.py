# SPDX-License-Identifier: Apache-2.0
"""Unit tests for CloverMoeConfig and the CloverMoeModelLM registry entries."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.configs.clover_moe import CloverMoeConfig
from sglang.srt.configs.hybrid_arch import hybrid_gdn_config
from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    MambaAttnBackendBase,
)
from sglang.srt.models.clover_moe import (
    CloverMoeModelLM,
    bd_gdn_conv1d,
    bd_gdn_local_memory,
    block_coreset,
)
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestCloverMoeConfig(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # mamba2_cache_params reads the attention TP size from the runtime context.
        init_single_process_dist()
        override = get_context().override_server_args(tp_size=1, device="cpu")
        override.install()
        cls.addClassCleanup(override.restore)

    def test_config_registry_and_layer_layout(self):
        self.assertIs(_CONFIG_REGISTRY["clover_moe"], CloverMoeConfig)
        model_cls, arch = ModelRegistry.resolve_model_cls(["CloverMoeModelLM"])
        self.assertIs(model_cls, CloverMoeModelLM)
        self.assertEqual(arch, "CloverMoeModelLM")

        cfg = CloverMoeConfig()
        self.assertEqual(
            cfg.layers_block_type[:4],
            [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "attention",
            ],
        )
        self.assertEqual(len(cfg.linear_layer_ids), 30)
        self.assertEqual(len(cfg.full_attention_layer_ids), 10)
        self.assertEqual(cfg.mamba2_cache_params.dtype.conv, torch.bfloat16)
        self.assertEqual(cfg.mamba2_cache_params.dtype.temporal, torch.float32)

        dummy_mc = type("MC", (), {"hf_config": cfg})()
        self.assertIs(hybrid_gdn_config(dummy_mc), cfg)

    def test_config_rejects_unsupported_architecture(self):
        for bad in (
            {"mamba_ssm_dtype": "bfloat16"},
            {"moe_block_coreset_top_p": 0.0},
            {"mask_token_id": 10**7},
            {"attn_output_gate": False},
            {"layer_types": ["linear_attention"] * 3},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CloverMoeConfig(**bad)


# Reference math from Diffuspace/Clover-35B-A3B-Preview modeling_clover_moe.py
# (Apache-2.0, revision 4b0402b65e) with its input checks removed. The HF ops read
# a state pool through cache indices, where padded rows carry index -1.
def _hf_bd_gdn_conv1d(
    mixed_qkv, clean_conv_states, cache_indices, conv_weights, block_size, active, right
):
    num_tokens, channels = mixed_qkv.shape
    batch_size = cache_indices.numel()
    history = clean_conv_states.index_select(0, cache_indices.long().clamp_min(0))
    valid = active.reshape(batch_size, block_size) & (cache_indices >= 0)[:, None]
    history = history * valid.any(dim=1)[:, None, None].to(history.dtype)
    current = mixed_qkv.reshape(batch_size, block_size, channels)
    current = current * valid[:, :, None].to(current.dtype)
    conv_input = torch.cat((history, current.transpose(1, 2)), dim=-1)
    weight = conv_weights.reshape(channels, 1, -1)
    output = F.conv1d(conv_input.float(), weight.float(), groups=channels)
    width = weight.shape[-1]
    for distance in range(1, min(width, block_size)):
        output[:, :, :-distance] += (
            current[:, distance:, :].transpose(1, 2).float()
            * right[:, 0, distance - 1].float()[None, :, None]
        )
    output = F.silu(output).transpose(1, 2)
    output = output * valid[:, :, None].to(output.dtype)
    return output.reshape(num_tokens, channels).to(mixed_qkv.dtype)


def _hf_bd_gdn_local_memory(
    query, key, value, g, clean_ssm_states, cache_indices, active, scale, ls, hb, hc
):
    num_tokens = query.shape[1]
    batch_size = cache_indices.numel()
    block_size = num_tokens // batch_size
    num_value_heads = value.shape[2]
    query = query.repeat_interleave(num_value_heads // query.shape[2], dim=2)
    key = key.repeat_interleave(num_value_heads // key.shape[2], dim=2)
    valid = active.reshape(batch_size, block_size)
    valid_float = valid[:, :, None].float()
    q = query.reshape(batch_size, block_size, num_value_heads, -1).float()
    k = key.reshape(batch_size, block_size, num_value_heads, -1).float()
    v = value.reshape(batch_size, block_size, num_value_heads, -1).float()
    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)
    state = clean_ssm_states.index_select(0, cache_indices.long().clamp_min(0)).float()
    state = state * valid.any(dim=1)[:, None, None, None].float()
    history = torch.einsum("blhk,bhvk->blhv", q * scale, state)
    history = (
        history
        * g.reshape(batch_size, block_size, num_value_heads).float().exp()[..., None]
    )
    logits = torch.einsum("blhk,bshk->bhls", q, k) * ls.float().view(1, -1, 1, 1)
    logits = logits.masked_fill(~valid[:, None, None, :], float("-inf"))
    history_logit = hb.float().view(1, -1, 1, 1).expand(batch_size, -1, block_size, 1)
    ratio = torch.log(valid.sum(dim=-1).clamp_min(1).float() / 32.0)
    history_logit = history_logit + hc.float().view(1, -1, 1, 1) * ratio.view(
        batch_size, 1, 1, 1
    )
    weights = torch.softmax(torch.cat((logits, history_logit), dim=-1), dim=-1)
    local = torch.einsum(
        "bhls,bshv->blhv", weights[..., :-1], v * valid_float[..., None]
    )
    output = weights[..., -1].permute(0, 2, 1)[..., None] * history + local
    output = output * valid_float[..., None]
    return output.to(query.dtype).reshape(1, num_tokens, num_value_heads, -1)


def _hf_coreset(logits, valid, top_k, top_p):
    b, _, e = logits.shape
    ids = logits.float().argsort(dim=-1, descending=True, stable=True)[..., :top_k]
    scores = logits.float().softmax(-1).gather(-1, ids) * valid[..., None]
    totals = logits.new_zeros((b, e), dtype=torch.float32)
    totals.scatter_add_(1, ids.reshape(b, -1), scores.reshape(b, -1))
    probs = totals / totals.sum(-1, keepdim=True).clamp_min(1e-9)
    order = probs.argsort(dim=-1, descending=True, stable=True)
    sorted_probs = probs.gather(-1, order)
    keep = (sorted_probs.cumsum(-1) - sorted_probs) < top_p
    keep[:, 0] = True
    allowed = torch.zeros_like(keep).scatter(1, order, keep)
    return logits.masked_fill(valid[..., None] & ~allowed[:, None, :], -float("inf"))


def _rows_and_masks(block_size):
    # Row 0 has a cached prefix, row 1 is a fresh request whose slot holds stale
    # state, and row 2 is padding (index -1).
    cache_indices = torch.tensor([2, 1, -1])
    active = torch.ones(3, block_size, dtype=torch.bool)
    active[2] = False
    has_history = torch.tensor([True, False, False])
    return cache_indices, active, has_history


class TestCloverPreviewOpsMatchHf(CustomTestCase):
    def test_bd_gdn_conv1d_matches_hf(self):
        torch.manual_seed(7)
        block_size, channels, width = 32, 16, 4
        cache_indices, active, has_history = _rows_and_masks(block_size)
        pool = torch.randn(4, channels, width - 1)
        mixed = torch.randn(3 * block_size, channels)
        conv_weights = torch.randn(channels, 1, width)
        right = torch.randn(channels, 1, width - 1)

        # HF sees a zero history for the fresh request.
        hf_pool = pool.clone()
        hf_pool[1] = 0
        expected = _hf_bd_gdn_conv1d(
            mixed, hf_pool, cache_indices, conv_weights, block_size, active, right
        )
        actual = bd_gdn_conv1d(
            mixed,
            history=pool.index_select(0, cache_indices.clamp_min(0)),
            conv_weights=conv_weights,
            valid=active & (cache_indices >= 0)[:, None],
            has_history=has_history,
            conv_right_weight=right,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_bd_gdn_local_memory_matches_hf(self):
        torch.manual_seed(11)
        block_size, hk, hv, dk, dv = 32, 2, 4, 8, 8
        cache_indices, active, has_history = _rows_and_masks(block_size)
        active[1, 20:] = False
        num_tokens = 3 * block_size
        pool = torch.randn(4, hv, dv, dk)
        q = torch.randn(1, num_tokens, hk, dk)
        k = torch.randn(1, num_tokens, hk, dk)
        v = torch.randn(1, num_tokens, hv, dv)
        g = -torch.rand(1, num_tokens, hv)
        ls, hb, hc = torch.rand(hv) * 10, torch.rand(hv) * 5, torch.rand(hv)

        hf_pool = pool.clone()
        hf_pool[1] = 0
        expected = _hf_bd_gdn_local_memory(
            q, k, v, g, hf_pool, cache_indices, active, dk**-0.5, ls, hb, hc
        )
        actual = bd_gdn_local_memory(
            q,
            k,
            v,
            g,
            clean_state=pool.index_select(0, cache_indices.clamp_min(0)),
            valid=active & (cache_indices >= 0)[:, None],
            has_history=has_history,
            scale=dk**-0.5,
            softmax_logit_scale=ls,
            softmax_history_bias=hb,
            softmax_history_c=hc,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_block_coreset_matches_hf_with_ties_and_padding(self):
        torch.manual_seed(3)
        num_blocks, block_size, num_experts = 4, 32, 16
        for trial in range(20):
            # Coarse values force exact ties in both sorts.
            logits = (torch.randn(num_blocks, block_size, num_experts) * 2).round()
            valid = torch.ones(num_blocks, block_size, dtype=torch.bool)
            valid[-1] = False
            expected = _hf_coreset(logits, valid, top_k=4, top_p=0.9)
            actual = block_coreset(
                logits.reshape(-1, num_experts), block_size, 4, 0.9, valid=valid
            )
            torch.testing.assert_close(
                actual, expected.reshape(-1, num_experts), msg=f"trial {trial}"
            )


class TestMambaPreviewStateDefault(CustomTestCase):
    def test_reads_committed_state_and_marks_padding(self):
        conv = torch.randn(4, 6, 3)
        temporal = torch.randn(4, 2, 5, 5)
        seen_layers = []
        backend = SimpleNamespace(
            state_layer_cache=lambda layer_id: (
                seen_layers.append(layer_id)
                or SimpleNamespace(conv=[conv], temporal=temporal)
            ),
            forward_metadata=SimpleNamespace(mamba_cache_indices=torch.tensor([3, -1])),
            pad_slot_id=-1,
        )
        seq_lens = torch.tensor([40, 0])
        state = MambaAttnBackendBase.read_preview_state(
            backend, 7, SimpleNamespace(seq_lens=seq_lens)
        )
        self.assertEqual(seen_layers, [7])
        torch.testing.assert_close(state.conv[0], conv[3])
        torch.testing.assert_close(state.ssm[0], temporal[3])
        self.assertEqual(state.slot_valid.tolist(), [True, False])
        self.assertIs(state.seq_lens, seq_lens)


if __name__ == "__main__":
    unittest.main()
