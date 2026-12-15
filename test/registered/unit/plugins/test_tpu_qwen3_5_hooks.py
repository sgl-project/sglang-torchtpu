"""CPU contracts for the Qwen3.5 / Qwen3.8 TPU plugin hooks (sglang_tpu.hooks.qwen3_5).

Qwen3.8-2.4T-A95B-FP8 has ``linear_num_key_heads = 16`` and ``linear_num_value_heads = 128``
with ``num_key_value_heads = 4`` on full-attention layers. Serving across a 4-host
tpu7x 2x2x4 slice (``tp_size = 32, dcp_size = 8``) replicates each GDN Q/K head
``qk_rep = 32 // 16 = 2`` times while sharding the 128 V/Z heads to 4 per rank.

Verifies all hooks registered by ``sglang_tpu.hooks.qwen3_5.hook_specs()``:
1. ``Mamba2StateShape.create`` state sizing at ``tp = 1, 16, 32, 64``,
   head-granularity ``conv_shard_groups`` annotation, and rejection of
   non-divisible ``tp = 24``.
2. ``mamba_v2_sharded_weight_loader`` replication for both ``n_groups == 1`` and
   ``n_groups > 1``.
3. ``Qwen3_5GatedDeltaNet`` weight loading across split ``in_proj_qkv`` + ``in_proj_z``
   (Qwen3.8 checkpoint layout), 4-way split, fused ``in_proj_qkvz``, and block-FP8
   scale tensors.
4. End-to-end numerical equivalence of the full GDN layer output (summed across TP
   ranks) across ``tp = 1, 4, 8 (2x Q/K rep), 16 (4x Q/K rep)``.
5. ``Qwen3_5Attention`` head geometry under ``tp = 32, dcp = 8`` for Qwen3.8.
6. Dynamo guard stability for ``_forward_input_proj`` under ``fail_on_recompile``.
7. ``qwen3_5_text.Qwen3_5ForCausalLM`` mRoPE ``None`` guard and lazy VL
   checkpoint prefix remapping / visual+MTP skipping.
8. Heterogeneous-TP P/D conv state slice planning (both core ``disaggregation.utils``
   and Raiden ``pool_transfer.state_pools`` / ``pool_spans.state_spans``).
"""

from __future__ import annotations

import sys
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.srt import runtime_context as rc
from sglang.srt.configs import mamba_utils as mamba_utils_mod
from sglang.srt.configs.mamba_utils import Mamba2StateShape
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.disaggregation import utils as disagg_utils_mod
from sglang.srt.layers.attention.mamba import mamba as mamba_mod
from sglang.srt.layers.parameter import BlockQuantScaleParameter
from sglang.srt.models import qwen3_5 as qwen3_5_mod
from sglang.srt.models import qwen3_5_text as qwen3_5_text_mod
from sglang.srt.plugins.hook_registry import HookRegistry
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import hooks as tpu_hooks
from sglang_tpu.disaggregation.raiden import pool_spans as raiden_pool_spans
from sglang_tpu.disaggregation.raiden import pool_transfer as raiden_pool_transfer
from sglang_tpu.disaggregation.raiden.common import StateShard
from sglang_tpu.hooks import qwen3_5 as qwen3_5_hooks

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _gdn_config(
    *,
    hidden_size: int = 64,
    num_k_heads: int = 4,
    num_v_heads: int = 16,
    head_k_dim: int = 16,
    head_v_dim: int = 16,
    conv_kernel: int = 4,
    dtype: torch.dtype = torch.float32,
):
    return SimpleNamespace(
        model_type="qwen3_5_moe_text",
        hidden_size=hidden_size,
        linear_num_key_heads=num_k_heads,
        linear_num_key_heads_cpu=num_k_heads,
        linear_num_value_heads=num_v_heads,
        linear_num_value_heads_cpu=num_v_heads,
        linear_key_head_dim=head_k_dim,
        linear_value_head_dim=head_v_dim,
        linear_conv_kernel_dim=conv_kernel,
        hidden_act="silu",
        output_gate_type="swish",
        rms_norm_eps=1e-6,
        torch_dtype=dtype,
    )


def _build_gdn_layer(cfg, tp_size: int, tp_rank: int):
    with (
        get_context().override_server_args(tp_size=tp_size),
        rc.get_parallel().override(tp_rank=tp_rank, attn_tp_rank=tp_rank),
        patch.object(qwen3_5_mod, "_is_tpu", True),
        patch.object(qwen3_5_mod, "_is_cpu", False),
        torch.no_grad(),
    ):
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(cfg.torch_dtype)
        try:
            return qwen3_5_mod.Qwen3_5GatedDeltaNet(
                config=cfg, layer_id=0, quant_config=None
            )
        finally:
            torch.set_default_dtype(old_dtype)


def _load_gdn_weights(layer, weights: dict, tp_size: int, tp_rank: int, mode: str):
    """Load checkpoint weights into one TP rank of ``Qwen3_5GatedDeltaNet``."""
    with (
        get_context().override_server_args(tp_size=tp_size),
        rc.get_parallel().override(tp_rank=tp_rank, attn_tp_rank=tp_rank),
        torch.no_grad(),
    ):
        qkvz_loader = layer.in_proj_qkvz.weight.weight_loader
        ba_loader = layer.in_proj_ba.weight.weight_loader
        q, k, v, z = weights["q"], weights["k"], weights["v"], weights["z"]
        if mode == "split_qkv_z":
            qkvz_loader(
                layer.in_proj_qkvz.weight, torch.cat([q, k, v], dim=0), (0, 1, 2)
            )
            qkvz_loader(layer.in_proj_qkvz.weight, z, 3)
        elif mode == "four_way":
            for idx, part in enumerate((q, k, v, z)):
                qkvz_loader(layer.in_proj_qkvz.weight, part, idx)
        elif mode == "fused":
            qkvz_loader(layer.in_proj_qkvz.weight, torch.cat([q, k, v, z], dim=0), None)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        ba_loader(layer.in_proj_ba.weight, weights["b"], 0)
        ba_loader(layer.in_proj_ba.weight, weights["a"], 1)
        layer.conv1d.weight.weight_loader(layer.conv1d.weight, weights["conv1d"])
        layer.A_log.weight_loader(layer.A_log, weights["A_log"])
        layer.dt_bias.weight_loader(layer.dt_bias, weights["dt_bias"])
        layer.norm.weight.copy_(weights["norm"])
        layer.out_proj.weight.weight_loader(layer.out_proj.weight, weights["out_proj"])


def _run_local_gdn_forward(layer, x: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch execution of one TP rank's GDN shard (exact GDN recurrence)."""
    with torch.no_grad():
        proj_qkvz = F.linear(x, layer.in_proj_qkvz.weight)
        proj_ba = F.linear(x, layer.in_proj_ba.weight)
        query, key, value, z, b, a = layer.fix_query_key_value_ordering(
            proj_qkvz, proj_ba
        )
        # Causal depthwise conv1d + SiLU on concatenated [query, key, value]
        T = x.shape[0]
        mixed_qkv = torch.cat([query, key, value.reshape(T, -1)], dim=-1)
        K = layer.conv_kernel_size
        padded = F.pad(mixed_qkv.transpose(0, 1).unsqueeze(0), (K - 1, 0))
        conv_out = F.conv1d(
            padded, layer.conv1d.weight, bias=None, groups=mixed_qkv.shape[-1]
        )
        conv_out = F.silu(conv_out.squeeze(0).transpose(0, 1))

        k_tp = layer.local_key_dim
        v_tp = layer.local_num_v_heads * layer.head_v_dim
        q_c, k_c, v_c = conv_out.split([k_tp, k_tp, v_tp], dim=-1)
        hk = layer.local_num_k_heads
        hv = layer.local_num_v_heads
        dk = layer.head_k_dim
        dv = layer.head_v_dim
        group_ratio = hv // hk

        q_h = F.normalize(q_c.view(T, hk, dk), p=2.0, dim=-1).repeat_interleave(
            group_ratio, dim=1
        )
        k_h = F.normalize(k_c.view(T, hk, dk), p=2.0, dim=-1).repeat_interleave(
            group_ratio, dim=1
        )
        v_h = v_c.view(T, hv, dv)

        beta = torch.sigmoid(b.float())
        g = -torch.exp(layer.A_log.float()) * F.softplus(
            a.float() + layer.dt_bias.float()
        )
        scale = dk**-0.5

        state = torch.zeros(hv, dv, dk, dtype=torch.float32)
        outs = []
        for t in range(T):
            state = state * torch.exp(g[t]).view(hv, 1, 1)
            k_t = k_h[t].float()
            v_t = v_h[t].float()
            q_t = q_h[t].float() * scale
            kv_mem = torch.einsum("hvk,hk->hv", state, k_t)
            delta = (v_t - kv_mem) * beta[t].unsqueeze(-1)
            state = state + torch.einsum("hv,hk->hvk", delta, k_t)
            out_t = torch.einsum("hvk,hk->hv", state, q_t)
            outs.append(out_t)
        core_out = torch.stack(outs, dim=0).to(x.dtype)
        normed = layer.norm(core_out.reshape(-1, dv), z.reshape(-1, dv)).reshape(
            T, hv * dv
        )
        return F.linear(normed, layer.out_proj.weight)


@contextmanager
def _installed_qwen3_5_hooks():
    """Install ``sglang_tpu.hooks.qwen3_5`` hooks and restore originals on exit."""
    gdn_cls = qwen3_5_mod.Qwen3_5GatedDeltaNet
    text_cls = qwen3_5_text_mod.Qwen3_5ForCausalLM
    orig_gdn_split = gdn_cls.__dict__["_get_split_sizes_for_param"]
    orig_gdn_packed = gdn_cls.__dict__["_make_packed_weight_loader"]
    orig_state_create = Mamba2StateShape.__dict__["create"]

    with ExitStack() as stack:
        stack.enter_context(patch.object(HookRegistry, "_hooks", defaultdict(list)))
        stack.enter_context(patch.object(HookRegistry, "_patched", set()))
        stack.enter_context(patch.object(HookRegistry, "_substituted", set()))
        stack.enter_context(patch.object(gdn_cls, "__init__", gdn_cls.__init__))
        stack.enter_context(
            patch.object(gdn_cls, "_get_split_sizes_for_param", orig_gdn_split)
        )
        stack.enter_context(
            patch.object(gdn_cls, "_make_packed_weight_loader", orig_gdn_packed)
        )
        stack.enter_context(
            patch.object(
                mamba_mod,
                "mamba_v2_sharded_weight_loader",
                mamba_mod.mamba_v2_sharded_weight_loader,
            )
        )
        stack.enter_context(
            patch.object(
                qwen3_5_mod,
                "mamba_v2_sharded_weight_loader",
                qwen3_5_mod.mamba_v2_sharded_weight_loader,
            )
        )
        stack.enter_context(
            patch.object(
                mamba_utils_mod,
                "extra_groups_for_head_shards",
                mamba_utils_mod.extra_groups_for_head_shards,
            )
        )
        stack.enter_context(
            patch.object(
                mamba_mod,
                "extra_groups_for_head_shards",
                mamba_mod.extra_groups_for_head_shards,
            )
        )
        stack.enter_context(patch.object(Mamba2StateShape, "create", orig_state_create))
        stack.enter_context(
            patch.object(
                disagg_utils_mod,
                "compute_mamba_state_slice_blocks",
                disagg_utils_mod.compute_mamba_state_slice_blocks,
            )
        )
        stack.enter_context(patch.object(text_cls, "forward", text_cls.forward))
        stack.enter_context(
            patch.object(text_cls, "load_weights", text_cls.load_weights)
        )

        qwen_targets = {target for target, _, _ in qwen3_5_hooks.hook_specs()}
        registered_targets = set()
        for target, hook, hook_type in tpu_hooks.HOOKS:
            if target in qwen_targets:
                HookRegistry.register(target, hook, hook_type)
                registered_targets.add(target)
        assert registered_targets == qwen_targets
        HookRegistry.apply_hooks()
        assert qwen_targets <= HookRegistry._patched
        yield


@pytest.fixture
def installed_hooks():
    with _installed_qwen3_5_hooks():
        yield


class TestTpuQwen35Hooks(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(_installed_qwen3_5_hooks())

    def test_mamba2_state_shape_rejects_non_divisible_tp(self):
        with self.assertRaises(AssertionError):
            Mamba2StateShape.create(
                tp_world_size=24,
                intermediate_size=16384,
                n_groups=16,
                num_heads=128,
                head_dim=128,
                state_size=128,
                conv_kernel=4,
            )

    def test_mamba_v2_sharded_weight_loader_replicates_groups(self):
        g = torch.Generator().manual_seed(7)
        # 4 K groups of dim 8 -> key_dim=32; value_dim=64; TP=8 (2x Q/K rep)
        q_full = torch.randn(32, 1, 4, generator=g)
        k_full = torch.randn(32, 1, 4, generator=g)
        v_full = torch.randn(64, 1, 4, generator=g)
        loaded = torch.cat([q_full, k_full, v_full], dim=0)

        spec = [(64, 32, True), (64, 32, True), (64, 0, False)]
        for tp_rank in range(8):
            param = torch.empty(24, 1, 4)
            mamba_mod.mamba_v2_sharded_weight_loader(spec, tp_size=8, tp_rank=tp_rank)(
                param, loaded
            )
            qk_group = tp_rank // 2
            self.assertTrue(
                torch.equal(param[:8], q_full[qk_group * 8 : (qk_group + 1) * 8])
            )
            self.assertTrue(
                torch.equal(param[8:16], k_full[qk_group * 8 : (qk_group + 1) * 8])
            )
            self.assertTrue(
                torch.equal(param[16:24], v_full[tp_rank * 8 : (tp_rank + 1) * 8])
            )

        # Legacy n_groups == 1 replication across TP=4 stays identical.
        b_full = torch.randn(8, 1, 4, generator=g)
        c_full = torch.randn(8, 1, 4, generator=g)
        x_full = torch.randn(32, 1, 4, generator=g)
        loaded_1g = torch.cat([x_full, b_full, c_full], dim=0)
        spec_1g = [(32, 0, False), (32, 24, True), (32, 24, True)]
        for tp_rank in range(4):
            param = torch.empty(24, 1, 4)
            mamba_mod.mamba_v2_sharded_weight_loader(
                spec_1g, tp_size=4, tp_rank=tp_rank
            )(param, loaded_1g)
            self.assertTrue(
                torch.equal(param[:8], x_full[tp_rank * 8 : (tp_rank + 1) * 8])
            )
            self.assertTrue(torch.equal(param[8:16], b_full))
            self.assertTrue(torch.equal(param[16:24], c_full))

    def test_block_quant_scale_split_and_qk_replication(self):
        # 16 K heads (dim 128 -> 2048), 128 V heads (dim 128 -> 16384), TP=32 (qk_rep=2),
        # block_size=[128, 128] -> per-rank scale blocks: [1, 1, 4, 4] = 10 rows.
        calls = []

        def fake_orig_loader(p, chunk, shard_id):
            calls.append((module.tp_group.rank_in_group, shard_id, chunk.clone()))

        orig_tp_group = SimpleNamespace(rank_in_group=5, world_size=32)
        module = SimpleNamespace(
            output_sizes=[4096, 4096, 16384, 16384],
            _checkpoint_output_sizes=[2048, 2048, 16384, 16384],
            _shard_tp_reps=(2, 2, 1, 1),
            tp_group=orig_tp_group,
            use_presharded_weights=False,
            quant_method=SimpleNamespace(
                quant_config=SimpleNamespace(weight_block_size=[128, 128])
            ),
        )
        scale_param = BlockQuantScaleParameter(
            data=torch.zeros(10, 64),
            output_dim=0,
            input_dim=1,
            weight_loader=fake_orig_loader,
        )
        wrapped = qwen3_5_mod.Qwen3_5GatedDeltaNet._make_packed_weight_loader(
            module, fake_orig_loader
        )
        # Checkpoint in_proj_qkv.weight_scale_inv has 16 + 16 + 128 = 160 rows.
        loaded_qkv_scale = torch.arange(160 * 64, dtype=torch.float32).reshape(160, 64)
        loaded_z_scale = torch.arange(128 * 64, dtype=torch.float32).reshape(128, 64)
        wrapped(scale_param, loaded_qkv_scale, (0, 1, 2))
        wrapped(scale_param, loaded_z_scale, 3)

        self.assertIs(module.tp_group, orig_tp_group)
        self.assertEqual(module.tp_group.rank_in_group, 5)
        self.assertEqual([c[:2] for c in calls], [(2, 0), (2, 1), (5, 2), (5, 3)])
        self.assertEqual([c[2].shape[0] for c in calls], [16, 16, 128, 128])

    def test_qwen38_full_attention_dcp8_tp32_geometry(self):
        from sglang.srt.distributed.utils import get_group_rank_size
        from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer

        cfg = SimpleNamespace(
            model_type="qwen3_5_text",
            num_hidden_layers=4,
            full_attention_interval=4,
            hidden_size=8192,
            intermediate_size=8192,
            hidden_act="silu",
            num_attention_heads=64,
            num_attention_heads_cpu=64,
            num_key_value_heads=4,
            head_dim=256,
            rms_norm_eps=1e-6,
            attention_bias=False,
            attn_output_gate=True,
            max_position_embeddings=4096,
            partial_rotary_factor=0.25,
            rope_parameters={
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
        )
        model_config = ModelConfig.__new__(ModelConfig)
        model_config.hf_config = SimpleNamespace(model_type="qwen3_5_moe_text")
        model_config.hf_text_config = SimpleNamespace(num_key_value_heads=4)
        model_config.is_draft_model = False
        pool_kv_heads = model_config.get_num_kv_heads(32, dcp_size=8)
        self.assertEqual(pool_kv_heads, 1)

        with (
            get_context().override_server_args(
                tp_size=32,
                dcp_size=8,
                dcp_comm_backend="ag_rs",
                page_size=256,
                chunked_prefill_size=4096,
            ),
            rc.get_parallel().override(
                tp_rank=13,
                attn_tp_rank=13,
                dcp_rank=13 % 8,
                attn_dcp_rank=13 % 8,
                pp_rank=0,
            ),
            patch(
                "sglang.srt.models.qwen3_5.get_rope",
                return_value=torch.nn.Identity(),
            ),
            torch.device("meta"),
        ):
            attn = Qwen3_5AttentionDecoderLayer(
                config=cfg, layer_id=3, quant_config=None, build_stages=False
            )

        self.assertEqual(attn.num_heads, 2)
        self.assertEqual(attn.num_kv_heads, 1)
        self.assertEqual(attn.kv_tp_size, 4)
        self.assertEqual(attn.kv_tp_rank, 13 // 8)
        self.assertEqual(get_group_rank_size(attn.qkv_proj.kv_tp_group), (13 // 8, 4))
        self.assertEqual(attn.attn.tp_k_head_num, pool_kv_heads)
        self.assertEqual(attn.attn.tp_q_head_num % attn.attn.tp_k_head_num, 0)

    def test_dynamo_guard_stability_input_proj(self):
        """_fused_input_proj_cpu_enabled is eagerly resolved during __init__ off
        CPU so the first compiled _forward_input_proj trace never mutates
        LazyValue._creator or invalidates Dynamo guards under fail_on_recompile.
        """
        gdn = _build_gdn_layer(_gdn_config(dtype=torch.bfloat16), tp_size=4, tp_rank=0)
        gdn.in_proj_qkvz.weight.data.normal_(0, 0.02)
        gdn.in_proj_ba.weight.data.normal_(0, 0.02)
        x = torch.randn(4, 64, dtype=torch.bfloat16)

        self.assertIsNone(gdn._fused_input_proj_cpu_enabled._creator)
        self.assertFalse(gdn._fused_input_proj_cpu_enabled.value)

        with patch.object(qwen3_5_mod, "_is_cpu", False):
            compiled_proj = torch.compile(
                gdn._forward_input_proj, backend="eager", fullgraph=False
            )
            qkvz_0, ba_0 = compiled_proj(x)
            with torch.compiler.set_stance("fail_on_recompile"):
                qkvz_1, ba_1 = compiled_proj(x)
            torch.testing.assert_close(qkvz_0, qkvz_1)
            torch.testing.assert_close(ba_0, ba_1)

    def test_qwen3_5_text_mrope_guard_and_vl_load_weights_hook(self):
        from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM

        seen_positions = []

        def spy_backbone(input_ids, positions, forward_batch, *args, **kwargs):
            seen_positions.append(positions)
            return input_ids.to(torch.bfloat16).unsqueeze(-1)

        outer = Qwen3_5ForCausalLM.__new__(Qwen3_5ForCausalLM)
        torch.nn.Module.__init__(outer)
        outer.is_mrope_enabled = True
        outer.pp_group = SimpleNamespace(is_last_rank=True, world_size=1)
        outer.config = SimpleNamespace(tie_word_embeddings=False)
        outer.pooler = None
        outer.model = spy_backbone
        outer.lm_head = torch.nn.Linear(2, 4, bias=False)
        outer.logits_processor = lambda input_ids, hs, lm_head, batch, aux: hs

        ids = torch.tensor([3, 5], dtype=torch.int64)
        pos = torch.tensor([1, 2], dtype=torch.int64)
        mrope_pos = torch.tensor([[1, 2], [1, 2], [1, 2]], dtype=torch.int64)

        # mrope_positions=None must keep original positions and leave is_mrope_enabled True.
        outer.forward(ids, pos, SimpleNamespace(mrope_positions=None))
        self.assertTrue(outer.is_mrope_enabled)
        self.assertTrue(torch.equal(seen_positions[-1], pos))

        # Non-None mrope_positions still keeps 1-D positions when provided so
        # serving matches Qwen3VLDecoderTpuCompilePolicy's 1-D text warmup.
        outer.forward(ids, pos, SimpleNamespace(mrope_positions=mrope_pos))
        self.assertTrue(outer.is_mrope_enabled)
        self.assertTrue(torch.equal(seen_positions[-1], pos))

        # When positions is None, fall back to forward_batch.mrope_positions.
        outer.forward(ids, None, SimpleNamespace(mrope_positions=mrope_pos))
        self.assertTrue(outer.is_mrope_enabled)
        self.assertTrue(torch.equal(seen_positions[-1], mrope_pos))

        # VL-packaged text checkpoint prefix remapping and lazy visual/MTP skipping.
        seen_body = []

        class _Body(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = torch.nn.Embedding(4, 2)

            def load_weights(self, weights):
                for name, tensor in weights:
                    seen_body.append((name, tensor.clone()))
                return {name for name, _ in seen_body}

        outer.model = _Body()
        streamed = [
            ("model.language_model.layers.0.input_layernorm.weight", torch.ones(2)),
            ("model.visual.patch_embed.weight", torch.ones(2)),
            ("visual.patch_embed.weight", torch.ones(2)),
            ("mtp.fc.weight", torch.ones(2)),
            ("model.mtp.layers.0.mlp.experts.0.down_proj.weight", torch.ones(2)),
            ("model.lm_head.weight", torch.full((4, 2), 3.0)),
        ]
        loaded = outer.load_weights(iter(streamed))
        self.assertEqual(
            loaded,
            {"model.layers.0.input_layernorm.weight", "lm_head.weight"},
        )
        self.assertEqual([n for n, _ in seen_body], ["layers.0.input_layernorm.weight"])
        self.assertTrue(torch.equal(outer.lm_head.weight, torch.full((4, 2), 3.0)))

    def test_pd_gdn_conv_state_metadata_and_validation(self):
        """Verify Qwen3_5MoeTextConfig publishes head-granularity groups and
        missing or stale plain-int metadata fails loudly."""
        from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig

        text_cfg = Qwen3_5MoeTextConfig(
            num_hidden_layers=4,
            full_attention_interval=4,
            linear_num_key_heads=16,
            linear_num_value_heads=128,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
        )
        with get_context().override_server_args(tp_size=32):
            cache_params = text_cfg.mamba2_cache_params
        self.assertEqual(
            cache_params.shape.conv_shard_groups,
            [(2048, 128), (2048, 128), (16384, 128)],
        )
        self.assertEqual(cache_params.shape.conv, [(768, 3)])

        with self.assertRaises(ValueError):
            disagg_utils_mod.compute_mamba_state_slice_blocks(
                src_dim=768,
                dst_dim=1280,
                src_attn_tp_size=32,
                dst_attn_tp_size=16,
                dst_tp_rank_in_group=0,
                local_tp_rank_in_group=1,
                conv_shard_groups=None,
            )
        with self.assertRaises(ValueError):
            disagg_utils_mod.compute_mamba_state_slice_blocks(
                src_dim=768,
                dst_dim=1280,
                src_attn_tp_size=32,
                dst_attn_tp_size=16,
                dst_tp_rank_in_group=0,
                local_tp_rank_in_group=1,
                conv_shard_groups=[2048, 2048, 16384],
            )

    def test_raiden_state_pools_and_spans_accept_head_granularity_groups(self):
        # Verify Raiden state_pools and state_spans handle head-granularity
        # (full_dim, head_dim) tuples for both unreplicated (TP=16) and
        # replicated (TP=32) Qwen3.8 conv state pools.
        groups = [(2048, 128), (2048, 128), (16384, 128)]
        shard_desc = StateShard(kind="conv", layer_id=0, axis=2, groups=groups)

        # TP=16 (unreplicated): dim = 128 + 128 + 1024 = 1280
        tp16_groups = SimpleNamespace(
            state=[torch.zeros(4, 3, 1, 1280, dtype=torch.bfloat16)],
            state_shards=[shard_desc],
        )
        pools_16 = raiden_pool_transfer.state_pools(tp16_groups, attn_tp_size=16)
        self.assertEqual(pools_16[0]["shard"]["full_dim"], 20480)
        self.assertEqual(pools_16[0]["shard"]["dim"], 1280)

        # TP=32 (2x Q/K replicated): dim = 128 + 128 + 512 = 768
        tp32_groups = SimpleNamespace(
            state=[torch.zeros(4, 3, 1, 768, dtype=torch.bfloat16)],
            state_shards=[shard_desc],
        )
        pools_32 = raiden_pool_transfer.state_pools(tp32_groups, attn_tp_size=32)
        self.assertEqual(pools_32[0]["shard"]["full_dim"], 20480)
        self.assertEqual(pools_32[0]["shard"]["dim"], 768)

        # Scatter TP=16 -> TP=32 state_shard_spans should succeed and emit 3 sub-block
        # spans per destination rank (2 consumer ranks per TP=16 producer rank).
        spans = raiden_pool_spans.state_shard_spans(
            pools_16, rows=[1], workers=16, rank=0, dst_attn_tp=32
        )
        self.assertEqual(len(spans), 1)
        self.assertEqual(len(spans[0].spans), 6)


@pytest.mark.parametrize(
    ("tp", "expected_conv_dim", "expected_hv"),
    [
        pytest.param(1, 2048 * 2 + 16384, 128, id="tp1"),
        pytest.param(16, 128 * 2 + 1024, 8, id="tp16"),
        pytest.param(32, 128 * 2 + 512, 4, id="tp32"),
        pytest.param(64, 128 * 2 + 256, 2, id="tp64"),
    ],
)
def test_mamba2_state_shape_qwen38_geometry(
    installed_hooks, tp, expected_conv_dim, expected_hv
):
    del installed_hooks
    # Qwen3.8-2.4T: n_groups=16, num_heads=128, d=128, K=4
    shape = Mamba2StateShape.create(
        tp_world_size=tp,
        intermediate_size=16384,
        n_groups=16,
        num_heads=128,
        head_dim=128,
        state_size=128,
        conv_kernel=4,
        conv_shard_groups=[2048, 2048, 16384],
    )
    assert shape.conv == [(expected_conv_dim, 3)]
    assert shape.temporal == (expected_hv, 128, 128)
    assert shape.num_k_heads_per_tp == max(1, 16 // tp)
    assert shape.conv_shard_groups == [(2048, 128), (2048, 128), (16384, 128)]


@pytest.mark.parametrize("tp_size", [4, 8, 16])
@pytest.mark.parametrize("mode", ["split_qkv_z", "four_way", "fused"])
def test_checkpoint_formats_and_forward_equivalence_across_tp(
    installed_hooks, tp_size, mode
):
    del installed_hooks
    cfg = _gdn_config()
    g = torch.Generator().manual_seed(42)
    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim  # 64
    val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim  # 256
    weights = {
        "q": torch.randn(key_dim, cfg.hidden_size, generator=g) * 0.1,
        "k": torch.randn(key_dim, cfg.hidden_size, generator=g) * 0.1,
        "v": torch.randn(val_dim, cfg.hidden_size, generator=g) * 0.1,
        "z": torch.randn(val_dim, cfg.hidden_size, generator=g) * 0.1,
        "b": torch.randn(cfg.linear_num_value_heads, cfg.hidden_size, generator=g)
        * 0.1,
        "a": torch.randn(cfg.linear_num_value_heads, cfg.hidden_size, generator=g)
        * 0.1,
        "conv1d": torch.randn(
            key_dim * 2 + val_dim, 1, cfg.linear_conv_kernel_dim, generator=g
        )
        * 0.1,
        "A_log": torch.randn(cfg.linear_num_value_heads, generator=g) * 0.1,
        "dt_bias": torch.randn(cfg.linear_num_value_heads, generator=g) * 0.1,
        "norm": torch.ones(cfg.linear_value_head_dim),
        "out_proj": torch.randn(cfg.hidden_size, val_dim, generator=g) * 0.1,
    }
    x = torch.randn(9, cfg.hidden_size, generator=g)

    ref_layer = _build_gdn_layer(cfg, tp_size=1, tp_rank=0)
    _load_gdn_weights(ref_layer, weights, tp_size=1, tp_rank=0, mode="split_qkv_z")
    ref_out = _run_local_gdn_forward(ref_layer, x)

    rank_outputs = []
    for tp_rank in range(tp_size):
        layer = _build_gdn_layer(cfg, tp_size=tp_size, tp_rank=tp_rank)
        assert layer.config is cfg
        _load_gdn_weights(layer, weights, tp_size, tp_rank, mode=mode)
        if mode != "split_qkv_z":
            baseline = _build_gdn_layer(cfg, tp_size=tp_size, tp_rank=tp_rank)
            _load_gdn_weights(baseline, weights, tp_size, tp_rank, mode="split_qkv_z")
            assert torch.equal(baseline.in_proj_qkvz.weight, layer.in_proj_qkvz.weight)
        rank_outputs.append(_run_local_gdn_forward(layer, x))
    tp_sum = torch.stack(rank_outputs, dim=0).sum(dim=0)
    torch.testing.assert_close(
        tp_sum,
        ref_out,
        rtol=1e-5,
        atol=1e-5,
        msg=f"GDN forward mismatch at tp_size={tp_size}, mode={mode}",
    )


@pytest.mark.parametrize(
    ("tpu_layout", "outer_count"),
    [
        pytest.param(False, 1, id="gpu_layout"),
        pytest.param(True, 3, id="tpu_layout"),
    ],
)
@pytest.mark.parametrize(
    ("src_tp", "dst_tp"),
    [
        (16, 32),
        (32, 16),
        (8, 32),
        (32, 8),
        (32, 64),
        (64, 32),
    ],
)
def test_pd_gdn_conv_state_slice_with_qk_replication(
    installed_hooks, tpu_layout, outer_count, src_tp, dst_tp
):
    """Heterogeneous-TP P/D GDN conv_state resharding when one or both
    sides replicate Q/K heads (attn_tp_size > linear_num_key_heads).
    """
    del installed_hooks
    # Canonical global [Q, K, V] conv state (scaled down to dk=dv=8 with
    # nk=16, nv=128 -> Qwen3.8 head counts) across scatter and aggregation.
    nk, nv, dk, dv, km1 = 16, 128, 8, 8, 3
    groups = [(nk * dk, dk), (nk * dk, dk), (nv * dv, dv)]
    g = torch.Generator().manual_seed(123)
    q_global = torch.randint(0, 100000, (km1, nk * dk), generator=g, dtype=torch.int32)
    k_global = torch.randint(0, 100000, (km1, nk * dk), generator=g, dtype=torch.int32)
    v_global = torch.randint(0, 100000, (km1, nv * dv), generator=g, dtype=torch.int32)

    def rank_conv_bytes(tp: int, rank: int) -> tuple[int, bytearray]:
        def slice_part(arr: torch.Tensor, nh: int, hd: int) -> torch.Tensor:
            if nh >= tp:
                sub = (nh * hd) // tp
                return arr[:, rank * sub : (rank + 1) * sub]
            rep = tp // nh
            grp = rank // rep
            return arr[:, grp * hd : (grp + 1) * hd]

        cat_km1_dim = torch.cat(
            [
                slice_part(q_global, nk, dk),
                slice_part(k_global, nk, dk),
                slice_part(v_global, nv, dv),
            ],
            dim=1,
        ).contiguous()
        conv_dim_local = cat_km1_dim.shape[1]
        buf = cat_km1_dim if tpu_layout else cat_km1_dim.transpose(0, 1).contiguous()
        return conv_dim_local, bytearray(buf.numpy().tobytes())

    src_ranks = [rank_conv_bytes(src_tp, r) for r in range(src_tp)]
    dst_ranks = [rank_conv_bytes(dst_tp, r) for r in range(dst_tp)]
    src_dim, src_item_len = src_ranks[0][0], len(src_ranks[0][1])
    dst_dim, dst_item_len = dst_ranks[0][0], len(dst_ranks[0][1])

    for d in range(dst_tp):
        actual = bytearray(dst_item_len)
        write_counts = [0] * dst_item_len
        if src_tp > dst_tp:
            wpd = src_tp // dst_tp
            writers = [d * wpd + w for w in range(wpd)]
        else:
            fanout = dst_tp // src_tp
            writers = [d // fanout]
        for s in writers:
            byte_blocks = disagg_utils_mod.compute_mamba_state_slice_byte_blocks(
                src_item_len=src_item_len,
                dst_item_len=dst_item_len,
                src_dim=src_dim,
                dst_dim=dst_dim,
                outer_count=outer_count,
                src_attn_tp_size=src_tp,
                dst_attn_tp_size=dst_tp,
                dst_tp_rank_in_group=d,
                local_tp_rank_in_group=s,
                conv_shard_groups=groups,
            )
            for s_off, d_off, nbytes in byte_blocks:
                assert d_off >= 0
                assert d_off + nbytes <= dst_item_len
                actual[d_off : d_off + nbytes] = src_ranks[s][1][s_off : s_off + nbytes]
                for b_idx in range(d_off, d_off + nbytes):
                    write_counts[b_idx] += 1
        assert all(c == 1 for c in write_counts)
        assert actual == dst_ranks[d][1]


def test_raiden_state_sharding_works_without_model_hooks():
    """Verify Raiden state_sharding, state_pools, and state_shard_spans operate
    with zero dependency on Qwen3.5 hooks being registered."""
    from sglang_tpu.disaggregation.raiden import state_sharding

    groups = [(2048, 128), (2048, 128), (16384, 128)]
    assert state_sharding.resolve_conv_shard_groups(groups, 16) == (1280, 20480)
    assert state_sharding.resolve_conv_shard_groups(
        groups, 32, expected_local_dim=768
    ) == (768, 20480)
    assert state_sharding.normalize_conv_shard_groups(groups) == [
        [2048, 128],
        [2048, 128],
        [16384, 128],
    ]

    shard_desc = StateShard(kind="conv", layer_id=0, axis=2, groups=groups)
    tp32_groups = SimpleNamespace(
        state=[torch.zeros(4, 3, 1, 768, dtype=torch.bfloat16)],
        state_shards=[shard_desc],
    )
    pools_32 = raiden_pool_transfer.state_pools(tp32_groups, attn_tp_size=32)
    assert pools_32[0]["shard"]["dim"] == 768
    assert pools_32[0]["shard"]["full_dim"] == 20480

    # Aggregation TP=32 -> TP=1: even ranks emit all 3 sub-blocks (Q, K, V),
    # while odd ranks deduplicate replicated Q/K and emit only V.
    even_spans = raiden_pool_spans.state_shard_spans(
        pools_32, rows=[0], workers=32, rank=0, dst_attn_tp=1
    )
    odd_spans = raiden_pool_spans.state_shard_spans(
        pools_32, rows=[0], workers=32, rank=1, dst_attn_tp=1
    )
    assert len(even_spans[0].spans) == 3
    assert len(odd_spans[0].spans) == 1
    assert odd_spans[0].spans[0].src_offset_bytes == 256 * 2
    assert odd_spans[0].spans[0].size_bytes == 512 * 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
