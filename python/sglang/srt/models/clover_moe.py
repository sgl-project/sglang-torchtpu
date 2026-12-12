# SPDX-License-Identifier: Apache-2.0
"""Inference-only Clover hybrid-attention MoE model (CloverMoeModelLM)."""

from typing import Iterable, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.configs.clover_moe import CloverMoeConfig
from sglang.srt.layers.attention.mamba.mamba import mamba_v2_sharded_weight_loader
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.topk import TopKOutputChecker
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.weight_utils import sharded_weight_loader
from sglang.srt.models import qwen3_5, qwen3_5_text
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock

# HF's fixed block size in the BD-GDN history-bucket logit, log(valid / 32).
SOFTMAX_REFERENCE_BLOCK_SIZE = 32.0

# Parameters that exist only in Clover's side safetensors files.
_BD_GDN_PARAM_SUFFIXES = (
    "conv_right_weight",
    "bd_softmax_logit_scale",
    "bd_softmax_history_bias",
    "bd_softmax_history_c",
)


def bd_gdn_conv1d(
    mixed_qkv: torch.Tensor,
    *,
    history: torch.Tensor,
    conv_weights: torch.Tensor,
    valid: torch.Tensor,
    has_history: torch.Tensor,
    conv_right_weight: torch.Tensor,
) -> torch.Tensor:
    """Two-sided BD-GDN conv + SiLU over one block per request.

    ``history`` is each request's committed conv state, ``[B, C, K - 1]``.
    ``valid`` is ``[B, block]`` and ``has_history`` is ``[B]``.
    """
    num_tokens, channels = mixed_qkv.shape
    batch_size, block_size = valid.shape
    if num_tokens != batch_size * block_size:
        raise ValueError(
            "BD-GDN preview requires one fixed-size block per request: "
            f"{num_tokens=} != {batch_size=} * {block_size=}"
        )

    history_mask = valid.any(dim=1) & has_history
    history = history * history_mask[:, None, None].to(history.dtype)

    current = mixed_qkv.reshape(batch_size, block_size, channels)
    current = current * valid[:, :, None].to(current.dtype)
    conv_input = torch.cat((history, current.transpose(1, 2)), dim=-1).float()

    weight = conv_weights.reshape(channels, -1).float()
    width = weight.shape[-1]
    output = conv_input[:, :, :block_size] * weight[None, :, 0:1]
    for tap in range(1, width):
        output = (
            output
            + conv_input[:, :, tap : tap + block_size] * weight[None, :, tap : tap + 1]
        )

    right_weight = conv_right_weight.reshape(channels, width - 1).float()
    current_t = current.transpose(1, 2).float()
    for distance in range(1, min(width, block_size)):
        right_term = (
            current_t[:, :, distance:] * right_weight[None, :, distance - 1 : distance]
        )
        output = torch.cat(
            (output[:, :, :-distance] + right_term, output[:, :, -distance:]),
            dim=-1,
        )

    output = F.silu(output)
    output = output.transpose(1, 2) * valid[:, :, None].float()
    return output.reshape(num_tokens, channels).to(mixed_qkv.dtype)


def bd_gdn_local_memory(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    *,
    clean_state: torch.Tensor,
    valid: torch.Tensor,
    has_history: torch.Tensor,
    scale: float,
    softmax_logit_scale: torch.Tensor,
    softmax_history_bias: torch.Tensor,
    softmax_history_c: torch.Tensor,
) -> torch.Tensor:
    """BD-GDN block softmax plus a history bucket read from the clean SSM state.

    ``clean_state`` is each request's committed SSM state, ``[B, H_v, d_v, d_k]``.
    """
    num_tokens = query.shape[1]
    batch_size, block_size = valid.shape

    num_value_heads = value.shape[2]
    query = query.repeat_interleave(num_value_heads // query.shape[2], dim=2)
    key = key.repeat_interleave(num_value_heads // key.shape[2], dim=2)
    valid_float = valid[:, :, None].float()

    query_float = query.reshape(
        batch_size, block_size, num_value_heads, query.shape[-1]
    ).float()
    key_float = key.reshape(
        batch_size, block_size, num_value_heads, key.shape[-1]
    ).float()
    value_float = value.reshape(
        batch_size, block_size, num_value_heads, value.shape[-1]
    ).float()
    query_float = query_float * torch.rsqrt(
        query_float.square().sum(dim=-1, keepdim=True) + 1e-6
    )
    key_float = key_float * torch.rsqrt(
        key_float.square().sum(dim=-1, keepdim=True) + 1e-6
    )

    state_mask = valid.any(dim=1) & has_history
    clean_state = clean_state.float() * state_mask[:, None, None, None].float()
    clean_output = torch.einsum("blhk,bhvk->blhv", query_float * scale, clean_state)

    decay = g.reshape(batch_size, block_size, num_value_heads).float().exp()
    history = clean_output * decay[..., None]

    logit_scale = softmax_logit_scale.reshape(-1).float()
    history_bias = softmax_history_bias.reshape(-1).float()
    history_c = softmax_history_c.reshape(-1).float()

    logits = torch.einsum("blhk,bshk->bhls", query_float, key_float)
    logits = logits * logit_scale.view(1, -1, 1, 1)
    logits = logits.masked_fill(~valid[:, None, None, :], float("-inf"))

    valid_block_size = valid.sum(dim=-1).clamp_min(1).float()
    block_size_log_ratio = torch.log(valid_block_size / SOFTMAX_REFERENCE_BLOCK_SIZE)
    history_logit = history_bias.view(1, -1, 1, 1) + (
        history_c.view(1, -1, 1, 1) * block_size_log_ratio.view(batch_size, 1, 1, 1)
    )
    history_logit = history_logit.expand(batch_size, num_value_heads, block_size, 1)

    weights = torch.softmax(torch.cat((logits, history_logit), dim=-1), dim=-1)
    local_output = torch.einsum(
        "bhls,bshv->blhv",
        weights[..., :-1],
        value_float * valid_float[..., None],
    )
    history_weight = weights[..., -1].permute(0, 2, 1)
    output = (history_weight[..., None] * history + local_output) * valid_float[
        ..., None
    ]
    return output.to(query.dtype).reshape(
        1, num_tokens, num_value_heads, value.shape[-1]
    )


def block_coreset(
    logits: torch.Tensor,
    block_size: int,
    top_k: int,
    top_p: float,
    valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mask each block's router logits outside its top-p expert coreset.

    ``logits`` is ``[num_tokens, num_experts]``, one block per request. Tokens
    where ``valid`` is False neither vote nor get masked.
    """
    return _block_coreset_reference(logits, block_size, top_k, top_p, valid)


def _block_coreset_reference(
    logits: torch.Tensor,
    block_size: int,
    top_k: int,
    top_p: float,
    valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    num_tokens, num_experts = logits.shape
    blocks = logits.view(-1, block_size, num_experts)
    num_blocks = blocks.shape[0]
    if valid is None:
        valid = torch.ones(
            (num_blocks, block_size), dtype=torch.bool, device=logits.device
        )
    scores_all = blocks.float()
    # Stable sorts keep tie-breaking identical on every rank.
    _, sorted_ids = torch.sort(scores_all, dim=-1, descending=True, stable=True)
    ids = sorted_ids[..., :top_k]
    scores = scores_all.softmax(dim=-1).gather(-1, ids) * valid[..., None].float()
    totals = torch.zeros(
        (num_blocks, num_experts), dtype=torch.float32, device=logits.device
    )
    totals = totals.scatter_add(
        1, ids.reshape(num_blocks, -1), scores.reshape(num_blocks, -1)
    )
    probs = totals / totals.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    sorted_probs, order = torch.sort(probs, dim=-1, descending=True, stable=True)
    keep = (sorted_probs.cumsum(dim=-1) - sorted_probs) < top_p
    keep = keep | (torch.arange(num_experts, device=logits.device)[None, :] == 0)
    allowed = torch.zeros_like(keep).scatter(1, order, keep)
    masked = blocks.masked_fill(valid[..., None] & ~allowed[:, None, :], float("-inf"))
    return masked.view(num_tokens, num_experts)


class CloverGatedDeltaNet(qwen3_5.Qwen3_5GatedDeltaNet):
    """Clover GDN layer: parent causal path, read-only BD-GDN preview in DLLM_EXTEND."""

    def __init__(
        self,
        config: CloverMoeConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            alt_stream=alt_stream,
            prefix=prefix,
        )

        # HF shape [conv_dim, 1, K - 1], sharded per Q/K/V group like conv1d.weight.
        query_key_settings = (self.key_dim, 0, False)
        value_settings = (self.value_dim, 0, False)
        self.conv_right_weight = nn.Parameter(
            torch.zeros(
                self.conv_dim // self.attn_tp_size,
                1,
                self.conv_kernel_size - 1,
                dtype=self.conv1d.weight.dtype,
            )
        )
        self._override_weight_loader(
            self.conv_right_weight,
            mamba_v2_sharded_weight_loader(
                [
                    query_key_settings,
                    query_key_settings,
                    value_settings,
                ],
                self.attn_tp_size,
                self.attn_tp_rank,
            ),
        )

        # Per-value-head BD-GDN softmax preview scalars (FP32, sharded on dim 0).
        local_v_heads = self.num_v_heads // self.attn_tp_size
        self.bd_softmax_logit_scale = nn.Parameter(
            torch.full((local_v_heads,), 10.0, dtype=torch.float32)
        )
        self.bd_softmax_history_bias = nn.Parameter(
            torch.full((local_v_heads,), 5.0, dtype=torch.float32)
        )
        self.bd_softmax_history_c = nn.Parameter(
            torch.full((local_v_heads,), 1.0, dtype=torch.float32)
        )
        bd_scalar_loader = sharded_weight_loader(
            0, tp_rank_getter=lambda: self.attn_tp_rank
        )
        set_weight_attrs(
            self.bd_softmax_logit_scale, {"weight_loader": bd_scalar_loader}
        )
        set_weight_attrs(
            self.bd_softmax_history_bias, {"weight_loader": bd_scalar_loader}
        )
        set_weight_attrs(self.bd_softmax_history_c, {"weight_loader": bd_scalar_loader})

    def _forward_bd_gdn_preview(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        # The fused AR+RMSNorm path passes a (bf16, fp8, scale) tuple, and the
        # preview consumes its bf16 tensor.
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        num_tokens = hidden_states.shape[0]
        state = get_attn_backend().linear_attn_backend.read_preview_state(
            self.layer_id, forward_batch
        )
        batch_size = state.slot_valid.numel()
        block_size = num_tokens // batch_size
        extend_lens = forward_batch.extend_seq_lens
        if extend_lens is not None:
            token_pos = torch.arange(block_size, device=hidden_states.device)
            valid = state.slot_valid[:, None] & (
                token_pos[None, :] < extend_lens[:, None]
            )
            has_history = state.slot_valid & ((state.seq_lens - extend_lens) > 0)
        else:
            valid = state.slot_valid[:, None].expand(batch_size, block_size)
            has_history = state.slot_valid

        hidden_states = hidden_states * valid.reshape(-1, 1).to(hidden_states.dtype)
        projected_states_qkvz, projected_states_ba = self._forward_input_proj(
            hidden_states
        )
        query, key, value, z, _b, a = self.fix_query_key_value_ordering(
            projected_states_qkvz, projected_states_ba
        )

        k_tp = self.key_dim // self.attn_tp_size
        v_tp = self.value_dim // self.attn_tp_size
        nk_tp = self.num_k_heads // self.attn_tp_size
        nv_tp = self.num_v_heads // self.attn_tp_size

        mixed_qkv = torch.cat((query, key, value.reshape(num_tokens, v_tp)), dim=-1)
        mixed_conv = bd_gdn_conv1d(
            mixed_qkv,
            history=state.conv,
            conv_weights=self.conv1d.weight,
            valid=valid,
            has_history=has_history,
            conv_right_weight=self.conv_right_weight,
        )
        q_conv, k_conv, v_conv = mixed_conv.split([k_tp, k_tp, v_tp], dim=-1)

        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        core_attn_out = bd_gdn_local_memory(
            q_conv.reshape(1, num_tokens, nk_tp, self.head_k_dim),
            k_conv.reshape(1, num_tokens, nk_tp, self.head_k_dim),
            v_conv.reshape(1, num_tokens, nv_tp, self.head_v_dim),
            g.reshape(1, num_tokens, nv_tp),
            clean_state=state.ssm,
            valid=valid,
            has_history=has_history,
            scale=self.head_k_dim**-0.5,
            softmax_logit_scale=self.bd_softmax_logit_scale,
            softmax_history_bias=self.bd_softmax_history_bias,
            softmax_history_c=self.bd_softmax_history_c,
        )

        z_shape_og = z.shape
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z_flat = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z_flat)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.reshape(
            *core_attn_out.shape[:-2],
            core_attn_out.shape[-2] * core_attn_out.shape[-1],
        )
        output, _ = self.out_proj(core_attn_out)
        return output

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_dllm_extend():
            return self._forward_bd_gdn_preview(hidden_states, forward_batch)
        return super().forward(hidden_states, forward_batch)


class CloverSparseMoeBlock(Qwen2MoeSparseMoeBlock):
    """Qwen2 MoE block whose preview routing is limited to a per-block coreset."""

    def __init__(self, *, config: CloverMoeConfig, **kwargs) -> None:
        super().__init__(config=config, **kwargs)
        self.block_coreset_enabled = config.moe_block_coreset_enabled
        self.block_coreset_top_k = config.num_experts_per_tok
        self.block_coreset_top_p = config.moe_block_coreset_top_p
        a2a = get_moe_a2a_backend()
        if self.block_coreset_enabled and (
            a2a.is_megamoe() or a2a.is_deepep() or a2a.is_deepep_v2() or a2a.is_mori()
        ):
            # Those paths route inside the dispatcher and would skip the coreset.
            raise ValueError("Clover's block coreset requires --moe-a2a-backend none")

    @property
    def supports_deferred_finalize(self) -> bool:
        return False

    def _forward_router_experts(
        self,
        hidden_states: torch.Tensor,
        *,
        defer_finalize: bool = False,
        forward_batch: Optional[ForwardBatch] = None,
    ):
        if defer_finalize:
            raise RuntimeError("Clover does not use deferred MoE finalization")
        router_logits, _ = self.gate(hidden_states)
        if (
            self.block_coreset_enabled
            and forward_batch is not None
            and forward_batch.forward_mode.is_dllm_extend()
        ):
            router_logits = self._apply_block_coreset(router_logits, forward_batch)
        topk_output = self.topk(hidden_states, router_logits)
        if self.enable_shared_expert_fusion and TopKOutputChecker.format_is_standard(
            topk_output
        ):
            topk_output = self._append_shared_to_topk_output(topk_output, hidden_states)
        return self.experts(hidden_states, topk_output)

    def _apply_block_coreset(
        self, router_logits: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        num_tokens = router_logits.shape[0]
        extend_lens = forward_batch.extend_seq_lens
        if extend_lens is None:
            return block_coreset(
                router_logits,
                num_tokens // forward_batch.batch_size,
                self.block_coreset_top_k,
                self.block_coreset_top_p,
            )
        block_size = num_tokens // extend_lens.numel()
        token_pos = torch.arange(block_size, device=router_logits.device)
        return block_coreset(
            router_logits,
            block_size,
            self.block_coreset_top_k,
            self.block_coreset_top_p,
            valid=token_pos[None, :] < extend_lens[:, None],
        )


def _clover_moe_block(
    config: CloverMoeConfig,
    layer_id: int,
    quant_config: Optional[QuantizationConfig],
    alt_stream: Optional[torch.cuda.Stream],
    prefix: str,
    is_nextn: bool,
) -> nn.Module:
    disable_fusion = qwen3_5._disable_shared_experts_fusion()
    return CloverSparseMoeBlock(
        layer_id=layer_id,
        config=config,
        quant_config=quant_config,
        alt_stream=alt_stream if (qwen3_5._is_cuda or disable_fusion) else None,
        prefix=prefix,
        is_nextn=is_nextn,
        support_shared_expert_fusion=not disable_fusion,
        # The stage boundary completes this stage's sum.
        reduce_results=False,
    )


def _clover_stage_facts(
    config: CloverMoeConfig,
    layer_id: int,
    *,
    attn_read=qwen3_5.NORM_QUANT_READOUT,
):
    return (
        qwen3_5.declare_attn(read=attn_read),
        qwen3_5.declare_ffn(sparse=True, next_layer_sparse=True),
    )


def _sparse_stages(layer: nn.Module, config, is_nextn: bool, fp8_input) -> None:
    fusions = qwen3_5._layer_fusions(config, is_nextn)
    attn, ffn = layer.stage_facts(
        config,
        layer.layer_id,
        attn_read=qwen3_5.NormQuantReadout(fp8_input=fp8_input),
    )
    layer.attn_boundary, layer.ffn_boundary = qwen3_5.append_stages(
        (attn, layer.input_layernorm, {"fusions": fusions}),
        (ffn, layer.post_attention_layernorm, {"fusions": fusions}),
    )


class CloverLinearDecoderLayer(qwen3_5.Qwen3_5LinearDecoderLayer):
    """Qwen3.5 GDN decoder layer built from Clover's GDN and MoE blocks."""

    stage_facts = staticmethod(_clover_stage_facts)

    # Adapted from Qwen3_5LinearDecoderLayer.__init__ (MoE branch) in qwen3_5.py.
    def __init__(
        self,
        config: CloverMoeConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
        build_stages: bool = True,
    ) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.layer_id = layer_id
        self.linear_attn = CloverGatedDeltaNet(
            config, layer_id, quant_config, alt_stream, prefix
        )
        self.mlp = _clover_moe_block(
            config,
            layer_id,
            quant_config,
            alt_stream,
            add_prefix("mlp", prefix.replace(".linear_attn", "")),
            is_nextn,
        )
        self.input_layernorm = qwen3_5.GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = qwen3_5.GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if build_stages:
            accepts_fp8_input = qwen3_5._linear_accepts_fp8_tuple(
                self.linear_attn.in_proj_qkvz
            )
            _sparse_stages(
                self,
                config,
                is_nextn,
                qwen3_5.Fp8Input.TUPLE_AND_BF16 if accepts_fp8_input else None,
            )


class CloverAttentionDecoderLayer(qwen3_5.Qwen3_5AttentionDecoderLayer):
    """Qwen3.5 full-attention layer with Clover's MoE and a bidirectional preview."""

    stage_facts = staticmethod(_clover_stage_facts)

    # Adapted from Qwen3_5AttentionDecoderLayer.__init__ (MoE branch) in qwen3_5.py.
    def __init__(
        self,
        config: CloverMoeConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
        build_stages: bool = True,
    ) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        parallel = qwen3_5.get_parallel()
        self.attn_tp_rank = parallel.attn_tp_rank
        self.attn_tp_size = parallel.attn_tp_size
        self.refreshes_rope_cos_sin = qwen3_5._refreshes_rope_cos_sin(
            config, layer_id, is_nextn
        )
        dcp_size = 1 if is_nextn else parallel.attn_dcp_size
        kv_parallel_group = qwen3_5.ReplicatedParallelGroup("attn_tp", dcp_size)
        self.kv_tp_rank, self.kv_tp_size = qwen3_5.resolve_linear_parallel_group(
            kv_parallel_group
        )
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % self.attn_tp_size == 0
        self.num_heads = self.total_num_heads // self.attn_tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= self.kv_tp_size:
            assert self.total_num_kv_heads % self.kv_tp_size == 0
        else:
            assert self.kv_tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // self.kv_tp_size)
        self.head_dim = config.head_dim or (self.hidden_size // self.num_heads)
        if is_nextn:
            self.q_heads_factor = 1
        else:
            _, _, self.q_heads_factor = qwen3_5.dcp_q_head_sharding(
                self.attn_tp_rank, self.attn_tp_size
            )
        self.num_q_heads_proj = self.num_heads * self.q_heads_factor
        self.q_size = self.num_q_heads_proj * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.max_position_embeddings = config.max_position_embeddings

        self.rope_theta, rope_scaling = qwen3_5.get_rope_config(config)
        self.partial_rotary_factor = config.partial_rotary_factor
        self.layer_id = layer_id
        if rope_scaling and not ("rope_type" in rope_scaling or "type" in rope_scaling):
            rope_scaling = None

        self.attn_output_gate = config.attn_output_gate
        self.rotary_emb = qwen3_5.get_rope(
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            max_position=qwen3_5._rope_cache_positions(self.max_position_embeddings),
            rope_scaling=rope_scaling,
            base=self.rope_theta,
            partial_rotary_factor=self.partial_rotary_factor,
            is_neox_style=True,
            dtype=torch.get_default_dtype(),
        )
        self.qkv_proj = qwen3_5.QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            parallel_group=qwen3_5.ReplicatedParallelGroup(
                "attn_tp", self.q_heads_factor
            ),
            kv_parallel_group=kv_parallel_group,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = qwen3_5.RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=False,
            parallel_group="attn_tp",
            prefix=add_prefix("o_proj", prefix),
        )
        self.attn = qwen3_5.RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            prefix=f"{prefix}.attn",
            quant_config=quant_config,
        )
        self.attn.dcp_q_heads_factor = self.q_heads_factor
        # The preview attends to the prefix and the whole block, both ways.
        self.attn_preview = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            prefix=f"{prefix}.attn_preview",
            quant_config=quant_config,
            attn_type=AttentionType.DECODER_BIDIRECTIONAL,
        )
        self.attn_preview.dcp_q_heads_factor = self.q_heads_factor

        self.mlp = _clover_moe_block(
            config,
            layer_id,
            quant_config,
            alt_stream,
            add_prefix("mlp", prefix.replace(".self_attn", "")),
            is_nextn,
        )
        self.input_layernorm = qwen3_5.GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = qwen3_5.GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.q_norm = qwen3_5.GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = qwen3_5.GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if build_stages:
            accepts_fp8_input = qwen3_5._linear_accepts_fp8_tuple(self.qkv_proj)
            _sparse_stages(
                self,
                config,
                is_nextn,
                qwen3_5.Fp8Input.TUPLE if accepts_fp8_input else None,
            )
        self.alt_stream = alt_stream

    def _attention_module(self, forward_batch: ForwardBatch) -> RadixAttention:
        if forward_batch.forward_mode.is_dllm_extend():
            return self.attn_preview
        return self.attn


class CloverMoeModel(qwen3_5.Qwen3_5MoeForCausalLM):
    decoder_layer_types = {
        "attention": CloverAttentionDecoderLayer,
        "linear_attention": CloverLinearDecoderLayer,
    }


class CloverMoeModelLM(qwen3_5_text.Qwen3_5MoeForCausalLM):
    body_cls = CloverMoeModel
    packed_modules_mapping = CloverMoeModel.packed_modules_mapping
    supported_lora_modules = CloverMoeModel.supported_lora_modules

    def __init__(
        self,
        config: CloverMoeConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        # The denoiser needs every position's logits in DLLM_EXTEND.
        self.logits_processor = LogitsProcessor(config, return_full_logits=True)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        loaded = super().load_weights(weights)
        # The defaults of these parameters are only placeholders, so a missing
        # side safetensors file must fail here rather than serve wrong previews.
        missing = sorted(
            name
            for name, _ in self.named_parameters()
            if name.endswith(_BD_GDN_PARAM_SUFFIXES) and name not in loaded
        )
        if missing:
            raise ValueError("Missing Clover BD-GDN weights: " + ", ".join(missing))
        return loaded


EntryClass = [CloverMoeModelLM]
