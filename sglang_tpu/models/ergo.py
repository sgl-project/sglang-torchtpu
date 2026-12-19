# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo decoder model on TPU.

The residual stream stays in fp32 across all layers and is rounded to the
compute dtype at projection inputs. Parameter names match the native checkpoint.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.runtime_context import get_parallel, process_model_config

_ROUTE_EPS = 1e-20
_ROPE_MIN_CACHE_POSITIONS = 1 << 17
_SHARED_EXPERT_WEIGHT_SUFFIXES = (".shared_up_proj.weight", ".shared_down_proj.weight")


def _validate_quant_config(quant_config: QuantizationConfig | None) -> None:
    if quant_config is None:
        return
    if (
        isinstance(quant_config, Mxfp4Config)
        and quant_config.is_checkpoint_mxfp4_serialized
    ):
        return
    raise NotImplementedError(
        "Ergo on TPU supports BF16 and serialized MXFP4 checkpoints only; "
        f"got {type(quant_config).__name__}."
    )


class ErgoRMSNorm(nn.Module):
    """RMSNorm computed and returned in fp32."""

    def __init__(self, normalized_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            hidden_states.float(), self.weight.shape, self.weight.float(), self.eps
        )


class ErgoNormScale(nn.Module):
    """Holds a norm weight under the checkpoint's `<name>.scale` key."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(shape, dtype=torch.float32))


class ErgoInterleavedRope(nn.Module):
    """GPT-J (interleaved even/odd) RoPE with fp64 angles and fp32 rotation."""

    def __init__(self, head_dim: int, max_position: int, base: float) -> None:
        super().__init__()
        # Match HF Ergo's float32 inv_freq promoted to float64 for angle products.
        # Compute on CPU so TPU never downcasts fp64 or allocates transient fp64 HBM.
        device = torch.empty(0).device
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, head_dim, 2, device="cpu", dtype=torch.float32)
                / head_dim
            )
        )
        angles = (
            torch.arange(max_position, device="cpu", dtype=torch.float64)[:, None]
            * inv_freq.double()
        )
        self.register_buffer("cos", angles.cos().float().to(device), persistent=False)
        self.register_buffer("sin", angles.sin().float().to(device), persistent=False)
        self.head_dim = head_dim

    def _rotate(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = x.shape[0]
        pairs = x.float().reshape(num_tokens, -1, self.head_dim // 2, 2)
        even, odd = pairs[..., 0], pairs[..., 1]
        rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
        return rotated.reshape(x.shape).to(x.dtype)

    def forward(
        self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self.cos.index_select(0, positions).unsqueeze(1)
        sin = self.sin.index_select(0, positions).unsqueeze(1)
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin)


class ErgoResidual(nn.Module):
    """Learned variance-preserving blend of a branch into the fp32 residual stream."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.register_buffer(
            "branch_coefficient",
            torch.empty(hidden_size, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "residual_coefficient",
            torch.empty(hidden_size, dtype=torch.float32),
            persistent=False,
        )
        self.refresh_coefficients()

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return (
            self.branch_coefficient * branch.float()
            + self.residual_coefficient * residual.float()
        )

    def refresh_coefficients(self) -> None:
        scale = self.scale.data.float()
        branch_coeff = torch.sigmoid(scale)
        # Equivalent to sqrt(1 - sigmoid(s)^2) without cancellation at large s.
        residual_coeff = torch.sqrt(1.0 + branch_coeff) * torch.exp(
            -0.5 * F.softplus(scale)
        )
        self.branch_coefficient.copy_(branch_coeff)
        self.residual_coefficient.copy_(residual_coeff)


class ErgoAttention(nn.Module):
    """QK-normed hybrid attention: 3:1 local SWA (interleaved RoPE) vs global NoPE."""

    def __init__(
        self,
        config: ErgoConfig,
        *,
        layer_id: int,
        rotary_emb: ErgoInterleavedRope | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        is_local = config.layer_types[layer_id] == "sliding_attention"
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            prefix=add_prefix("wqkv", prefix),
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("wo", prefix),
        )
        self.q_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.rotary_emb = rotary_emb if is_local else None
        softmax_scale = config.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            softmax_scale *= config.global_attention_scale
        self.attn = RadixAttention(
            self.wqkv.num_heads,
            config.head_dim,
            softmax_scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=config.sliding_window - 1 if is_local else -1,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        qkv, _ = self.wqkv(hidden_states)
        q_size = self.wqkv.q_proj_shard_size
        kv_size = self.wqkv.kv_proj_shard_size
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q = self.q_norm(q.reshape(-1, self.head_dim)).to(q.dtype).reshape(q.shape)
        k = self.k_norm(k.reshape(-1, self.head_dim)).to(k.dtype).reshape(k.shape)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        attn_out = self.attn(q, k, v, forward_batch)
        output, _ = self.wo(attn_out)
        return output


class ErgoSwiGLUFeedForward(nn.Module):
    """Feed-forward for dense-only checkpoints (`num_experts == 0`)."""

    def __init__(self, config: ErgoConfig, *, prefix: str) -> None:
        super().__init__()
        self.up_gate = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            prefix=add_prefix("up_gate", prefix),
        )
        self.down = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("down", prefix),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        up_gate, _ = self.up_gate(hidden_states)
        up, gate = up_gate.chunk(2, dim=-1)
        output, _ = self.down(up * F.silu(gate))
        return output


class ErgoReluSquaredFeedForward(nn.Module):
    """Non-gated ReLU-squared dense MLP for leading dense blocks."""

    def __init__(self, config: ErgoConfig, *, prefix: str) -> None:
        super().__init__()
        intermediate_size = (
            config.first_dense_intermediate_size
            if config.first_dense_intermediate_size is not None
            else config.intermediate_size
        )
        self.up = ColumnParallelLinear(
            config.hidden_size,
            intermediate_size,
            bias=False,
            prefix=add_prefix("up", prefix),
        )
        self.down = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("down", prefix),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        up, _ = self.up(hidden_states)
        output, _ = self.down(F.relu(up).square())
        return output


class ErgoMoEFeedForward(nn.Module):
    """Sigmoid-routed non-gated ReLU-squared MoE with per-expert output RMSNorm."""

    def __init__(
        self,
        config: ErgoConfig,
        *,
        layer_id: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        _validate_quant_config(quant_config)
        if config.moe_routing_method != "sigmoid_topk":
            raise NotImplementedError(
                "Ergo MoE on TPU supports moe_routing_method='sigmoid_topk' only; "
                f"got {config.moe_routing_method!r}."
            )
        if config.moe_latent_size != 0:
            raise NotImplementedError(
                "Ergo MoE on TPU does not support moe_latent_size != 0; "
                f"got {config.moe_latent_size}."
            )
        parallel = get_parallel()
        if parallel.attn_dp_size > 1:
            raise NotImplementedError(
                "Ergo on TPU does not support DP attention "
                f"(got attn_dp_size={parallel.attn_dp_size})."
            )
        if parallel.attn_cp_size > 1:
            raise NotImplementedError(
                "Ergo on TPU does not support context parallelism "
                f"(got attn_cp_size={parallel.attn_cp_size})."
            )
        if parallel.moe_tp_size != 1 and parallel.moe_ep_size != 1:
            raise ValueError("Ergo MoE supports EP or expert TP, not both")
        if config.num_experts % parallel.moe_ep_size != 0:
            raise ValueError(
                f"num_experts ({config.num_experts}) must be divisible by "
                f"moe_ep_size ({parallel.moe_ep_size})"
            )
        if config.moe_intermediate_size % parallel.moe_tp_size != 0:
            raise ValueError(
                f"moe_intermediate_size ({config.moe_intermediate_size}) must be "
                f"divisible by moe_tp_size ({parallel.moe_tp_size})"
            )
        if parallel.moe_ep_size > 1 and parallel.moe_ep_size != parallel.tp_size:
            raise NotImplementedError(
                "Ergo MoE EP requires moe_ep_size == tp_size "
                f"(got moe_ep_size={parallel.moe_ep_size}, tp_size={parallel.tp_size})"
            )
        if parallel.moe_tp_size > 1 and parallel.moe_tp_size != parallel.tp_size:
            raise NotImplementedError(
                "Ergo MoE expert TP requires moe_tp_size == tp_size "
                f"(got moe_tp_size={parallel.moe_tp_size}, tp_size={parallel.tp_size})"
            )
        self.moe_ep_size = parallel.moe_ep_size
        self.moe_tp_size = parallel.moe_tp_size
        self.moe_tp_rank = parallel.moe_tp_rank
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.rms_norm_eps = config.rms_norm_eps
        self.use_expert_output_norm = config.moe_expert_output_rms_norm
        self.route_scale = (
            1.0
            if config.moe_routed_scaling_factor is None
            else float(config.moe_routed_scaling_factor)
        )
        num_local_experts = self.num_experts // self.moe_ep_size
        self.first_local_expert_id = parallel.moe_ep_rank * num_local_experts
        self.end_local_expert_id = self.first_local_expert_id + num_local_experts

        self.gate_kernel = nn.Parameter(
            torch.empty(self.num_experts, config.hidden_size, dtype=torch.float32)
        )
        self.router_bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=torch.float32)
        )
        self.experts = FusedMoE(
            num_experts=self.num_experts,
            top_k=self.top_k,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_id,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            activation="relu2",
            is_gated=False,
            inplace=False,
            no_combine=True,
        )
        self.expert_output_norm = ErgoNormScale((self.num_experts, config.hidden_size))
        self.shared_up_proj = ColumnParallelLinear(
            config.hidden_size,
            config.shared_intermediate_size,
            bias=False,
            prefix=add_prefix("shared_up_proj", prefix),
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("shared_down_proj", prefix),
        )
        self.shared_expert_output_norm = ErgoNormScale((config.hidden_size,))

    def _route(self, hidden_states: torch.Tensor) -> StandardTopKOutput:
        router_logits = F.linear(hidden_states.float(), self.gate_kernel)
        scores = torch.sigmoid(router_logits)
        _, topk_ids = torch.topk(scores + self.router_bias, self.top_k, dim=-1)
        topk_ids = topk_ids.to(torch.int32)
        # One-hot select avoids TPU's slow serial row gather.
        expert_ids = torch.arange(
            scores.shape[-1], device=scores.device, dtype=torch.int32
        )
        topk_scores = torch.where(
            topk_ids.unsqueeze(-1) == expert_ids, scores.unsqueeze(1), 0.0
        ).sum(dim=-1)
        topk_weights = (
            topk_scores
            / (topk_scores.sum(dim=-1, keepdim=True) + _ROUTE_EPS)
            * self.route_scale
        )
        return StandardTopKOutput(
            topk_weights=topk_weights.to(hidden_states.dtype).float(),
            topk_ids=topk_ids,
            router_logits=router_logits,
        )

    def _combine_slots(
        self,
        slot_outputs: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        # slot_outputs: [T, top_k, H]; non-local slots are 0 under EP and stay 0
        # through per-expert RMSNorm.
        slot_f32 = slot_outputs.float()
        if self.moe_tp_size > 1:
            # Expert TP holds partial outputs per rank; reduce before non-linear norm.
            slot_f32 = tensor_model_parallel_all_reduce(slot_f32)
        if self.use_expert_output_norm:
            inv_rms = torch.rsqrt(
                slot_f32.pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps
            )
            slot_scales = F.embedding(topk_ids, self.expert_output_norm.scale)
            slot_f32 = slot_f32 * inv_rms * slot_scales
        combined = (slot_f32 * topk_weights.unsqueeze(-1)).sum(dim=1)
        if self.moe_ep_size > 1:
            combined = tensor_model_parallel_all_reduce(combined)
        return combined

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        topk_output = self._route(hidden_states)
        slot_outputs = self.experts(hidden_states, topk_output)
        routed = self._combine_slots(
            slot_outputs, topk_output.topk_ids, topk_output.topk_weights
        )
        shared, _ = self.shared_up_proj(hidden_states)
        shared, _ = self.shared_down_proj(F.relu(shared).square())
        shared_normed = F.rms_norm(
            shared.float(),
            self.shared_expert_output_norm.scale.shape,
            self.shared_expert_output_norm.scale.float(),
            self.rms_norm_eps,
        )
        return (routed + shared_normed).to(hidden_states.dtype)


def _make_feed_forward(
    config: ErgoConfig,
    *,
    layer_id: int,
    quant_config: QuantizationConfig | None,
    prefix: str,
) -> nn.Module:
    if not config.num_experts:
        return ErgoSwiGLUFeedForward(config, prefix=prefix)
    if layer_id < config.num_dense_blocks:
        return ErgoReluSquaredFeedForward(config, prefix=prefix)
    return ErgoMoEFeedForward(
        config, layer_id=layer_id, quant_config=quant_config, prefix=prefix
    )


def _resolve_rope_max_position(config: ErgoConfig) -> int:
    try:
        context_len = process_model_config().context_len
    except (AssertionError, AttributeError, RuntimeError):
        return config.max_position_embeddings
    return min(
        config.max_position_embeddings,
        max(_ROPE_MIN_CACHE_POSITIONS, context_len),
    )


class ErgoBlock(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        *,
        layer_id: int,
        rotary_emb: ErgoInterleavedRope | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.compute_dtype = torch.get_default_dtype()
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        self.attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.attention = ErgoAttention(
            config,
            layer_id=layer_id,
            rotary_emb=rotary_emb,
            prefix=add_prefix("attention", prefix),
        )
        self.post_attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.feed_forward = _make_feed_forward(
            config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("feed_forward", prefix),
        )
        self.post_ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_ffn_residual = ErgoResidual(hidden_size)

    def forward(
        self,
        residual_stream: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        attn_in = self.attention_norm(residual_stream).to(self.compute_dtype)
        attn_out = self.attention(
            attn_in, positions=positions, forward_batch=forward_batch
        )
        attn_normed = self.post_attention_norm(attn_out)
        residual_stream = self.post_attention_residual(attn_normed, residual_stream)

        ffn_in = self.ffn_norm(residual_stream).to(self.compute_dtype)
        ffn_out = self.feed_forward(ffn_in)
        ffn_normed = self.post_ffn_norm(ffn_out)
        return self.post_ffn_residual(ffn_normed, residual_stream)


class ErgoModel(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.compute_dtype = torch.get_default_dtype()
        parallel = get_parallel()
        if parallel.attn_dp_size > 1:
            raise NotImplementedError(
                "Ergo on TPU does not support DP attention "
                f"(got attn_dp_size={parallel.attn_dp_size})."
            )
        if parallel.attn_cp_size > 1:
            raise NotImplementedError(
                "Ergo on TPU does not support context parallelism "
                f"(got attn_cp_size={parallel.attn_cp_size})."
            )
        self.pp_group = parallel.pp_group
        self.tok_embeddings = (
            VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                params_dtype=torch.float32,
                prefix=add_prefix("tok_embeddings", prefix),
            )
            if self.pp_group.is_first_rank
            else PPMissingLayer()
        )
        # Share one fp32 interleaved RoPE table across all local SWA layers.
        self.rotary_emb = (
            ErgoInterleavedRope(
                config.head_dim,
                max_position=_resolve_rope_max_position(config),
                base=config.rope_theta,
            )
            if "sliding_attention" in config.layer_types
            else None
        )
        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: ErgoBlock(
                config,
                layer_id=idx,
                rotary_emb=self.rotary_emb,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=add_prefix("layers", prefix),
        )
        self.norm = (
            ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ) -> torch.Tensor | PPProxyTensors:
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                input_embeds = self.tok_embeddings(input_ids)
            residual_stream = input_embeds.float()
        else:
            assert pp_proxy_tensors is not None
            residual_stream = (
                pp_proxy_tensors.tensors["hidden_states"].float()
                + pp_proxy_tensors.tensors["residual"].float()
            )
        for layer_idx in range(self.start_layer, self.end_layer):
            residual_stream = self.layers[layer_idx](
                residual_stream, positions, forward_batch
            )
        if not self.pp_group.is_last_rank:
            return PPProxyTensors(
                {
                    "hidden_states": residual_stream,
                    "residual": torch.zeros_like(residual_stream),
                }
            )
        return self.norm(residual_stream).to(self.compute_dtype)


class ErgoForCausalLM(nn.Module):
    # FP32 residual stream across pipeline stages.
    pp_transfer_dtype = torch.float32

    def __init__(
        self,
        config: ErgoConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        _validate_quant_config(quant_config)
        if config.tie_word_embeddings:
            raise NotImplementedError(
                "Ergo on TPU does not support tie_word_embeddings=True"
            )
        self.config = config
        self.pp_group = get_parallel().pp_group
        self.model = ErgoModel(config, quant_config=quant_config, prefix=prefix)
        self.output = (
            ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=None,
                prefix=add_prefix("output", prefix),
            )
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )
        self.logits_processor = LogitsProcessor(config)
        self.logits_processor.use_fp32_lm_head = True

    @property
    def start_layer(self) -> int:
        return self.model.start_layer

    @property
    def end_layer(self) -> int:
        return self.model.end_layer

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ) -> LogitsProcessorOutput | PPProxyTensors:
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if not self.pp_group.is_last_rank:
            return hidden_states
        return self.logits_processor(
            input_ids, hidden_states, self.output, forward_batch
        )

    def post_load_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.tok_embeddings

    @property
    def lm_head(self) -> nn.Module:
        return self.output

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.tok_embeddings.weight, self.output.weight

    def get_attention_sliding_window_size(self) -> int:
        return self.config.sliding_window - 1

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        expected_names = _checkpoint_weight_names(self)
        loaded_names: set[str] = set()
        for checkpoint_name, weight in weights:
            name = (
                checkpoint_name
                if checkpoint_name.startswith("output.")
                else f"model.{checkpoint_name}"
            )
            if name not in expected_names:
                if _belongs_to_other_pp_stage(self, name):
                    continue
                raise ValueError(
                    f"Unexpected Ergo checkpoint weight: {checkpoint_name}"
                )
            module_name, _, leaf_name = name.rpartition(".")
            module = self.get_submodule(module_name)
            if isinstance(module, ErgoMoEFeedForward) and leaf_name in (
                _expert_stack_params(module)
            ):
                _load_experts(module, leaf_name=leaf_name, experts=weight)
            else:
                _load_checkpoint_weight(module, leaf_name=leaf_name, weight=weight)
            loaded_names.add(name)
        self.post_load_weights()
        return loaded_names


def _belongs_to_other_pp_stage(model: ErgoForCausalLM, name: str) -> bool:
    if name == "model.tok_embeddings.weight":
        return not model.pp_group.is_first_rank
    if name in ("model.norm.weight", "output.weight"):
        return not model.pp_group.is_last_rank
    match = re.match(r"model\.layers\.(\d+)\.", name)
    if match is None:
        return False
    layer_idx = int(match.group(1))
    return 0 <= layer_idx < model.config.num_hidden_layers and not (
        model.start_layer <= layer_idx < model.end_layer
    )


def _checkpoint_weight_names(model: nn.Module) -> set[str]:
    names = set()
    for name, _ in model.named_parameters():
        if ".experts." in name:
            continue
        if name.endswith(_SHARED_EXPERT_WEIGHT_SUFFIXES):
            name = name.removesuffix(".weight")
        names.add(name)
    for name, module in model.named_modules():
        if isinstance(module, ErgoMoEFeedForward):
            names |= {f"{name}.{leaf}" for leaf in _expert_stack_params(module)}
    return names


def _expert_stack_params(module: ErgoMoEFeedForward) -> dict[str, nn.Parameter]:
    experts = module.experts
    params = {"up_proj": experts.w13_weight, "down_proj": experts.w2_weight}
    if experts.w13_weight.dtype == torch.uint8:
        params["up_proj_scale"] = experts.w13_weight_scale
        params["down_proj_scale"] = experts.w2_weight_scale
    return params


def _load_checkpoint_weight(
    module: nn.Module, *, leaf_name: str, weight: torch.Tensor
) -> None:
    if isinstance(module, QKVParallelLinear):
        num_q_rows = module.total_num_heads * module.head_size
        num_kv_rows = module.total_num_kv_heads * module.head_size
        q, k, v = weight.split([num_q_rows, num_kv_rows, num_kv_rows], dim=0)
        for shard_id, shard in (("q", q), ("k", k), ("v", v)):
            module.weight_loader(module.weight, shard, shard_id)
    elif isinstance(module, MergedColumnParallelLinear):
        for shard_id, shard in enumerate(weight.chunk(2, dim=0)):
            module.weight_loader(module.weight, shard, shard_id)
    elif isinstance(
        module,
        (ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding),
    ):
        module.weight_loader(module.weight, weight)
    elif leaf_name in ("shared_up_proj", "shared_down_proj"):
        # Native checkpoint stores shared projections as [in, out].
        linear = getattr(module, leaf_name)
        linear.weight_loader(linear.weight, weight.t().contiguous())
    elif leaf_name == "gate_kernel":
        # Native checkpoint stores gate_kernel as [hidden, num_experts].
        module.gate_kernel.data.copy_(weight.t())
    else:
        param = getattr(module, leaf_name)
        if param.shape != weight.shape:
            raise ValueError(
                f"Ergo weight {leaf_name} has shape {tuple(weight.shape)}, "
                f"expected {tuple(param.shape)}"
            )
        param.data.copy_(weight)


def _load_experts(
    module: ErgoMoEFeedForward,
    *,
    leaf_name: str,
    experts: torch.Tensor,
) -> None:
    param = _expert_stack_params(module)[leaf_name]
    local_experts = experts[module.first_local_expert_id : module.end_local_expert_id]
    # Native BF16 expert stacks are [E, in, out]; serialized MXFP4 uint8 weights
    # and UE8M0 scales already store [E, out, in].
    if param.dtype != torch.uint8:
        local_experts = local_experts.transpose(1, 2)
    if module.moe_tp_size > 1:
        shard_dim = 1 if leaf_name.startswith("up_proj") else 2
        if local_experts.shape[shard_dim] % module.moe_tp_size != 0:
            raise ValueError(
                f"Ergo expert {leaf_name} dim {shard_dim} "
                f"({local_experts.shape[shard_dim]}) is not divisible by "
                f"moe_tp_size ({module.moe_tp_size})"
            )
        shard_size = local_experts.shape[shard_dim] // module.moe_tp_size
        start = module.moe_tp_rank * shard_size
        local_experts = local_experts.narrow(shard_dim, start, shard_size)
    param.data.copy_(local_experts)


EntryClass = ErgoForCausalLM
