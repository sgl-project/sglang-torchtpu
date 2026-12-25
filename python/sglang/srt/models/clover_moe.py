# SPDX-License-Identifier: Apache-2.0
"""Inference-only Clover hybrid-attention MoE model (CloverMoeModelLM)."""

from typing import Iterable, Optional, Set, Tuple

import torch
from torch import nn

from sglang.srt.configs.clover_moe import CloverMoeConfig
from sglang.srt.layers.attention.mamba.mamba import mamba_v2_sharded_weight_loader
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.model_loader.weight_utils import sharded_weight_loader
from sglang.srt.models import qwen3_5, qwen3_5_text
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock

# Parameters that exist only in Clover's side safetensors files.
_BD_GDN_PARAM_SUFFIXES = (
    "conv_right_weight",
    "bd_softmax_logit_scale",
    "bd_softmax_history_bias",
    "bd_softmax_history_c",
)


class CloverGatedDeltaNet(qwen3_5.Qwen3_5GatedDeltaNet):
    """Clover GDN layer with BD-GDN preview parameters."""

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


def _clover_moe_block(
    config: CloverMoeConfig,
    layer_id: int,
    quant_config: Optional[QuantizationConfig],
    alt_stream: Optional[torch.cuda.Stream],
    prefix: str,
    is_nextn: bool,
) -> nn.Module:
    disable_fusion = qwen3_5._disable_shared_experts_fusion()
    return Qwen2MoeSparseMoeBlock(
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
    """Qwen3.5 full-attention decoder layer built with Clover's MoE block."""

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


class CloverMoeModel(qwen3_5.Qwen3_5MoeForCausalLM):
    decoder_layer_types = {
        "attention": CloverAttentionDecoderLayer,
        "linear_attention": CloverLinearDecoderLayer,
    }


class CloverMoeModelLM(qwen3_5_text.Qwen3_5MoeForCausalLM):
    body_cls = CloverMoeModel
    packed_modules_mapping = CloverMoeModel.packed_modules_mapping
    supported_lora_modules = CloverMoeModel.supported_lora_modules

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
