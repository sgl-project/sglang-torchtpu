# SPDX-License-Identifier: Apache-2.0
"""Clover hybrid-attention MoE configuration."""

from copy import deepcopy
from typing import Any

from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig
from sglang.srt.configs.qwen3_next import HybridLayerType


class CloverMoeConfig(Qwen3_5MoeTextConfig):
    model_type = "clover_moe"
    base_config_key = ""
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        attn_output_gate: bool = True,
        block_size: int = 32,
        bos_token_id: int | None = 248044,
        dtype: str | None = "bfloat16",
        eos_token_id: int | list[int] | None = 248044,
        full_attention_interval: int = 4,
        head_dim: int = 256,
        hidden_act: str = "silu",
        hidden_size: int = 2048,
        initializer_range: float = 0.02,
        linear_conv_kernel_dim: int = 4,
        linear_key_head_dim: int = 128,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 32,
        linear_value_head_dim: int = 128,
        mamba_ssm_dtype: str = "float32",
        mask_token_id: int = 151669,
        max_position_embeddings: int = 131072,
        moe_block_coreset_enabled: bool = True,
        moe_block_coreset_top_p: float = 0.9,
        moe_intermediate_size: int = 512,
        num_attention_heads: int = 16,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        num_hidden_layers: int = 40,
        num_key_value_heads: int = 2,
        output_router_logits: bool = False,
        pad_token_id: int | None = None,
        partial_rotary_factor: float = 0.25,
        rms_norm_eps: float = 1e-06,
        rope_parameters: dict[str, Any] | None = None,
        shared_expert_intermediate_size: int = 512,
        tie_word_embeddings: bool = False,
        use_cache: bool = True,
        vocab_size: int = 248320,
        num_shared_experts: int = 1,
        attention_backend: str = "sdpa",
        denoising_config: dict[str, Any] | None = None,
        layer_types: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        if rope_parameters is None:
            rope_parameters = {
                "partial_rotary_factor": partial_rotary_factor,
                "rope_theta": 10000000,
                "rope_type": "default",
            }
        else:
            rope_parameters = deepcopy(rope_parameters)

        rope_theta = rope_parameters.get(
            "rope_theta", kwargs.pop("rope_theta", 10000000)
        )
        partial_rotary_factor = rope_parameters.get(
            "partial_rotary_factor", partial_rotary_factor
        )
        effective_shared_inter = (
            0 if num_shared_experts == 0 else shared_expert_intermediate_size
        )

        if "torch_dtype" not in kwargs and dtype is not None:
            kwargs["dtype"] = dtype

        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            hidden_act=hidden_act,
            max_position_embeddings=max_position_embeddings,
            initializer_range=initializer_range,
            rms_norm_eps=rms_norm_eps,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            rope_theta=rope_theta,
            rope_parameters=rope_parameters,
            partial_rotary_factor=partial_rotary_factor,
            attention_bias=attention_bias,
            attention_dropout=attention_dropout,
            head_dim=head_dim,
            linear_conv_kernel_dim=linear_conv_kernel_dim,
            linear_key_head_dim=linear_key_head_dim,
            linear_value_head_dim=linear_value_head_dim,
            linear_num_key_heads=linear_num_key_heads,
            linear_num_value_heads=linear_num_value_heads,
            moe_intermediate_size=moe_intermediate_size,
            shared_expert_intermediate_size=effective_shared_inter,
            num_experts_per_tok=num_experts_per_tok,
            num_experts=num_experts,
            output_router_logits=output_router_logits,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )

        self.attn_output_gate = attn_output_gate
        self.block_size = block_size
        self.full_attention_interval = full_attention_interval
        self.mamba_ssm_dtype = mamba_ssm_dtype
        self.mask_token_id = mask_token_id
        self.moe_block_coreset_enabled = moe_block_coreset_enabled
        self.moe_block_coreset_top_p = moe_block_coreset_top_p
        self.num_shared_experts = num_shared_experts
        self.attention_backend = attention_backend
        self.denoising_config = {
            "algorithm": "low_confidence",
            "threshold": 0.95,
            **(deepcopy(denoising_config) if denoising_config is not None else {}),
        }
        self.denoising_config.pop("max_denoising_steps", None)

        if layer_types is None:
            self.layer_types = [
                "full_attention"
                if (i + 1) % full_attention_interval == 0
                else "linear_attention"
                for i in range(num_hidden_layers)
            ]
        else:
            self.layer_types = list(layer_types)

        self.linear_num_key_heads_cpu = self.linear_num_key_heads
        self.linear_num_value_heads_cpu = self.linear_num_value_heads
        self._validate()

    def _validate(self) -> None:
        # The fixed-architecture checks of HF's CloverMoeConfig that serving relies on.
        if len(self.layer_types) != self.num_hidden_layers or not set(
            self.layer_types
        ) <= {"full_attention", "linear_attention"}:
            raise ValueError(
                "layer_types must list full_attention or linear_attention per layer"
            )
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if not 0 <= self.mask_token_id < self.vocab_size:
            raise ValueError("mask_token_id is outside the vocabulary")
        if not 0 < self.moe_block_coreset_top_p <= 1:
            raise ValueError("moe_block_coreset_top_p must be in (0, 1]")
        if self.num_shared_experts not in (0, 1):
            raise ValueError("Clover supports zero or one shared expert per layer")
        if self.hidden_act != "silu" or self.attn_output_gate is not True:
            raise ValueError("Clover requires SiLU and gated full attention")
        if self.mamba_ssm_dtype != "float32":
            raise ValueError("Clover keeps the clean recurrent state in float32")
        if self.denoising_config["algorithm"] != "low_confidence":
            raise ValueError("Clover supports only low_confidence denoising")

    @property
    def layers_block_type(self) -> list[str]:
        return [
            HybridLayerType.full_attention.value
            if layer_type == "full_attention"
            else HybridLayerType.linear_attention.value
            for layer_type in self.layer_types
        ]
