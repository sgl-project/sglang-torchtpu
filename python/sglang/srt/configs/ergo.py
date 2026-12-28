# SPDX-License-Identifier: Apache-2.0
"""Configuration for Amazon Ergo models."""

from transformers import PretrainedConfig


class ErgoConfig(PretrainedConfig):
    model_type = "ergo"

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 8192,
        num_hidden_layers: int = 64,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        max_position_embeddings: int = 1048576,
        global_attention_every_n_layers: int = 4,
        local_attention_window: int = 512,
        global_attention_scale: float | None = None,
        rope_theta: float = 1000000.0,
        rms_norm_eps: float = 1e-12,
        num_dense_blocks: int = 1,
        first_dense_intermediate_size: int | None = 32768,
        intermediate_size: int = 4096,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        moe_intermediate_size: int | None = 4096,
        shared_intermediate_size: int | None = 8192,
        moe_routing_method: str = "sigmoid_topk",
        moe_load_balance_strategy: str = "deepseek",
        moe_routed_scaling_factor: float | None = 2.8284271247461903,
        moe_expert_output_rms_norm: bool = True,
        moe_latent_size: int = 0,
        model_flavor: str = "55b",
        sliding_window: int | None = None,
        layer_types: list[str] | None = None,
        tie_word_embeddings: bool = False,
        bos_token_id: int = 2,
        eos_token_id: int = 1,
        pad_token_id: int = 0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.local_attention_window = local_attention_window
        self.global_attention_scale = global_attention_scale
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.num_dense_blocks = num_dense_blocks
        self.first_dense_intermediate_size = first_dense_intermediate_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.moe_routing_method = moe_routing_method
        self.moe_load_balance_strategy = moe_load_balance_strategy
        self.moe_routed_scaling_factor = moe_routed_scaling_factor
        self.moe_expert_output_rms_norm = moe_expert_output_rms_norm
        self.moe_latent_size = moe_latent_size
        self.model_flavor = model_flavor
        self.sliding_window = (
            sliding_window if sliding_window is not None else local_attention_window
        )
        if layer_types is None:
            if global_attention_every_n_layers > 0:
                layer_types = [
                    (
                        "full_attention"
                        if (i + 1) % global_attention_every_n_layers == 0
                        else "sliding_attention"
                    )
                    for i in range(num_hidden_layers)
                ]
            else:
                layer_types = ["sliding_attention"] * num_hidden_layers
        self.layer_types = layer_types
        if len(self.layer_types) != num_hidden_layers:
            raise ValueError("layer_types must have num_hidden_layers entries")
        if set(self.layer_types) - {"sliding_attention", "full_attention"}:
            raise ValueError("Unsupported Ergo attention layer_types")
        if num_experts > 0:
            if moe_intermediate_size is None or moe_intermediate_size <= 0:
                raise ValueError(
                    "moe_intermediate_size must be a positive int when num_experts > 0"
                )
            if shared_intermediate_size is None or shared_intermediate_size <= 0:
                raise ValueError(
                    "shared_intermediate_size must be a positive int when num_experts > 0"
                )
        if "torch_dtype" not in kwargs:
            kwargs.setdefault("dtype", "bfloat16")
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
