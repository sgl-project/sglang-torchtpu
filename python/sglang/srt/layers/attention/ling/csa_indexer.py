"""Ling compressed sparse attention indexer and its checkpoint parameters."""

import torch

from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.configs.ling import LingSparseConfig
from sglang.srt.layers.attention.ling.indexer_policy import prepare_csa_inputs
from sglang.srt.layers.attention.ling.rotary import csa_inv_freq, csa_positions
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_context import get_attn_backend


class LingCSAIndexer(BaseFusedOp):
    """Own the replicated weights; the attention backend owns cache updates and top-k."""

    is_ling_csa = True

    def __init__(
        self,
        hidden_size: int,
        index_n_heads: int,
        index_head_dim: int,
        rope_head_dim: int,
        index_topk: int,
        q_lora_rank: int | None,
        max_position_embeddings: int,
        rope_theta: float,
        layer_id: int,
        scale_fmt: str | None,
        ling_sparse_config: LingSparseConfig,
        block_size: int = 128,
        rope_scaling=None,
        prefix: str = "",
        quant_config=None,
    ):
        super().__init__()
        self.ling_sparse_config = csa = ling_sparse_config
        if csa is None or csa.compress_ratio != 4:
            raise ValueError("LingCSAIndexer requires index_compress_ratio=4")
        if (index_head_dim, index_n_heads, rope_head_dim, index_topk) != (
            csa.index_head_dim,
            csa.index_n_heads,
            csa.rotary_dim,
            csa.token_budget,
        ):
            raise ValueError("Ling CSA dimensions disagree with resolved configuration")
        if block_size != 128 or csa.index_quant_group_size != block_size:
            raise ValueError("Ling CSA requires one FP8 scale per 128 channels")
        if not csa.weighted_pooling or csa.k_norm_type != "layernorm":
            raise ValueError("Ling CSA requires weighted pooling followed by LayerNorm")
        if (
            not csa.rope_interleave
            or csa.rope_type != "video_rope"
            or csa.mrope_section != (8, 12, 12)
            or (rope_scaling or {}).get("factor", 1) != 1
        ):
            raise ValueError(
                "Ling CSA requires unscaled interleaved [8,12,12] VideoRoPE"
            )

        self.hidden_size = hidden_size
        self.n_heads = index_n_heads
        self.head_dim = index_head_dim
        self.rope_head_dim = rope_head_dim
        self.index_topk = self.token_budget = csa.token_budget
        self.block_budget = csa.block_budget
        self.index_width = csa.index_width
        self.compress_ratio = csa.compress_ratio
        self.weighted_pooling = csa.weighted_pooling
        self.q_lora_rank = q_lora_rank or hidden_size
        self.layer_id = layer_id
        self.block_size = block_size
        self.scale_fmt = scale_fmt
        self.softmax_scale = index_head_dim**-0.5
        self.k_norm_eps = csa.k_norm_eps

        def projection(name, inputs, outputs, quant=None):
            return ReplicatedLinear(
                inputs,
                outputs,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=quant,
                prefix=add_prefix(name, prefix),
            )

        self.wq_b = projection(
            "wq_b", self.q_lora_rank, self.n_heads * self.head_dim, quant_config
        )
        self.wk = projection("wk", hidden_size, self.head_dim, quant_config)
        self.weights_proj = projection("weights_proj", hidden_size, self.n_heads)
        self.wk_gate = projection("wk_gate", hidden_size, self.head_dim)
        self.wk_gate_ape = torch.nn.Parameter(
            torch.empty(self.compress_ratio, self.head_dim, dtype=torch.float32)
        )
        self.k_norm = torch.nn.LayerNorm(
            self.head_dim, eps=self.k_norm_eps, dtype=torch.float32
        )
        # Compute phases only for current queries and completed block anchors.
        self.register_buffer(
            "inv_freq",
            csa_inv_freq(rope_head_dim, rope_theta, self.wk_gate_ape.device),
            persistent=False,
        )

    def forward_native(
        self, x, q_lora, positions, forward_batch, layer_id, return_indices=True
    ) -> torch.Tensor | None:
        x, _ = prepare_csa_inputs(x)
        q_lora, _ = prepare_csa_inputs(q_lora)
        positions = csa_positions(positions, x.shape[0])
        if x.shape[0] == 0:
            if not return_indices:
                return None
            return x.new_empty((0, self.index_width), dtype=torch.int32)

        # The index cache must advance even when the caller discards the rows.
        indices = get_attn_backend().forward_indexer(
            self,
            x=x,
            q_lora=q_lora,
            positions=positions,
            forward_batch=forward_batch,
            layer_id=layer_id,
        )
        return indices if return_indices else None

    # BaseFusedOp selects the native path during outer torch.compile. The
    # attention backend handles both eager and compiled dispatch.
    forward_tpu = forward_native
