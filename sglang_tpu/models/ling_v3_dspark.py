# SPDX-License-Identifier: Apache-2.0
"""Ling-3.3's DSpark draft: gated MLA and MoE layers over the target's features.

Core's DSparkDraftModel supplies the feature projection, the Markov head and the
target's shared embedding and lm_head. The layers differ from its dense ones: MLA
with a per-head output gate, served as MHA over the expanded latent
(sglang_tpu.models.dflash_mla), and Ling's MoE. The draft attends to the last
swa_window_size tokens and to its whole block.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch
from torch import nn

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.rotary_embedding.bailing_mrope import (
    TableFreeBailingMRotaryEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.bailing_moe_v3 import BailingMoE
from sglang.srt.models.dflash import DFlashAttention
from sglang.srt.models.dspark import DSparkDraftModel
from sglang.srt.runtime_context import get_parallel
from sglang_tpu.models.dflash_mla import DFlashMLAAttention

WEIGHT_PREFIX = "dspark."
# Checkpoint module names -> this module's.
_RENAMED = (
    ("final_layernorm.", "norm."),
    ("target_proj.", "fc."),
    ("target_norm.", "hidden_norm."),
)


class LingDSparkAttention(DFlashMLAAttention):
    """MLA whose output each head scales by sigmoid(g_proj(x)) before o_proj."""

    def __init__(self, config, layer_id: int) -> None:
        super().__init__(config, layer_id)
        if config.gated_attention_proj_granularity_type != "head_wise":
            raise ValueError("Ling DSpark drafts gate their attention per head.")
        # The whole block attends to the same context: the window's tokens before
        # the block's first row (sglang_tpu.attention_pallas_rpa_base reads this).
        self.attn.sliding_window_from_block = True
        self.g_proj = ColumnParallelLinear(
            int(config.hidden_size),
            int(config.num_attention_heads),
            bias=False,
            prefix="g_proj",
        )

    def _build_rotary(self, config) -> tuple[nn.Module, float]:
        rope = config.rope_parameters
        rotary_emb = TableFreeBailingMRotaryEmbedding(
            self.qk_rope_head_dim,
            rope["rope_theta"],
            rope["mrope_section"],
            is_neox_style=not config.rope_interleave,
        )
        return rotary_emb, self.head_dim**-0.5

    def _gate_output(
        self, attn_output: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        gate, _ = self.g_proj(hidden_states)
        gate = torch.sigmoid(gate.float()).to(attn_output.dtype)
        heads = attn_output.view(-1, self.num_heads, self.v_head_dim)
        return (heads * gate.unsqueeze(-1)).flatten(1)


class LingDSparkDecoderLayer(nn.Module):
    """DFlashDecoderLayer's pre-norm residual flow around Ling's attention and MoE."""

    attention_cls = DFlashAttention

    def __init__(
        self,
        config,
        layer_id: int,
        attention_cls: type[nn.Module],
        attention_conv: Optional[nn.Module] = None,
        mlp_conv: Optional[nn.Module] = None,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        del attention_cls
        if attention_conv is not None or mlp_conv is not None:
            raise ValueError("Ling DSpark drafts have no grouped convolutions.")
        if quant_config is not None:
            raise ValueError("Ling DSpark drafts are unquantized.")
        hidden_size, eps = int(config.hidden_size), float(config.rms_norm_eps)
        self.input_layernorm = RMSNorm(hidden_size, eps=eps)
        self.self_attn = LingDSparkAttention(config, layer_id)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=eps)
        self.mlp = BailingMoE(
            config, layer_id=layer_id, prefix=prefix or f"layers.{layer_id}"
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
        input_conv: None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, None]:
        del input_conv
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        # Each rank holds its experts' part and its slice of the shared expert.
        hidden_states = get_parallel().tp_group.all_reduce(
            self.mlp(hidden_states, forward_batch)
        )
        return hidden_states, residual, None


class LingV3ForCausalLMDSparkMLA(DSparkDraftModel):
    decoder_layer_cls = LingDSparkDecoderLayer
    supports_fused_context_kv = False
    # No layer depends on the block width, so a block of 4 runs the block-5 draft.
    supports_shorter_block = True
    # Prompt rows rope the target's (t, h, w) positions.
    is_mrope_enabled = True

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        """Load every piece of every parameter from the "dspark." names once, or raise.

        A fused parameter takes several checkpoint tensors, so coverage is counted
        per (parameter, expert id, shard id): a parameter-level check would accept
        a gate_up_proj whose up half was never written.
        """
        params = dict(self.named_parameters())
        num_experts = int(self.config.num_experts)
        # Checkpoint suffix -> (parameter suffix, expert id, shard id).
        experts = {
            source: (target, expert_id, shard_id)
            for target, source, expert_id, shard_id in (
                FusedMoE.make_expert_params_mapping(
                    ckpt_gate_proj_name="gate_proj",
                    ckpt_down_proj_name="down_proj",
                    ckpt_up_proj_name="up_proj",
                    num_experts=num_experts,
                )
            )
        }
        missing = set()
        for name in params:
            prefix, is_expert, suffix = name.partition("experts.")
            if is_expert and prefix.endswith(".mlp."):
                missing |= {
                    (name, expert_id, shard_id)
                    for target, expert_id, shard_id in experts.values()
                    if (is_expert + suffix).startswith(target)
                }
            elif ".gate_up_proj." in name:
                missing |= {(name, None, 0), (name, None, 1)}
            else:
                missing.add((name, None, None))
        unexpected = []
        for checkpoint_name, value in weights:
            if not checkpoint_name.startswith(WEIGHT_PREFIX):
                continue
            name = checkpoint_name.removeprefix(WEIGHT_PREFIX)
            if name.startswith("confidence_head.") and self.confidence_head is None:
                continue
            for source, target in _RENAMED:
                if name.startswith(source):
                    name = target + name.removeprefix(source)
            name = name.replace(".attention.dense.", ".attention.o_proj.")
            name = name.replace(".attention.", ".self_attn.")
            args, kwargs = (), {}
            expert_id = shard_id = None
            if ".mlp.experts." in name:
                # "layers.0.mlp.experts.7.gate_proj.weight": keyed by "experts.7.gate_proj."
                prefix, _, tail = name.partition("experts.")
                target, expert_id, shard_id = experts.get(
                    "experts." + tail.rpartition(".")[0] + ".", (tail, None, None)
                )
                name = prefix + target + tail.rpartition(".")[2]
                args = (name,)
                kwargs = dict(shard_id=shard_id, expert_id=expert_id)
            else:
                for shard, source in enumerate((".gate_proj.", ".up_proj.")):
                    if source in name:
                        name = name.replace(source, ".gate_up_proj.")
                        shard_id = shard
                        args = (shard,)
            piece = (name, expert_id, shard_id)
            # Unknown, or a second copy of a piece that is already loaded.
            if piece not in missing:
                unexpected.append(checkpoint_name)
                continue
            missing.remove(piece)
            param = params[name]
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, value, *args, **kwargs)
        if unexpected or missing:
            raise ValueError(
                f"Ling DSpark checkpoint mismatch: unexpected={unexpected[:20]}, "
                f"missing={sorted(missing, key=str)[:20]}."
            )
        return set(params)


EntryClass = LingV3ForCausalLMDSparkMLA
