# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 post-load TPU bindings run from TpuSRTPlatform.process_model_after_loading.

Keeps TPU-specific attribute bindings and compile-time cached_property warming
out of core python/sglang/srt/models/kimi_k3.py:

- KDA: binds the conv and gate weights before packing, and protects the packed
  copy against online weight updates. For a full-rank gate, ``attn.fused_qkvg``
  lets ``forward_qkvbfg_fused`` pass the full ``[q, k, v, g]`` projection without
  copying a split view at the TPU KDA op boundary.
- MLA attention: binds ``attn_mha.kv_b_proj = kv_b_proj`` before torch.compile so
  ``forward_prepare`` does not mutate module attributes inside a Dynamo trace.
- MoE layers: resolves the cached properties read on the TPU forward path before
  compilation; first-evaluating a cached_property inside a trace invalidates its
  guard on the next call and causes a serving recompile.
"""

from __future__ import annotations

from torch import nn

_TPU_MOE_CACHED_PROPERTIES = (
    "_eligible_for_fused_front",
    "_ep_front_eligible",
    "_routed_needs_reduce",
)


def bind_tpu_post_load(model: nn.Module) -> None:
    """Bind TPU-only Kimi-K3 layer attributes and warm TPU cached properties."""
    from sglang.srt.layers.utils import PPMissingLayer
    from sglang.srt.models.kimi_k3 import (
        KimiK3DeltaAttention,
        KimiK3MLAAttention,
        KimiK3MoE,
    )

    for layer in model.model.layers:
        if isinstance(layer, PPMissingLayer):
            continue
        self_attn = layer.self_attn
        if isinstance(self_attn, KimiK3DeltaAttention):
            # Bind the [dim, 1, K] parameter itself. A view would be materialized
            # on every forward. The kernel needs a separate flat A_log.
            attn = self_attn.attn
            attn.conv_weights = self_attn.qkv_conv1d.weight
            attn.bias = self_attn.qkv_conv1d.bias
            attn.A_log = nn.Parameter(
                self_attn.A_log.detach().reshape(-1).clone(), requires_grad=False
            )
            attn.dt_bias = self_attn.dt_bias
            if self_attn.use_full_rank_gate:
                attn.fused_qkvg = True
        elif isinstance(self_attn, KimiK3MLAAttention):
            if not getattr(self_attn, "_kimi_split_gguf_kv_b", False):
                # Bind before compilation: forward_prepare's lazy bind is a
                # module setattr, which Dynamo cannot trace.
                self_attn.attn_mha.kv_b_proj = self_attn.kv_b_proj
        if isinstance(layer.mlp, KimiK3MoE):
            for name in _TPU_MOE_CACHED_PROPERTIES:
                getattr(layer.mlp, name)

    # Direct weight updates bypass packing. Use the config so every PP stage
    # rejects them, including stages with no local KDA layers.
    if model.config.linear_layer_ids:
        model._derived_weight_cache_error = (
            "Online weight updates are not supported for Kimi-K3 on TPU: the "
            "KDA kernel reads conv weight / dt_bias / A_log copies built at "
            "load time. Restart the server to change weights."
        )
