# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 post-load TPU bindings run from TpuSRTPlatform.process_model_after_loading.

Keeps TPU-specific attribute bindings and compile-time cached_property warming
out of core python/sglang/srt/models/kimi_k3.py:

- KDA full-rank gate: marks ``attn.fused_qkvg = True`` so ``forward_qkvbfg_fused``
  passes the full ``[q, k, v, g]`` projection without copying a split view at the
  TPU KDA op boundary.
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
            if self_attn.use_full_rank_gate:
                self_attn.attn.fused_qkvg = True
        elif isinstance(self_attn, KimiK3MLAAttention):
            if not getattr(self_attn, "_kimi_split_gguf_kv_b", False):
                # Bind before compilation: forward_prepare's lazy bind is a
                # module setattr, which Dynamo cannot trace.
                self_attn.attn_mha.kv_b_proj = self_attn.kv_b_proj
        if isinstance(layer.mlp, KimiK3MoE):
            for name in _TPU_MOE_CACHED_PROPERTIES:
                getattr(layer.mlp, name)
