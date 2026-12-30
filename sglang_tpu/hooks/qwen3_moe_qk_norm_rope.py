# SPDX-License-Identifier: Apache-2.0
"""Qwen3-MoE attention: QK RMSNorm + RoPE as one TPU Pallas op.

Why: with --enable-fused-qk-norm-rope, Qwen3MoeAttention fuses its per-head
     q/k RMSNorm and RoPE on CUDA, XPU and CPU only. On TPU the plugin's Pallas
     op (sglang_tpu.qk_norm_rope) does the same, so the step does not run the
     two norms and the rotary as separate XLA ops.
How: AFTER Qwen3MoeAttention.__init__, select_tpu_qk_norm_rope decides once
     per layer whether the op serves it (flag on, rotary compatible with the
     fused paths, can_use_tpu_fused_qk_norm_rope) and registers the op before
     torch.compile traces the model. Subclasses that call the base __init__
     (InternS1-Pro, Flint) decide there too, before their own __init__ body
     runs, as before. AROUND Qwen3MoeAttention.apply_qk_norm_rope,
     tpu_apply_qk_norm_rope runs the op for a selected layer's bf16 QKV and
     marks the KV as not yet saved (_used_fused_qk_norm_rope_last_call), as
     core's fused paths do; every other call goes to core. Core's own fused
     paths never run on TPU (they need CUDA, XPU or CPU), so taking the TPU
     path first keeps core's order.
Upstream PR or issue: none (the op is TPU-only; both targets exist upstream).
     Upstream's apply_qk_norm_rope returns (q, k, v, rope_positions) and has
     no _used_fused_qk_norm_rope_last_call; the AROUND hook must follow that
     shape when the fork syncs past it.
Remove when: Qwen3MoeAttention takes its fused QK-norm + RoPE from a
     platform-dispatched op (e.g. a BaseFusedOp with register_oot_forward).
"""

from __future__ import annotations

from typing import Any

import torch


def select_tpu_qk_norm_rope(result: None, attn: Any, *args, **kwargs) -> None:
    """AFTER Qwen3MoeAttention.__init__: sets the plugin-owned
    _tpu_fused_qk_norm_rope on every layer that runs the base __init__."""
    from sglang.srt.runtime_context import get_exec

    selected = False
    if (
        get_exec().kernel.enable_fused_qk_norm_rope
        and attn.compatible_with_fused_qk_norm_rope
    ):
        from sglang_tpu.qk_norm_rope import (
            can_use_tpu_fused_qk_norm_rope,
            register_tpu_qk_norm_rope_op,
        )

        selected = can_use_tpu_fused_qk_norm_rope(
            rotary_emb=attn.rotary_emb,
            dtype=torch.bfloat16,
            head_dim=attn.head_dim,
        )
        if selected:
            register_tpu_qk_norm_rope_op()
    attn._tpu_fused_qk_norm_rope = selected
    return result


def tpu_apply_qk_norm_rope(original, attn, qkv, positions, forward_batch):
    """AROUND Qwen3MoeAttention.apply_qk_norm_rope."""
    if not (attn._tpu_fused_qk_norm_rope and qkv.dtype == torch.bfloat16):
        return original(attn, qkv, positions, forward_batch)
    from sglang_tpu.qk_norm_rope import tpu_fused_qk_norm_rope

    q, k, v = tpu_fused_qk_norm_rope(
        qkv,
        positions,
        attn.rotary_emb.cos_sin_cache,
        attn.q_norm.weight,
        attn.k_norm.weight,
        attn.q_norm.variance_epsilon,
        attn.num_heads,
        attn.num_kv_heads,
        attn.head_dim,
    )
    attn._used_fused_qk_norm_rope_last_call = True
    return q, k, v


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    target = "sglang.srt.models.qwen3_moe.Qwen3MoeAttention."
    return [
        (target + "__init__", select_tpu_qk_norm_rope, HookType.AFTER),
        (target + "apply_qk_norm_rope", tpu_apply_qk_norm_rope, HookType.AROUND),
    ]
