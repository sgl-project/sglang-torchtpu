# SPDX-License-Identifier: Apache-2.0
"""Post-load router weight binding for fused TPU Pallas router gate + top-k.

bind_glm5_next_router_weights
  Why: ``DeepseekV2MoE`` keeps its router weight ``[E, H]`` in N-major layout,
       and ``sglang_tpu.moe.router_topk_tpu.maybe_fused_router_gate_topk`` runs
       a fused gate GEMM + top-k Pallas kernel on 128-lane-padded K-major
       ``[H, pad(E, 128)]`` bf16 weights + padded f32 bias for small decode and
       verify batches.
  How: AFTER ``Glm5NextForConditionalGeneration.load_weights`` (on non-prefill
       servers), host-rehome the padded K-major router weights and bias as
       non-persistent buffers on ``moe.gate`` and bind ``moe._fused_gate_topk``
       so core ``DeepseekV2MoE`` dispatches through the seam without importing
       ``sglang_tpu``.
"""

from __future__ import annotations

import functools
from typing import Any

import torch


def _is_prefill_disagg_server() -> bool:
    try:
        from sglang.srt.runtime_context import get_disagg

        return get_disagg().disaggregation_mode == "prefill"
    except Exception:
        return False


def _bind_router_gate_topk_weights(
    module: Any, validated_num_experts: frozenset[int]
) -> bool:
    gate = getattr(module, "gate", None)
    topk = getattr(module, "topk", None)
    if gate is None or topk is None:
        return False
    w = getattr(gate, "weight", None)
    if (
        w is None
        or w.device.type != "tpu"
        or w.dim() != 2
        or w.dtype != torch.bfloat16
        or w.shape[0] not in validated_num_experts
        or w.shape[1] % 128 != 0
    ):
        return False
    num_experts, hidden = int(w.shape[0]), int(w.shape[1])
    e_pad = -(-num_experts // 128) * 128
    wk_cpu = torch.zeros((hidden, e_pad), dtype=torch.bfloat16)
    wk_cpu[:, :num_experts] = w.detach().cpu().t().contiguous()
    gate.register_buffer("_tpu_router_wk", wk_cpu.to(w.device), persistent=False)
    bias = getattr(gate, "e_score_correction_bias", None)
    if (
        bias is not None
        and bias.device.type != "meta"
        and bias.dim() == 1
        and bias.dtype == torch.float32
        and bias.shape[0] == num_experts
    ):
        bias_cpu = torch.zeros((e_pad,), dtype=torch.float32)
        bias_cpu[:num_experts] = bias.detach().cpu()
        gate.register_buffer(
            "_tpu_router_bias", bias_cpu.to(bias.device), persistent=False
        )
    return True


def bind_glm5_next_router_weights(result: None, model: Any, *args, **kwargs) -> None:
    if _is_prefill_disagg_server():
        return
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
    from sglang_tpu.moe.router_topk_tpu import (
        VALIDATED_NUM_EXPERTS,
        maybe_fused_router_gate_topk,
    )

    for module in list(model.modules()):
        if not isinstance(module, DeepseekV2MoE):
            continue
        if _bind_router_gate_topk_weights(module, VALIDATED_NUM_EXPERTS):
            module._fused_gate_topk = functools.partial(
                maybe_fused_router_gate_topk,
                gate=module.gate,
                topk=module.topk,
            )
