# SPDX-License-Identifier: Apache-2.0
"""fp32-accumulated bf16 MoE router logits (SGLANG_TPU_ENABLE_MOE_ROUTER_FP32_ACCUM).

Registered only when the variable is set; unset, no hook exists and the gate
keeps core's TPU path.

Why: MoEGate.forward (DeepSeek-V2/V3/V4, Kimi-K2.5, Kimi-K3) runs a bf16
     router weight through cuBLAS's bf16 x bf16 -> fp32 GEMM on CUDA
     (linear_bf16_fp32), but on TPU it falls through to F.linear in bf16, so
     top-k sees bf16-rounded logits that a GPU rollout does not.
How: AROUND MoEGate.forward: with a bf16 weight and bf16 hidden states it
     returns F.linear(x.float(), weight.float()). Every bf16 x bf16 product is
     exact in fp32, so only the accumulation changes and the logits match the
     cuBLAS tier's precision. Every other call (an fp32 weight, which core
     already computes in fp32, or a non-bf16 input) calls the original.
     Ported from vllm-project/vllm-torchtpu#4180; off by default there too,
     since it can change top-k expert picks.
Upstream PR or issue: not filed; core's non-CUDA MoEGate branch is the seam.
Remove when: per-model evals make fp32 accumulation the TPU default and
     core's MoEGate takes its router GEMM from a platform method.
"""

from __future__ import annotations

import torch

from sglang_tpu.envs import envs


def fp32_accumulated_router_logits(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """fp32 ``x @ weight.T`` from bf16 ``x`` and ``weight``.

    bf16 x bf16 products are exact in fp32, so fp32 operands change only the
    accumulation, to the precision of a bf16 GEMM with fp32 output.
    """
    assert x.dtype == weight.dtype == torch.bfloat16
    return torch.nn.functional.linear(x.float(), weight.float())


def moe_gate_forward(original, self, hidden_states, *args, **kwargs):
    """AROUND MoEGate.forward: bf16 gates return fp32-accumulated logits."""
    if self.weight.dtype == torch.bfloat16 and hidden_states.dtype == torch.bfloat16:
        return fp32_accumulated_router_logits(hidden_states, self.weight)
    return original(self, hidden_states, *args, **kwargs)


def hook_specs():
    if not envs.SGLANG_TPU_ENABLE_MOE_ROUTER_FP32_ACCUM.get():
        return []

    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.models.deepseek_v2.MoEGate.forward",
            moe_gate_forward,
            HookType.AROUND,
        ),
    ]
