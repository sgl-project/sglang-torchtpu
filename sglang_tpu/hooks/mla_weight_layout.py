# SPDX-License-Identifier: Apache-2.0
"""TPU owned contiguous layout for absorbed MLA ``w_kc`` / ``w_vc`` weights.

Why: Core ``mla_absorbed_weight_layout`` returns column-major strided views for
     GPU cuBLAS, whereas ``torch_tpu`` re-materializes every strided view input
     to a compiled graph on every call.
How: REPLACE ``sglang.srt.models.deepseek_common.deepseek_weight_loader.mla_absorbed_weight_layout``
     so every caller (DeepSeek, Kimi-Linear, Kimi-K3, Kimi-K2.5 EAGLE3) gets
     owned contiguous tensors. ``HookRegistry`` propagates the replacement to
     modules that imported the function by name.
Upstream PR or issue: not filed.
Remove when: core provides a platform hook or layout policy for absorbed MLA weights.
"""

from __future__ import annotations

import torch


def tpu_mla_absorbed_weight_layout(
    w_kc: torch.Tensor, w_vc: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # Owned contiguous storage avoids per-call view re-materialization in torch_tpu.
    return (
        w_kc.clone(memory_format=torch.contiguous_format),
        w_vc.transpose(1, 2).clone(memory_format=torch.contiguous_format),
    )
