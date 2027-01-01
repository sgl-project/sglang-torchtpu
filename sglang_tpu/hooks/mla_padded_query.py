# SPDX-License-Identifier: Apache-2.0
"""DSA token split: the sparse-MLA backend builds the token split's query itself.

padded_q_backend
  Why: with SGLANG_TPU_DSA_TOKEN_SPLIT_FUSED_QUERY the TPU sparse-MLA backend
       writes the token split's absorbed, roped and zero-padded query in one Pallas
       kernel straight in its all-to-all layout (TpuPallasSparseMlaAttnBackend.
       build_padded_query_and_key), so the model must skip its W_UK bmm and q rope
       (and its k_pe rope when SGLANG_TPU_DSA_QUERY_PREP_KEY_ROPE ropes it there).
  How: AROUND DeepseekMLAForwardMixin._padded_q_backend, the core seam
       forward_absorb_prepare calls: returns the backend when the attention module
       keeps the plain absorbed path (bf16 w_kc, no deep-gemm bmm, no kv_b LoRA, no
       DCP) and the backend takes this batch (padded_query_eligible), else core's
       None.
  Upstream PR or issue: none (the seam is core's).
  Remove when: never while the seam exists; this is the TPU answer for it.
"""

from __future__ import annotations

import torch


def plain_absorbed_query(attn) -> bool:
    """Whether ``attn`` keeps the plain absorbed query path the backend's fused query
    replaces: bf16 w_kc, no deep-gemm bmm, no kv_b LoRA, no DCP."""
    from sglang.srt.lora.deepseek_mla_correction import is_kv_b_lora_active
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla,
    )
    from sglang.srt.runtime_context import get_parallel

    w_kc = attn.w_kc
    return not (
        attn.rotary_emb is None
        or attn.use_deep_gemm_bmm
        or w_kc is None
        or w_kc.dtype != torch.bfloat16
        or is_kv_b_lora_active(attn)
        or forward_mla._SGLANG_EXPERIMENTAL_LORA_OPTI
        or get_parallel().dcp_enabled
    )


def padded_q_backend(original, attn, forward_batch, num_tokens):
    from sglang.srt.model_executor.forward_context import get_attn_backend

    if not plain_absorbed_query(attn):
        return original(attn, forward_batch, num_tokens)
    backend = get_attn_backend()
    # A capability probe across the plugin boundary: only the sparse-MLA backend
    # has it, and it says no unless the fused query op is built.
    eligible = getattr(backend, "padded_query_eligible", None)
    if eligible is None or not eligible(forward_batch, num_tokens, attn.rotary_emb):
        return original(attn, forward_batch, num_tokens)
    # build_padded_query reads this module's group W_UK (raw-query decode gather).
    backend._padded_query_attn = attn
    return backend


def try_fused_vc_o_proj(original, attn, attn_output):
    """AROUND DeepseekMLAForwardMixin._try_fused_vc_o_proj.

    Why: SGLANG_TPU_MLA_FUSED_VC_O_PROJ_MIN_TOKENS fuses the W_UV bmm and
         o_proj linear on TPU for large prefill batches.
    How: returns the fused output when enabled and eligible, else delegates to
         core's None.
    Upstream PR or issue: none (the seam is core's).
    Remove when: never while the seam exists; this is the TPU answer for it.
    """
    from sglang_tpu.fp8_linear import apply_tpu_mla_vc_o_proj

    fused = apply_tpu_mla_vc_o_proj(attn_output, attn.w_vc, attn.o_proj)
    return original(attn, attn_output) if fused is None else fused
