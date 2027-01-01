# SPDX-License-Identifier: Apache-2.0
"""GLM LoopLM sequence-parallel prefill (experimental, opt-in).

build_glm_loop_prefill_sp
  Why: SGLANG_TPU_GLM_LOOP_PREFILL_SP_MIN_TOKENS keeps glm_loop's residual stream
       token-sharded over the TP group in large EXTEND batches and completes the
       o_proj and FFN sums with reduce-scatters (sglang_tpu/glm_loop_prefill_sp.py).
  How: AROUND sglang.srt.models.glm_loop.build_glm_loop_prefill_sp, the core
       seam GlmLoopModel.__init__ calls: returns the TPU switch when the flag is
       set and the parallel layout allows it, else core's None.
  Upstream PR or issue: none (the seam is core's).
  Remove when: never while the seam exists; this is the TPU answer for it.
"""

from __future__ import annotations


def build_glm_loop_prefill_sp(original, model):
    from sglang_tpu.glm_loop_prefill_sp import build_prefill_sp

    switch = build_prefill_sp(model)
    return original(model) if switch is None else switch


def build_glm_loop_token_local_moe(original, model):
    """AROUND sglang.srt.models.glm_loop.build_glm_loop_token_local_moe.

    Why: SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_MIN_TOKENS runs the MoE slots of
         attention-DP EXTEND batches through the fused EP MoE kernel on each
         rank's own tokens (sglang_tpu/glm_loop_fused_ep_moe.py).
    How: returns the TPU route when the flag is set and the layout allows it,
         else core's None.
    Upstream PR or issue: none (the seam is core's).
    Remove when: never while the seam exists; this is the TPU answer for it.
    """
    from sglang_tpu.glm_loop_fused_ep_moe import build_dp_fused_moe

    route = build_dp_fused_moe(model)
    return original(model) if route is None else route


def load_glm_loop_weights(original, causal_lm, weights, *args, **kwargs):
    """AROUND GlmLoopForConditionalGeneration.load_weights.

    Why: the fused MoE route's replicated shared expert
         (SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_SHARED=replicated) is a second, TP 1
         copy of each shared expert that loads the same checkpoint tensors.
    How: repeats every shared-expert tensor of the stream under the copy's name.
    Upstream PR or issue: none (TPU-only, experimental).
    Remove when: the fused MoE route is dropped or the copy gets a loader seam.
    """
    from sglang_tpu.glm_loop_fused_ep_moe import (
        loads_replicated_shared_experts,
        with_replicated_shared_weights,
    )

    if loads_replicated_shared_experts(causal_lm.model):
        sp = getattr(causal_lm.model, "prefill_sp", None)
        fused = (
            getattr(causal_lm.model, "token_local_moe", None)
            if sp is None
            else sp.fused_moe
        )
        inc_shared = bool(
            (sp is not None and getattr(sp, "fp8_ffn_ag", False))
            or (fused is not None and fused.shared == "replicated")
        )
        inc_attn = bool(sp is not None and getattr(sp, "local_attn", False))
        weights = with_replicated_shared_weights(
            weights, include_shared=inc_shared, include_local_attn=inc_attn
        )
    return original(causal_lm, weights, *args, **kwargs)


def rebind_glm_loop_replicated_mla(original, shared_slots, *args, **kwargs):
    """AROUND GlmLoopSharedSlots.rebind.

    Why: SGLANG_TPU_PREFILL_SP_LOCAL_ATTN replicates w_kc/w_vc across TP ranks
         after post-load weight processing for local SP attention.
    How: runs core rebind first, then gathers replicated MLA absorb weights on TPU.
    Upstream PR or issue: none (TPU-only, opt-in).
    Remove when: the replicated MLA absorb helper moves behind a loader seam.
    """
    result = original(shared_slots, *args, **kwargs)
    from sglang_tpu.glm_loop_prefill_sp import gather_replicated_mla_absorb

    gather_replicated_mla_absorb(shared_slots._layers, shared_slots._alias_pairs)
    return result
