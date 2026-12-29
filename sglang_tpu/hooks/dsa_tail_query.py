# SPDX-License-Identifier: Apache-2.0
"""DSA layer: the q_b projection and the sparse-MLA query run under the indexer.

arm_tail_query / skip_q_b
  Why: with SGLANG_TPU_DSA_INDEX_TAIL_QUERY an indexer layer's q_b and head-major
       padded query run inside its top-k op, under the last top-k's SparseCore wait
       (TpuPallasSparseMlaAttnBackend._index_topk_tail), instead of after it.
  How: AROUND DeepseekMLAForwardMixin.forward_absorb_prepare, arms the backend for
       the layer (its module, positions and batch); AROUND
       DeepseekV2AttentionMLA.q_b_proj_forward, hands the backend the q_b input
       and returns an unread [T, heads, qk_head_dim] buffer when the backend takes
       it (take_tail_q_b), else runs q_b. build_padded_query_and_key then returns
       the top-k op's query and key, or runs the kept q_b if the indexer took none.
  Upstream PR or issue: none.
  Remove when: the core gives the backend the q_b and indexer as one seam.
"""

from __future__ import annotations

import functools


def _sparse_backend():
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang_tpu.attention_pallas_mla_sparse import TpuPallasSparseMlaAttnBackend

    backend = get_attn_backend()
    if not isinstance(backend, TpuPallasSparseMlaAttnBackend):
        return None
    if not (
        hasattr(backend, "arm_tail_query")
        and hasattr(backend, "disarm_tail_query")
        and hasattr(backend, "take_tail_q_b")
    ):
        return None
    return backend


def arm_tail_query(
    original, attn, positions, hidden_states, forward_batch, zero_allocator,
    llama_4_scaling=None, prev_topk_indices=None,
):  # fmt: skip
    backend = _sparse_backend()
    if backend is not None:
        backend.arm_tail_query(
            attn=attn,
            positions=positions,
            forward_batch=forward_batch,
            prev_topk=prev_topk_indices,
        )
    try:
        return original(
            attn, positions, hidden_states, forward_batch, zero_allocator,
            llama_4_scaling=llama_4_scaling, prev_topk_indices=prev_topk_indices,
        )  # fmt: skip
    finally:
        if backend is not None:
            backend.disarm_tail_query()


def skip_q_b(original, attn, q_lora):
    backend = _sparse_backend()
    q_b = functools.partial(original, attn, q_lora)
    if backend is None or not backend.take_tail_q_b(attn=attn, q_lora=q_lora, q_b=q_b):
        return q_b()
    # Never read: build_padded_query_and_key returns the top-k op's query.
    return q_lora.new_empty((q_lora.shape[0], attn.num_local_heads, attn.qk_head_dim))
