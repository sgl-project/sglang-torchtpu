# SPDX-License-Identifier: Apache-2.0
"""Gather-free logical -> physical expert remap for static EP placements.

logical_to_physical_dynamic
  Why: a static placement with redundant experts remaps the router's logical ids
       after the top-k (core's rank-invariant dynamic pick). Its data-dependent
       gathers lower to XLA general gathers on TPU, ~6 ns per routed id (0.78 ms
       per MoE layer at 8192 tokens); sglang_tpu/moe/expert_remap.py computes the
       same ids with compares and select-sums instead.
  How: AROUND sglang.srt.eplb.expert_location_dispatch.
       _topk_ids_logical_to_physical_dynamic: rank-invariant picks (no a2a, the
       only kind a static placement freezes) take the gather-free form; the
       per-rank random pick of a2a backends keeps the original.
  Upstream PR or issue: none.
  Remove when: core's dynamic pick has a backend override (a registry filled from
       init_backend()) or XLA lowers the gather at vector-unit speed.
"""


def logical_to_physical_dynamic(original, topk_ids, info):
    if not info.rank_invariant:
        return original(topk_ids, info)
    from sglang_tpu.moe.expert_remap import logical_to_physical_gather_free

    return logical_to_physical_gather_free(topk_ids, info)
