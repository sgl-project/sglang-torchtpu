# SPDX-License-Identifier: Apache-2.0
"""Logical -> physical expert remap of a static EP placement without a gather.

On TPU, core's rank-invariant dynamic pick (``num_valid[ids]`` and
``table[ids, replica]``) lowers to XLA general gathers at ~6 ns per id: 0.78 ms per
MoE layer for 65,536 routed ids (an 8192-token chunk at top-8). Each lookup here
compares the ids against every logical expert and select-sums the one matching
table entry, so it is exact and runs on the vector units. It is not free either:
0.43-0.57 ms per layer at EP4 with 8 redundant experts on tpu7x, which is why a
placement without replicas folds into the router and remaps nothing.
"""

import torch

from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo


def logical_to_physical_gather_free(
    topk_ids: torch.Tensor, info: ExpertLocationDispatchInfo
) -> torch.Tensor:
    """Core's rank-invariant ``dynamic`` pick (replica = token row mod replica
    count) of ``topk_ids`` [tokens, k] or [tokens]; negative ids stay negative."""
    candidates = info.partial_logical_to_all_physical_map  # [E, X]
    num_logical, num_candidates = candidates.shape
    experts = torch.arange(num_logical, dtype=topk_ids.dtype, device=topk_ids.device)
    hit = topk_ids.unsqueeze(-1) == experts  # [..., E]

    def lookup(table: torch.Tensor) -> torch.Tensor:
        table = table.to(torch.int32)
        return torch.where(hit, table, 0).sum(dim=-1, dtype=torch.int32)

    physical = lookup(candidates[:, 0])
    if num_candidates > 1:
        # Replica = token row mod replica count, as the gather path picks.
        num_valid = lookup(info.partial_logical_to_all_physical_map_num_valid)
        slots_per_token = topk_ids.shape[-1] if topk_ids.dim() > 1 else 1
        rows = (
            torch.arange(
                topk_ids.numel(), dtype=torch.int32, device=topk_ids.device
            ).view(topk_ids.shape)
            // slots_per_token
        )
        chosen = rows % num_valid.clamp(min=1)
        for j in range(1, num_candidates):
            physical = torch.where(chosen == j, lookup(candidates[:, j]), physical)
    return torch.where(topk_ids < 0, topk_ids, physical.to(topk_ids.dtype))
