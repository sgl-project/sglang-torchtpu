# SPDX-License-Identifier: Apache-2.0
"""Greedy next-token ids under attention DP without the full-vocab LM head on every rank.

With --enable-dp-lm-head every DP rank multiplies its own rows by the whole replicated
head (vocab x hidden). Here each rank instead scores every rank's rows on its 1/W of
the vocab: all-gather the rows, one [W*R, V/W] matmul, a per-shard (max, id), an
all-gather of those, and a pick of the first shard holding the maximum, which is the
lowest vocab id among ties, as a full-row argmax returns.
"""

from __future__ import annotations

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)


def dp_greedy_unsupported_reason(lm_head: nn.Module) -> str | None:
    """Why the sharded greedy pick cannot replace ``lm_head`` + argmax, or None."""
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if not isinstance(lm_head, VocabParallelEmbedding):
        return f"the head is a {type(lm_head).__name__}"
    if parallel.attn_dp_size <= 1 or parallel.attn_tp_size != 1:
        return "needs attention DP over the whole TP group (attention TP 1)"
    if parallel.attn_dp_size != parallel.tp_group.world_size:
        return "the DP group is not the TP group"
    if parallel.attn_dp_rank != parallel.tp_group.rank_in_group:
        return "DP rank order differs from the TP group order"
    weight = lm_head.weight
    if weight.dtype not in (torch.bfloat16, torch.float32):
        return f"the head weight is {weight.dtype}"
    if lm_head.tp_size != 1:
        return "the head is already vocab-sharded"
    if weight.shape[0] % parallel.attn_dp_size:
        return f"{weight.shape[0]} vocab rows do not split over {parallel.attn_dp_size}"
    return None


def dp_greedy_head_shard(lm_head: nn.Module) -> torch.Tensor:
    """This DP rank's [V/W, H] rows of the replicated head, a fresh tensor."""
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    world, rank = parallel.attn_dp_size, parallel.attn_dp_rank
    rows = lm_head.weight.shape[0] // world
    shard = lm_head.weight.detach()[rank * rows : (rank + 1) * rows].clone()
    logger.info(
        "DP greedy argmax: head shard [%d, %d] per rank (%.0f MB)",
        rows,
        shard.shape[1],
        shard.numel() * shard.element_size() / 2**20,
    )
    return shard


def dp_greedy_argmax(
    hidden: torch.Tensor, *, shard: torch.Tensor, org_vocab_size: int
) -> torch.Tensor:
    """Greedy ids [R] (int64) of this DP rank's logits-input rows ``hidden`` [R, H];
    ``shard`` is dp_greedy_head_shard's tensor."""
    from sglang.srt.layers.dp_attention import _rank_tensor
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    world = group.world_size
    rows, vs = hidden.shape[0], shard.shape[0]
    rank = _rank_tensor("attn_dp", hidden.device).reshape(1)
    x = group.all_gather(hidden.to(shard.dtype).contiguous(), dim=0)
    logits = torch.matmul(x, shard.T).float()
    first = rank * vs
    if world * vs > org_vocab_size:
        vocab_ids = first + torch.arange(vs, device=hidden.device)
        logits = logits.masked_fill(
            (vocab_ids >= org_vocab_size)[None, :], float("-inf")
        )
    best, best_id = torch.max(logits, dim=-1)
    # Ids ride as f32 (exact below 2**24) so one all-gather carries both.
    packed = torch.stack([best, (best_id + first).float()])
    gathered = group.all_gather(packed[None], dim=0).reshape(world, 2, world, rows)
    mine = gathered.index_select(2, rank).reshape(world, 2, rows)
    pick = torch.argmax(mine[:, 0], dim=0, keepdim=True)
    return torch.gather(mine[:, 1], 0, pick).reshape(rows).long()
