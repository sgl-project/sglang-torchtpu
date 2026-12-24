# SPDX-License-Identifier: Apache-2.0
"""DP-attention MoE combine as a one-shot all-to-all plus an f32 sum.

Under attention DP with the MoE over the whole TP group, every rank holds partial
sums for all ranks' rows and ``dp_reduce_scatter_tensor`` returns each rank the
sum of its own block. XLA's bf16 reduce-scatter is a ring that rounds every hop
(about half of its outputs differ from the correctly rounded sum) and is latency
bound at decode sizes. Here each rank sends block ``j`` straight to rank ``j``
(``oneshot_all_to_all``) and sums the received partials in f32 in rank order,
which is the correctly rounded sum.
"""

from __future__ import annotations

from typing import Callable

import torch

from sglang.srt.runtime_context import get_parallel
from sglang_tpu.envs import envs as tpu_envs


def _eligible(
    output: torch.Tensor, input: torch.Tensor, *, max_rows: int | None = None
) -> bool:
    if max_rows is None:
        max_rows = tpu_envs.SGLANG_TPU_DP_ONESHOT_REDUCE_SCATTER_MAX_ROWS.get()
    rows = output.shape[0]
    if not 0 < rows <= max_rows or input.dtype != torch.bfloat16:
        return False
    parallel = get_parallel()
    # The all-to-all addresses peers by mesh position, so TP must be the world.
    return (
        parallel.pp_size == 1
        and parallel.attn_tp_size == 1
        and parallel.attn_cp_size == 1
        and parallel.attn_dp_size == parallel.tp_size
        and input.shape[0] == parallel.tp_size * rows
    )


def dp_reduce_scatter_tensor_around(
    original: Callable[..., None], output: torch.Tensor, input: torch.Tensor
) -> None:
    """AROUND hook for ``sglang.srt.layers.dp_attention.dp_reduce_scatter_tensor``."""
    from sglang.srt.layers.dp_attention import is_dp_gatherv_active

    if is_dp_gatherv_active() or not _eligible(output, input):
        return original(output, input)
    from sglang_tpu.oneshot_collectives import oneshot_all_to_all

    world = input.shape[0] // output.shape[0]
    # Row i of parts: rank i's partial sums of this rank's rows.
    parts = oneshot_all_to_all(input.reshape(world, -1), world_size=world)
    reduced = parts.view(world, *output.shape).float().sum(dim=0)
    output.copy_(reduced.to(output.dtype))


def dp_gather_via_all_gather_around(
    original: Callable[..., None],
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    forward_batch,
    is_partial: bool,
) -> None:
    """AROUND hook for ``sglang.srt.layers.dp_attention._dp_gather_via_all_gather``."""
    from sglang.srt.layers.dp_attention import _rank_tensor, world_dp_gather_enabled

    max_rows = tpu_envs.SGLANG_TPU_DP_ONESHOT_ALL_GATHER_MAX_ROWS.get()
    if world_dp_gather_enabled() or not _eligible(
        local_tokens, global_tokens, max_rows=max_rows
    ):
        return original(global_tokens, local_tokens, forward_batch, is_partial)
    from sglang_tpu.oneshot_collectives import oneshot_all_gather

    rank = _rank_tensor("attn_dp", local_tokens.device).to(torch.int32).reshape(1)
    gathered = oneshot_all_gather(
        local_tokens.contiguous(),
        rank_input=rank,
        world_size=global_tokens.shape[0] // local_tokens.shape[0],
    )
    global_tokens.copy_(gathered)
