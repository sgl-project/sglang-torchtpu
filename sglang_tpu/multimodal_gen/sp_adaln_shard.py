# SPDX-License-Identifier: Apache-2.0
"""Sequence-parallel (SP) block-wise sharding for per-block AdaLN projections.

Under SP, conditioning inputs (e.g. timestep embeddings) are replicated across
SP ranks while per-block AdaLN linear projections are large and memory-bound
(MiniMax-H3: 50 blocks x ~496 MiB = 24.2 GiB). Each SP rank keeps a contiguous
``ceil(L / P)`` slice of blocks' projections, frees the others at load, projects
only its owned blocks per step, and runs one ``all_gather_single`` over the SP
device group to reconstruct all ``L`` blocks' outputs.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

import torch
from torch import nn

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


@dataclasses.dataclass(frozen=True)
class SPBlockShard:
    """This SP rank's contiguous slice ``[first, end)`` of ``layers`` blocks."""

    layers: int
    first: int
    end: int
    per_rank: int


def block_range(layers: int, sp_size: int, rank: int) -> tuple[int, int, int]:
    """``(first, end, per_rank)`` for ``rank`` of ``sp_size`` over ``layers``.

    Each rank owns up to ``per_rank = ceil(layers / sp_size)`` consecutive
    blocks; trailing ranks past ``layers`` own none (``first == end == layers``).
    """
    per_rank = -(-layers // sp_size)
    first = min(rank * per_rank, layers)
    return first, min(first + per_rank, layers), per_rank


def free_unowned_params(
    projs: Sequence[nn.Module], first: int, end: int
) -> tuple[int, int]:
    """Free parameters of projections outside ``[first, end)`` in place.

    Replaces unowned parameter storages with 0-element tensors on the same
    device/dtype and returns ``(kept_bytes, freed_bytes)``.
    """
    kept = freed = 0
    for index, proj in enumerate(projs):
        for param in proj.parameters():
            size = param.numel() * param.element_size()
            if first <= index < end:
                kept += size
            else:
                freed += size
                param.data = torch.empty(0, dtype=param.dtype, device=param.device)
    return kept, freed


def pad_share(local: torch.Tensor, per_rank: int) -> torch.Tensor:
    """Zero-pad ``local`` along dim 0 to ``per_rank`` rows."""
    missing = per_rank - local.shape[0]
    if missing:
        return torch.cat((local, local.new_zeros((missing, *local.shape[1:]))))
    return local


def all_gather_sp(
    local: torch.Tensor, out: torch.Tensor | None = None, *, group=None
) -> torch.Tensor:
    """Concatenate every SP rank's ``local`` along dim 0 in rank order."""
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_sp_group,
    )
    from sglang.multimodal_gen.runtime.distributed.utils import all_gather_single

    target_group = get_sp_group() if group is None else group
    if out is None:
        out = local.new_empty(
            (target_group.world_size * local.shape[0], *local.shape[1:])
        )
    all_gather_single(out, local, group=target_group.device_group)
    return out


def shard_adaln_projections(
    projs: Sequence[nn.Module], *, label: str = "SP AdaLN shard"
) -> SPBlockShard:
    """Keep this SP rank's contiguous slice of ``projs`` and free the rest."""
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_sp_group,
    )

    layers = len(projs)
    group = get_sp_group()
    sp_size = group.world_size
    rank = group.rank_in_group
    first, end, per_rank = block_range(layers, sp_size, rank)

    # Ensure prior weight copies finish before releasing unowned storages.
    first_param = next((p for proj in projs for p in proj.parameters()), None)
    if first_param is not None and first_param.device.type != "cpu":
        torch.accelerator.synchronize(first_param.device)
    kept, freed = free_unowned_params(projs, first, end)

    logger.info(
        "%s: AdaLN projections sharded over %d ranks, %d blocks a rank: "
        "rank %d keeps %s (%.2f GiB on the device) and freed %.2f GiB",
        label,
        sp_size,
        per_rank,
        rank,
        f"blocks {first}-{end - 1}" if end > first else "no block",
        kept / 2**30,
        freed / 2**30,
        main_process_only=False,
        local_main_process_only=False,
    )
    return SPBlockShard(layers=layers, first=first, end=end, per_rank=per_rank)


def sharded_projection(
    owned_projs: Sequence[nn.Module],
    adaln_input: torch.Tensor,
    *,
    shard: SPBlockShard,
    empty_shape: tuple[int, ...],
    dtype: torch.dtype,
    project_one: Callable[[nn.Module, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Project owned blocks, zero-pad to ``shard.per_rank``, and SP all-gather."""
    if owned_projs:
        if project_one is None:
            local = torch.stack([proj(adaln_input) for proj in owned_projs])
        else:
            local = torch.stack(
                [project_one(proj, adaln_input) for proj in owned_projs]
            )
    else:
        local = torch.zeros((0, *empty_shape), dtype=dtype, device=adaln_input.device)
    return all_gather_sp(pad_share(local, shard.per_rank))[: shard.layers]
