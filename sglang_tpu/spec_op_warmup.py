"""Warm-up data recipes for compiled speculative-decoding helpers."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SpecOpWarmupContext:
    """Shape and dtype metadata used by speculative helper warm-up recipes."""

    device: torch.device
    physical_bs: int
    num_verify_tokens: int
    vocab_size: int
    draft_vocab_size: int
    hidden_size: int
    hidden_dtype: torch.dtype


def make_dflash_verify_cache_locs_args(
    context: SpecOpWarmupContext,
) -> tuple[torch.Tensor | int, ...]:
    block_size = context.num_verify_tokens
    return (
        torch.zeros(
            (context.physical_bs, 2 * block_size),
            dtype=torch.int64,
            device=context.device,
        ),
        torch.zeros((context.physical_bs,), dtype=torch.int64, device=context.device),
        torch.zeros((context.physical_bs,), dtype=torch.int64, device=context.device),
        block_size,
    )
