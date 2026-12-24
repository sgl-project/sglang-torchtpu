# SPDX-License-Identifier: Apache-2.0
"""Penalizer state on the host for speculative decoding, cumulated per accepted token.

Core's cumulate_penalty_output_tokens feeds one token per request and step (the
relaxed EAGLE policy), while a speculative step commits several. Here each
request's state takes every output token it committed since the last call, as
plain decode would have fed them one by one. The state stays on the host, so
filter, merge and cumulation at live sizes never compile a device program.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from sglang.srt.sampling.penaltylib import (
    BatchedFrequencyPenalizer,
    BatchedMinNewTokensPenalizer,
    BatchedPresencePenalizer,
    BatchedRepetitionPenalizer,
)
from sglang.srt.sampling.penaltylib.orchestrator import BatchedPenalizerOrchestrator


def new_output_tokens(
    *, output_ids: Sequence[Sequence[int]], cumulated_lens: list[int]
) -> tuple[list[int], list[list[int]]]:
    """(rows, tokens): each row's output tokens past its cumulated length.

    Advances cumulated_lens to the output lengths.
    """
    rows, tokens = [], []
    for row, ids in enumerate(output_ids):
        done = cumulated_lens[row]
        if len(ids) > done:
            rows.append(row)
            tokens.append(list(ids[done:]))
            cumulated_lens[row] = len(ids)
    return rows, tokens


def cumulate_token_rows(
    orchestrator: BatchedPenalizerOrchestrator,
    *,
    rows: Sequence[int],
    tokens: Sequence[Sequence[int]],
) -> None:
    """Feed tokens[i] to row rows[i] of every prepared penalizer, in order.

    Same result as cumulate_output_tokens fed the tokens one step at a time.
    """
    for penalizer in orchestrator.penalizers.values():
        if not penalizer.is_prepared():
            continue
        for row, ids in zip(rows, tokens, strict=True):
            _cumulate_row(penalizer, row=row, ids=torch.tensor(ids, dtype=torch.int64))


def _cumulate_row(penalizer, *, row: int, ids: torch.Tensor) -> None:
    if isinstance(penalizer, BatchedFrequencyPenalizer):
        # One add per occurrence, as scatter_add_ per step would make.
        value = penalizer.frequency_penalties[row].expand(ids.shape[0])
        penalizer.cumulated_frequency_penalties[row].index_add_(0, ids, value)
    elif isinstance(penalizer, BatchedPresencePenalizer):
        penalizer.cumulated_presence_penalties[row, ids] = penalizer.presence_penalties[
            row, 0
        ]
    elif isinstance(penalizer, BatchedRepetitionPenalizer):
        penalizer.cumulated_repetition_penalties[row, ids] = (
            penalizer.repetition_penalties[row, 0]
        )
    elif isinstance(penalizer, BatchedMinNewTokensPenalizer):
        penalizer.len_output_tokens[row, 0] += ids.shape[0]
    else:
        raise NotImplementedError(
            f"{type(penalizer).__name__} has no per-row host cumulation."
        )


def host_penalty_snapshots(
    orchestrator: BatchedPenalizerOrchestrator, *, rows: int, vocab_size: int
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """(additive, scaling) [rows, V] host snapshots of a required orchestrator.

    None for a kind no prepared penalizer contributes: core builds an all-zero
    additive snapshot for a repetition-only batch, which would add nothing.
    """
    additive = None
    if any(
        p.is_prepared() and not p.is_multiplicative
        for p in orchestrator.penalizers.values()
    ):
        additive = torch.zeros((rows, vocab_size), dtype=torch.float32)
        orchestrator.accumulate_additive_penalties(additive)
    return additive, orchestrator.accumulate_scaling_penalties()
