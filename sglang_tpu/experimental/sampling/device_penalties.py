# SPDX-License-Identifier: Apache-2.0
"""Decode penalty snapshots kept on device, one row per request pool slot.

Rebuilding and uploading a [bs, V] snapshot every decode step cost every request
in a batch with one penalized request 11-14% (cc64, 2026-11-26). The table instead
holds each request's additive and scaling rows at its req_pool_indices slot:

  join:  a request whose slot it does not own yet gets its whole row once
         (neutral for an unpenalized request, which keeps a reused slot clean);
  step:  each penalized request's committed tokens update only their entries
         (a min_new_tokens row whose length reaches its minimum is rewritten);
  verify: one warmed gather takes the batch bucket's rows by slot.

Slot 0, the padding slot, stays neutral. Host penalizer state stays the source of
truth (host_penalties.py); the table mirrors it at the entries that changed.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Sequence

import torch

from sglang.srt.compilation.compiled_op import compiled_op, warmup_compiled_op
from sglang.srt.sampling.penaltylib import (
    BatchedFrequencyPenalizer,
    BatchedMinNewTokensPenalizer,
    BatchedPresencePenalizer,
    BatchedRepetitionPenalizer,
)
from sglang.srt.sampling.penaltylib.orchestrator import BatchedPenalizerOrchestrator
from sglang.srt.utils.device import is_pin_memory_available

logger = logging.getLogger(__name__)

# Entry-update upload sizes; a step's entries are padded to the next one, more
# than the last are written in chunks of it. Arbitrary: a step commits at most
# (draft count + 1) tokens per penalized request.
ENTRY_BUCKETS = (64, 512, 4096)


@compiled_op()
def gather_penalty_rows(table: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """[pbs, V] rows of table at the batch's req pool slots."""
    return table.index_select(0, slots)


@compiled_op()
def write_penalty_rows(
    table: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """table with rows [n, V] at slots [n]: a new table, not an in-place write."""
    return table.index_copy(0, slots, rows)


@compiled_op()
def write_penalty_entries(
    table: torch.Tensor, flat_index: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    """table with values at flat (slot * V + token) indices: a new table."""
    return table.reshape(-1).index_copy(0, flat_index, values).reshape(table.shape)


def row_snapshots(
    orchestrator: BatchedPenalizerOrchestrator, row: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(additive, scaling) [V] host values of one batch row, as update_penalties
    computes them for the whole batch (neutral when no penalizer touches it)."""
    vocab = orchestrator.vocab_size
    additive = torch.zeros((vocab,), dtype=torch.float32)
    scaling = torch.ones((vocab,), dtype=torch.float32)
    for penalizer in orchestrator.penalizers.values():
        if not penalizer.is_prepared():
            continue
        if isinstance(penalizer, BatchedFrequencyPenalizer):
            additive -= penalizer.cumulated_frequency_penalties[row]
        elif isinstance(penalizer, BatchedPresencePenalizer):
            additive -= penalizer.cumulated_presence_penalties[row]
        elif isinstance(penalizer, BatchedMinNewTokensPenalizer):
            if penalizer.len_output_tokens[row, 0] < penalizer.min_new_tokens[row, 0]:
                additive += penalizer.stop_token_penalties[row]
        elif isinstance(penalizer, BatchedRepetitionPenalizer):
            scaling *= penalizer.get_scaling_penalties()[row]
        else:
            raise NotImplementedError(
                f"{type(penalizer).__name__} has no row snapshot."
            )
    return additive, scaling


def entry_values(
    orchestrator: BatchedPenalizerOrchestrator, row: int, ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """row_snapshots(orchestrator, row) at token ids only, in the same order."""
    additive = torch.zeros(ids.shape, dtype=torch.float32)
    scaling = torch.ones(ids.shape, dtype=torch.float32)
    for penalizer in orchestrator.penalizers.values():
        if not penalizer.is_prepared():
            continue
        if isinstance(penalizer, BatchedFrequencyPenalizer):
            additive -= penalizer.cumulated_frequency_penalties[row, ids]
        elif isinstance(penalizer, BatchedPresencePenalizer):
            additive -= penalizer.cumulated_presence_penalties[row, ids]
        elif isinstance(penalizer, BatchedMinNewTokensPenalizer):
            if penalizer.len_output_tokens[row, 0] < penalizer.min_new_tokens[row, 0]:
                additive += penalizer.stop_token_penalties[row, ids]
        elif isinstance(penalizer, BatchedRepetitionPenalizer):
            scaling *= penalizer.get_scaling_penalties()[row, ids]
        else:
            raise NotImplementedError(f"{type(penalizer).__name__} has no entries.")
    return additive, scaling


def penalized_rows(orchestrator: BatchedPenalizerOrchestrator) -> set[int]:
    """Batch rows any prepared penalizer can move off neutral."""
    rows: set[int] = set()
    for penalizer in orchestrator.penalizers.values():
        if not penalizer.is_prepared():
            continue
        if isinstance(penalizer, BatchedFrequencyPenalizer):
            values = penalizer.frequency_penalties[:, 0]
        elif isinstance(penalizer, BatchedPresencePenalizer):
            values = penalizer.presence_penalties[:, 0]
        elif isinstance(penalizer, BatchedMinNewTokensPenalizer):
            values = penalizer.min_new_tokens[:, 0].float()
        elif isinstance(penalizer, BatchedRepetitionPenalizer):
            values = penalizer.repetition_penalties[:, 0] - 1.0
        else:
            raise NotImplementedError(f"{type(penalizer).__name__} has no row filter.")
        rows.update(values.nonzero().view(-1).tolist())
    return rows


def device_penalty_table_shape(
    *, max_running_requests: int | None, pool_rows: int, vocab_size: int
) -> tuple[int, int]:
    """(slots, V) of the table: one row per req pool slot, the pool sized by the
    running-request cap. Without a cap the pool holds thousands of slots (GBs of
    HBM here), so the server must set one."""
    if max_running_requests is None:
        raise ValueError(
            "SGLANG_TPU_SPEC_REQUEST_FEATURES keeps decode penalties on device, one "
            "row per request slot: set --max-running-requests."
        )
    logger.info(
        "Device penalty table: %d slots x %d vocab x 2 kinds, %.1f MB",
        pool_rows,
        vocab_size,
        2 * pool_rows * vocab_size * 4 / 1e6,
    )
    return pool_rows, vocab_size


class DevicePenaltyTable:
    """Additive and scaling penalty rows on device, by req pool slot."""

    def __init__(self, *, num_slots: int, vocab_size: int, device: torch.device):
        self.vocab_size = vocab_size
        self.device = device
        # Filled on the host and uploaded: the writes and gathers then always see
        # a plain device buffer, never a pending fill.
        self.additive = torch.zeros((num_slots, vocab_size)).to(device)
        self.scaling = torch.ones((num_slots, vocab_size)).to(device)
        # Slot -> the admitted request (Req) whose row the slot holds. Weak: a
        # finished request's slot then reads as unowned. Not the rid, which a
        # client may reuse for a new request.
        self._owner: dict[int, weakref.ref] = {}
        self._pin = is_pin_memory_available(device)

    def sync(
        self,
        *,
        orchestrator: BatchedPenalizerOrchestrator,
        reqs: Sequence,
        slots: Sequence[int],
        new_tokens: dict[int, list[int]],
        crossed_min: set[int],
    ) -> None:
        """Bring the batch's slots up to date with its host penalizer state.

        new_tokens: batch row -> tokens fed to the host state this step;
        crossed_min: rows whose min_new_tokens just stopped applying.
        """
        penalized = penalized_rows(orchestrator)
        entry_slots, entry_tokens, additive_vals, scaling_vals = [], [], [], []
        for row, (req, slot) in enumerate(zip(reqs, slots, strict=True)):
            assert slot != 0, "slot 0 pads the batch and must stay neutral"
            owner = self._owner.get(slot)
            if owner is None or owner() is not req or row in crossed_min:
                self._write_row(slot, *row_snapshots(orchestrator, row))
                self._owner[slot] = weakref.ref(req)
                continue
            tokens = new_tokens.get(row)
            if not tokens or row not in penalized:
                continue
            ids = torch.tensor(sorted(set(tokens)), dtype=torch.int64)
            additive, scaling = entry_values(orchestrator, row, ids)
            entry_slots.append(torch.full_like(ids, slot))
            entry_tokens.append(ids)
            additive_vals.append(additive)
            scaling_vals.append(scaling)
        if entry_slots:
            flat = torch.cat(entry_slots) * self.vocab_size + torch.cat(entry_tokens)
            self._write_entries(flat, torch.cat(additive_vals), torch.cat(scaling_vals))

    def gather(
        self, slots: torch.Tensor, *, additive: bool, scaling: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The [pbs, V] rows of the batch bucket's slots, of the kinds asked for."""
        return (
            gather_penalty_rows(self.additive, slots) if additive else None,
            gather_penalty_rows(self.scaling, slots) if scaling else None,
        )

    def warmup(self, *, buckets: Sequence[int]) -> None:
        """The gathers per batch bucket, and the row and entry writes.

        Compiled without running: the writes are functional programs, so the
        table's state cannot select another program than the one warmed (an
        in-place index_copy_ ran as a different program on its first write after
        the warmup's than on the warmup's own).
        """
        for pbs in buckets:
            slots = torch.zeros((pbs,), dtype=torch.int64).to(self.device)
            warmup_compiled_op(gather_penalty_rows, self.additive, slots)
        # Inputs come through the serving uploads (pinned H2D), which warms those.
        slot = self._upload(torch.zeros((1,), dtype=torch.int64))
        row = self._upload(torch.zeros((1, self.vocab_size)))
        entries = {
            size: (
                self._upload(torch.zeros((size,), dtype=torch.int64)),
                self._upload(torch.zeros((size,))),
            )
            for size in ENTRY_BUCKETS
        }
        for table in (self.additive, self.scaling):
            warmup_compiled_op(write_penalty_rows, table, slot, row)
            for index, values in entries.values():
                warmup_compiled_op(write_penalty_entries, table, index, values)

    def _upload(self, value: torch.Tensor) -> torch.Tensor:
        # Pinned: a pageable H2D is its own program per shape.
        host = torch.empty(value.shape, dtype=value.dtype, pin_memory=self._pin)
        host.copy_(value)
        return host.to(self.device, non_blocking=True)

    def _write_row(self, slot: int, additive: torch.Tensor, scaling: torch.Tensor):
        index = self._upload(torch.tensor([slot], dtype=torch.int64))
        self.additive = write_penalty_rows(
            self.additive, index, self._upload(additive[None])
        )
        self.scaling = write_penalty_rows(
            self.scaling, index, self._upload(scaling[None])
        )

    def _write_entries(
        self, flat: torch.Tensor, additive: torch.Tensor, scaling: torch.Tensor
    ) -> None:
        """table.view(-1)[flat] = values, in warmed entry-count buckets."""
        step = ENTRY_BUCKETS[-1]
        for start in range(0, flat.shape[0], step):
            chunk = slice(start, start + step)
            n = flat[chunk].shape[0]
            size = next(b for b in ENTRY_BUCKETS if b >= n)
            # Padding writes slot 0, entry 0 with its neutral value.
            index = torch.zeros((size,), dtype=torch.int64)
            index[:n] = flat[chunk]
            add = torch.zeros((size,), dtype=torch.float32)
            add[:n] = additive[chunk]
            scale = torch.ones((size,), dtype=torch.float32)
            scale[:n] = scaling[chunk]
            index = self._upload(index)
            self.additive = write_penalty_entries(
                self.additive, index, self._upload(add)
            )
            self.scaling = write_penalty_entries(
                self.scaling, index, self._upload(scale)
            )


_TABLE: DevicePenaltyTable | None = None


def register_device_penalty_table(table: DevicePenaltyTable | None) -> None:
    global _TABLE
    _TABLE = table


def device_penalty_table() -> DevicePenaltyTable | None:
    """The worker's table under SGLANG_TPU_SPEC_REQUEST_FEATURES, else None."""
    return _TABLE
