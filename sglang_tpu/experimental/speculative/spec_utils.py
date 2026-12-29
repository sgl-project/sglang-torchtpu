"""Host-side helpers shared by every TpuSpecWorker algorithm."""

from __future__ import annotations

import contextlib
from collections import deque
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import torch

from sglang.srt.utils.device import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import MultimodalInputs, ScheduleBatch


def prompt_positions(*, prefix_lens: list[int], extend_lens: list[int]) -> torch.Tensor:
    """CPU [sum(extend_lens)] positions prefix_len .. prefix_len + extend_len - 1 per request."""
    assert len(prefix_lens) == len(extend_lens), (len(prefix_lens), len(extend_lens))
    extend = torch.tensor(extend_lens, dtype=torch.int64)
    starts = torch.repeat_interleave(
        torch.tensor(prefix_lens, dtype=torch.int64), extend
    )
    row_starts = torch.repeat_interleave(torch.cumsum(extend, 0) - extend, extend)
    return starts + torch.arange(int(extend.sum())) - row_starts


def prompt_mrope_positions(
    *,
    prefix_lens: list[int],
    extend_lens: list[int],
    multimodal_inputs: Sequence[MultimodalInputs | None],
) -> torch.Tensor:
    """CPU [3, sum(extend_lens)] (t, h, w) rope positions of the same prompt rows."""
    assert len(prefix_lens) == len(extend_lens) == len(multimodal_inputs)
    parts = []
    for prefix, extend, mm_input in zip(
        prefix_lens, extend_lens, multimodal_inputs, strict=True
    ):
        # Tokens the request's position table does not cover are text: their three
        # positions are the token index shifted by the request's delta.
        table = None if mm_input is None else mm_input.mrope_positions
        covered = (
            torch.empty((3, 0), dtype=torch.int64)
            if table is None
            else table[:, prefix : prefix + extend].to("cpu", torch.int64)
        )
        text = torch.arange(prefix + covered.shape[1], prefix + extend)
        parts += [covered, (text + mrope_delta(mm_input)).expand(3, -1)]
    return torch.cat(parts, dim=1)


def mrope_delta(mm_input: MultimodalInputs | None) -> int:
    """Rope position minus token index of the text after a request's media."""
    if mm_input is None or mm_input.mrope_position_delta is None:
        return 0
    return int(mm_input.mrope_position_delta.item())


def pad_rows(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    """Zero-pad dim 0 up to rows (a compile bucket); identity when already there."""
    pad = rows - tensor.shape[0]
    assert pad >= 0, (tensor.shape, rows)
    if pad == 0:
        return tensor
    return torch.nn.functional.pad(tensor, [0, 0] * (tensor.dim() - 1) + [0, pad])


# On TPU, is_pin_memory_available("tpu") is False, so the local `padded` CPU
# staging tensor allocated in padded_h2d() / padded_h2d_with_column() (e.g.
# verify_plan [pbs, 9] int64 on every decode step) is pageable
# (padded.is_pinned() == False).
# Keeping recent unpinned `padded` buffers alive in this 64-entry ring (~140 KB,
# >30 steps / ~300 ms vs ~0.13 ms H2D DMA) prevents Python from freeing/reusing
# the host memory before the async DMA completes (the TorchTPU 0.3.0 UAF from
# #2438), without falling back to blocking H2D (which drains the entire queued
# TPU stream on torch_tpu and collapses step-to-step overlap).
_H2D_KEEPALIVE: deque[torch.Tensor] = deque(maxlen=64)

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def to_int32_checked(rows_cpu: torch.Tensor) -> torch.Tensor:
    """Host integer rows as int32, raising if any value would not round-trip."""
    if rows_cpu.dtype == torch.int32:
        return rows_cpu
    if rows_cpu.numel():
        low, high = torch.aminmax(rows_cpu)
        if int(low) < INT32_MIN or int(high) > INT32_MAX:
            raise ValueError(f"int32 upload out of range: [{int(low)}, {int(high)}]")
    return rows_cpu.to(torch.int32)


def padded_h2d(rows_cpu: torch.Tensor, rows: int, device: str) -> torch.Tensor:
    """Zero-pad host rows to a batch bucket and upload asynchronously."""
    padded = torch.zeros(
        (rows, *rows_cpu.shape[1:]),
        dtype=rows_cpu.dtype,
        pin_memory=is_pin_memory_available(device),
    )
    padded[: rows_cpu.shape[0]] = rows_cpu
    if not padded.is_pinned():
        _H2D_KEEPALIVE.append(padded)
    return padded.to(device, non_blocking=True)


def padded_h2d_with_column(
    rows_cpu: torch.Tensor,
    column_cpu: torch.Tensor,
    rows: int,
    device: str,
    dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    """padded_h2d of [rows_cpu | column_cpu[:, None]]: [bs, C] and [bs] host rows
    uploaded as one zero-padded [rows, C + 1] tensor of dtype (one H2D instead of
    two). Both parts are cast to dtype on the host, the dtype warmup builds the
    upload at: exact for int64; int32 range-checks both parts first."""
    bs = rows_cpu.shape[0]
    assert rows_cpu.dim() == 2 and column_cpu.shape == (bs,), (
        rows_cpu.shape,
        column_cpu.shape,
    )
    assert bs <= rows, (bs, rows)
    assert not rows_cpu.is_floating_point() and not column_cpu.is_floating_point()
    if dtype == torch.int32:
        # The trailing column too: every value of the upload must fit.
        rows_cpu = to_int32_checked(rows_cpu)
        column_cpu = to_int32_checked(column_cpu)
    padded = torch.zeros(
        (rows, rows_cpu.shape[1] + 1),
        dtype=dtype,
        pin_memory=is_pin_memory_available(device),
    )
    padded[:bs, :-1] = rows_cpu
    padded[:bs, -1] = column_cpu
    if not padded.is_pinned():
        _H2D_KEEPALIVE.append(padded)
    return padded.to(device, non_blocking=True)


@contextlib.contextmanager
def overridden_fields(
    batch: ScheduleBatch, **overrides: Any
) -> Iterator[ScheduleBatch]:
    """batch with overrides set, restored on exit."""
    live = {name: getattr(batch, name) for name in overrides}
    for name, value in overrides.items():
        setattr(batch, name, value)
    try:
        yield batch
    finally:
        for name, value in live.items():
            setattr(batch, name, value)
