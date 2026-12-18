"""Host-side helpers shared by every TpuSpecWorker algorithm."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from sglang.srt.utils.device import is_pin_memory_available
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.envs import host3_fast_enabled, host_ceiling_cut_flag

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
_EAGER_INT32_LOGGED: set[bool] = set()


def eager_int32() -> bool:
    """SGLANG_TPU_DSV41_EAGER_INT32_INPUTS: the spec worker's device integer
    tensors are int32 (each s64 tensor crossing a TPU program boundary costs
    X64 split / combine custom calls). Logged once per value."""
    used = bool(tpu_envs.SGLANG_TPU_DSV41_EAGER_INT32_INPUTS.get())
    if used not in _EAGER_INT32_LOGGED:
        _EAGER_INT32_LOGGED.add(used)
        logger.info("[dsv41] site=eager_int32_inputs used=%s", used)
    return used


def spec_int_dtype() -> torch.dtype:
    """Dtype of the spec worker's device integer tensors: int32 under
    SGLANG_TPU_DSV41_EAGER_INT32_INPUTS, else int64."""
    return torch.int32 if eager_int32() else torch.int64


def check_int32_limits(**limits: int) -> None:
    """Raise unless every named bound fits int32 (the worker's init check of the
    largest value each int32 tensor can hold)."""
    for name, value in limits.items():
        if not INT32_MIN <= int(value) <= INT32_MAX:
            raise ValueError(
                f"SGLANG_TPU_DSV41_EAGER_INT32_INPUTS: {name}={value} exceeds int32"
            )


def to_int32_checked(rows_cpu: torch.Tensor) -> torch.Tensor:
    """Host integer rows as int32, raising if any value would not round-trip."""
    if rows_cpu.dtype == torch.int32:
        return rows_cpu
    if rows_cpu.numel():
        low, high = torch.aminmax(rows_cpu)
        if int(low) < INT32_MIN or int(high) > INT32_MAX:
            raise ValueError(f"int32 upload out of range: [{int(low)}, {int(high)}]")
    return rows_cpu.to(torch.int32)


def prompt_positions(*, prefix_lens: list[int], extend_lens: list[int]) -> torch.Tensor:
    """CPU [sum(extend_lens)] positions prefix_len .. prefix_len + extend_len - 1 per request."""
    assert len(prefix_lens) == len(extend_lens), (len(prefix_lens), len(extend_lens))
    extend = torch.tensor(extend_lens, dtype=torch.int64)
    starts = torch.repeat_interleave(
        torch.tensor(prefix_lens, dtype=torch.int64), extend
    )
    row_starts = torch.repeat_interleave(torch.cumsum(extend, 0) - extend, extend)
    return starts + torch.arange(int(extend.sum())) - row_starts


def pad_rows(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    """Zero-pad dim 0 up to rows (a compile bucket); identity when already there."""
    pad = rows - tensor.shape[0]
    assert pad >= 0, (tensor.shape, rows)
    if pad == 0:
        return tensor
    return torch.nn.functional.pad(tensor, [0, 0] * (tensor.dim() - 1) + [0, pad])


def padded_h2d(
    rows_cpu: torch.Tensor, rows: int, device: str, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Zero-pad host rows to rows (a batch bucket) in pinned memory, then upload.
    dtype int32 range-checks the rows on the host first (to_int32_checked)."""
    if dtype == torch.int32:
        rows_cpu = to_int32_checked(rows_cpu)
    padded = torch.zeros(
        (rows, *rows_cpu.shape[1:]),
        dtype=rows_cpu.dtype if dtype is None else dtype,
        pin_memory=is_pin_memory_available(device),
    )
    padded[: rows_cpu.shape[0]] = rows_cpu
    return padded.to(device, non_blocking=True)


_NUMPY_DTYPES = (torch.int32, torch.int64)
_WINDOW_NUMPY_STAGE: list[bool] = []
# 2-slot pre-allocated pinned host staging ring keyed by
# (rows, cols, dtype, device_str, pin_memory) -> [slot0, slot1, next_idx].
_PINNED_STAGE_RING: dict[tuple, list] = {}
# HOST3_FAST ring: keyed by (rows, cols, dtype, device_str) ->
# [(buf0, np0, last_bs0), (buf1, np1, last_bs1), next_idx] with cached numpy views
# and pre-zeroed padding tails (zero .numpy() wrapper allocs per step).
_HOST3_STAGE_RING: dict[tuple, list] = {}
_PIN_AVAIL_CACHE: dict[str, tuple[bool, bool]] = {}
_PINNED_STAGE_RING_MAX = 16


def _slot_carry_cut_enabled() -> bool:
    return host_ceiling_cut_flag(tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SLOT_CARRY)


def _device_pin_info(device: Any) -> tuple[str, bool, bool]:
    """Return ``(dev_str, is_cpu, pin_memory)`` cached per device string."""
    dev_str = device if type(device) is str else str(device)
    cached = _PIN_AVAIL_CACHE.get(dev_str)
    if cached is None:
        is_cpu = torch.device(dev_str).type == "cpu"
        pin_mem = is_pin_memory_available(device)
        cached = (is_cpu, pin_mem)
        _PIN_AVAIL_CACHE[dev_str] = cached
    return dev_str, cached[0], cached[1]


def _acquire_host3_staging(
    rows: int, cols: int, dtype: torch.dtype, dev_str: str, pin_memory: bool
) -> tuple[torch.Tensor, np.ndarray, list]:
    """Return ``(buf, buf_np, slot_meta)`` from the 2-slot HOST3_FAST staging ring."""
    key = (rows, cols, dtype, dev_str, pin_memory)
    entry = _HOST3_STAGE_RING.get(key)
    if entry is None:
        if len(_HOST3_STAGE_RING) >= _PINNED_STAGE_RING_MAX:
            _HOST3_STAGE_RING.clear()
        buf0 = torch.zeros((rows, cols), dtype=dtype, pin_memory=pin_memory)
        buf1 = torch.zeros((rows, cols), dtype=dtype, pin_memory=pin_memory)
        # slot_meta = [buf, buf_np, prev_bs]
        entry = [[buf0, buf0.numpy(), 0], [buf1, buf1.numpy(), 0], 0]
        _HOST3_STAGE_RING[key] = entry
    idx = entry[2]
    entry[2] = idx ^ 1
    slot = entry[idx]
    return slot[0], slot[1], slot


def _stage_window_numpy_fast(
    out: np.ndarray, rows: np.ndarray, column: np.ndarray, prev_bs: int
) -> int:
    """Bit-exact equivalent of ``_stage_window_numpy`` that avoids redundant
    padding-tail zeroing when the ring slot's tail is already zeroed."""
    if out.dtype == np.int32:
        if rows.dtype != np.int32 and rows.size:
            low = int(rows.min())
            high = int(rows.max())
            if low < INT32_MIN or high > INT32_MAX:
                raise ValueError(f"int32 upload out of range: [{low}, {high}]")
        if column.dtype != np.int32 and column.size:
            low = int(column.min())
            high = int(column.max())
            if low < INT32_MIN or high > INT32_MAX:
                raise ValueError(f"int32 upload out of range: [{low}, {high}]")
    bs = rows.shape[0]
    out[:bs, :-1] = rows
    out[:bs, -1] = column
    if bs < prev_bs:
        out[bs:prev_bs] = 0
    return bs


def _acquire_staging_buffer(
    rows: int, cols: int, dtype: torch.dtype, device_str: str, pin_memory: bool
) -> torch.Tensor:
    """Return the next slot from a 2-slot pre-allocated host staging ring."""
    key = (rows, cols, dtype, device_str, pin_memory)
    entry = _PINNED_STAGE_RING.get(key)
    if entry is None:
        if len(_PINNED_STAGE_RING) >= _PINNED_STAGE_RING_MAX:
            _PINNED_STAGE_RING.clear()
        buf0 = torch.empty((rows, cols), dtype=dtype, pin_memory=pin_memory)
        buf1 = torch.empty((rows, cols), dtype=dtype, pin_memory=pin_memory)
        entry = [buf0, buf1, 0]
        _PINNED_STAGE_RING[key] = entry
    idx = entry[2]
    entry[2] = idx ^ 1
    return entry[idx]


def _window_numpy_stage() -> bool:
    """SGLANG_TPU_DSV41_VERIFY_WINDOW_NUMPY_STAGE, read and logged once."""
    if not _WINDOW_NUMPY_STAGE:
        used = bool(tpu_envs.SGLANG_TPU_DSV41_VERIFY_WINDOW_NUMPY_STAGE.get())
        _WINDOW_NUMPY_STAGE.append(used)
        logger.info("[dsv41] site=verify_window_numpy_stage used=%s", used)
    return _WINDOW_NUMPY_STAGE[0]


def _stage_window_numpy(out: np.ndarray, rows: np.ndarray, column: np.ndarray) -> None:
    """padded_h2d_with_column's fill of the staging ``out`` [rows, C + 1]: ``rows``
    [bs, C] then ``column`` [bs] as the last column, cast to out's dtype, and zero
    padding rows. An int32 ``out`` raises as to_int32_checked would, first."""
    if out.dtype == np.int32:
        for part in (rows, column):
            if part.dtype != np.int32 and part.size:
                low, high = int(part.min()), int(part.max())
                if low < INT32_MIN or high > INT32_MAX:
                    raise ValueError(f"int32 upload out of range: [{low}, {high}]")
    bs = rows.shape[0]
    out[:bs, :-1] = rows
    out[:bs, -1] = column
    out[bs:] = 0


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
    host3 = host3_fast_enabled()
    use_ring = host3 or _slot_carry_cut_enabled()
    if (use_ring or _window_numpy_stage()) and dtype in _NUMPY_DTYPES:
        if host3:
            dev_str, is_cpu, pin_mem = _device_pin_info(device)
            if not is_cpu:
                padded, out_np, slot = _acquire_host3_staging(
                    rows, rows_cpu.shape[1] + 1, dtype, dev_str, pin_mem
                )
                slot[2] = _stage_window_numpy_fast(
                    out_np, rows_cpu.numpy(), column_cpu.numpy(), slot[2]
                )
                return padded.to(device, non_blocking=True)
            padded = torch.empty(
                (rows, rows_cpu.shape[1] + 1),
                dtype=dtype,
                pin_memory=pin_mem,
            )
            _stage_window_numpy(padded.numpy(), rows_cpu.numpy(), column_cpu.numpy())
            return padded.to(device, non_blocking=True)
        pin_mem = is_pin_memory_available(device)
        dev_str = str(device)
        # On CPU, .to("cpu") aliases the staging buffer itself, so only reuse
        # the 2-slot ring when uploading to a non-CPU accelerator device.
        if use_ring and torch.device(device).type != "cpu":
            padded = _acquire_staging_buffer(
                rows, rows_cpu.shape[1] + 1, dtype, dev_str, pin_mem
            )
        else:
            padded = torch.empty(
                (rows, rows_cpu.shape[1] + 1),
                dtype=dtype,
                pin_memory=pin_mem,
            )
        _stage_window_numpy(padded.numpy(), rows_cpu.numpy(), column_cpu.numpy())
        return padded.to(device, non_blocking=True)
    if dtype == torch.int32:
        # The committed-base column too: every value of the upload must fit.
        rows_cpu = to_int32_checked(rows_cpu)
        column_cpu = to_int32_checked(column_cpu)
    padded = torch.zeros(
        (rows, rows_cpu.shape[1] + 1),
        dtype=dtype,
        pin_memory=is_pin_memory_available(device),
    )
    padded[:bs, :-1] = rows_cpu
    padded[:bs, -1] = column_cpu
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
