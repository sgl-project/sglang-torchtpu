# SPDX-License-Identifier: Apache-2.0
"""Host-input memo of a spec step (SGLANG_TPU_SPEC_HOST_INPUT_MEMO).

A decode step asks for the same host values of its TpuSpecVerifyInput several
times: the KV length bound once per slot-table build (draft, verify), the KV
lengths after the draft block and after the verify rows, and the draft's
per-row prefix lengths. Each answer ran a few torch ops on the [bs] host
lengths. With the memo the step reads the lengths once, as Python ints, and
answers from them:
- the int answers (bounds, sums, prefix lists) come from the cached ints;
- every tensor answer is a new tensor built from them, never a cached one, so
  no consumer shares storage with another or with the memo.

The memo lives for one step (TpuSpecWorker.step / _forward_idle_step) and only
answers for that step's verify input. Every answer re-reads the lengths
(tolist, well under a microsecond for a bucket) and compares them with the
cached ints, so any write during the step, through torch or a NumPy view, drops
the memo for the rest of the step and the callers recompute, as with the memo off.

The sampled-row filter flags (_check_supported every step, _bucket_state on a
composition change) are kept across steps keyed by the values (and dtypes) of
the host top_ks / top_ps / min_ps and vocab_size: the flags are a pure function
of those, so a hit is exact whatever wrote the tensors. No tensor is retained.

Host only: the memo replaces CPU tensor ops and touches no device tensor.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
from collections.abc import Callable, Iterator
from typing import Any

import torch

from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

_LOG_EVERY = 4096


class _Stats:
    __slots__ = ("steps", "served", "stale", "skip", "filter_hit", "filter_miss")

    def __init__(self) -> None:
        self.steps = self.served = self.stale = self.skip = 0
        self.filter_hit = self.filter_miss = 0


_stats = _Stats()


class _StepMemo:
    """The step's host lengths as ints, and answers derived from them."""

    __slots__ = ("verify_input", "seq", "values", "_kv")

    def __init__(self, verify_input: Any) -> None:
        self.verify_input = verify_input
        self.seq = verify_input.seq_lens_cpu
        self.values: list[int] | None = None
        self._kv: dict[int, tuple[list[int], int]] = {}

    def kv_lens(self, num_rows: int) -> tuple[list[int], int]:
        hit = self._kv.get(num_rows)
        if hit is None:
            add = num_rows + self.verify_input.host_len_slack
            lens = [v + add for v in self.values]
            hit = self._kv[num_rows] = (lens, sum(lens))
        return hit


# Per execution context (thread / task): two step scopes on different threads never see
# each other's memo, and a scope's exit restores exactly what it replaced (token reset).
_active: contextvars.ContextVar[_StepMemo | None] = contextvars.ContextVar(
    "spec_host_input_memo_active", default=None
)


def _eligible(verify_input: Any) -> bool:
    seq = verify_input.seq_lens_cpu
    return (
        isinstance(seq, torch.Tensor)
        and seq.device.type == "cpu"
        and seq.dtype == torch.int64
        and seq.dim() == 1
    )


@contextlib.contextmanager
def step_scope(verify_input: Any) -> Iterator[None]:
    """Memoize verify_input's host answers for one spec step; a no-op with the env off."""
    if not tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.get():
        yield
        return
    if _eligible(verify_input):
        token = _active.set(_StepMemo(verify_input))
    else:
        token = _active.set(None)
        _stats.skip += 1
    _stats.steps += 1
    try:
        yield
    finally:
        _active.reset(token)
        if _stats.steps == 1 or _stats.steps % _LOG_EVERY == 0:
            logger.info(
                "[TPU] site=spec_host_input_memo used=%s steps=%d served=%d "
                "stale=%d skip=%d filter_hit=%d filter_miss=%d",
                _stats.served > 0,
                _stats.steps,
                _stats.served,
                _stats.stale,
                _stats.skip,
                _stats.filter_hit,
                _stats.filter_miss,
            )


def _memo(verify_input: Any) -> _StepMemo | None:
    memo = _active.get()
    if memo is None or memo.verify_input is not verify_input:
        return None
    seq = verify_input.seq_lens_cpu
    # The same tensor, still eligible (dtype / rank / device: a .data or resize_
    # swap keeps the identity), holding the same values.
    values = seq.tolist() if seq is memo.seq and _eligible(verify_input) else None
    if memo.values is None and values is not None:
        memo.values = values
    elif values is None or values != memo.values:
        # Written during the step: recompute from the tensor from now on.
        _active.set(None)
        _stats.stale += 1
        logger.error(
            "[TPU] site=spec_host_input_memo stale: host seq_lens written during "
            "the step; memo dropped for this step"
        )
        return None
    _stats.served += 1
    return memo


def kv_lens_after_rows(
    verify_input: Any, num_rows: int, padded_rows: int | None
) -> tuple[torch.Tensor, int] | None:
    """TpuSpecVerifyInput.(padded_)kv_lens_after_rows from the memo; None without one.

    The tensor is new on every call: int64, contiguous, zero rows up to padded_rows.
    """
    memo = _memo(verify_input)
    if memo is None:
        return None
    lens, total = memo.kv_lens(num_rows)
    if padded_rows is not None:
        pad = padded_rows - len(lens)
        assert pad >= 0, (len(lens), padded_rows)
        if pad:
            lens = lens + [0] * pad
    return torch.tensor(lens, dtype=torch.int64), total


def slot_kv_len_bound(verify_input: Any, window: int) -> int | None:
    """TpuSpecWorker._slot_kv_len_bound from the memo; None without one."""
    memo = _memo(verify_input)
    if memo is None:
        return None
    return max(memo.values, default=0) + window


def max_kv_len_after_rows(
    verify_input: Any, num_rows: int, padded_rows: int | None = None
) -> int | None:
    """Maximum padded KV length after ``num_rows`` as a Python int directly from
    the memo (zero CPU ``torch.tensor`` allocation for ``lean_row_plan``)."""
    memo = _memo(verify_input)
    if memo is None:
        return None
    lens, _ = memo.kv_lens(num_rows)
    if not lens:
        return 0 if padded_rows else None
    mx = max(lens)
    if padded_rows is not None and padded_rows > len(lens) and mx < 0:
        return 0
    return mx


def prefix_lens(verify_input: Any, offset: int) -> list[int] | None:
    """(verify_input.seq_lens_cpu + offset).tolist() from the memo; None without one."""
    memo = _memo(verify_input)
    if memo is None:
        return None
    return [v + offset for v in memo.values]


_filter_entry: tuple[tuple, dict[str, bool]] | None = None


def sampled_row_filters(
    sampling_info: Any, compute: Callable[[Any], dict[str, bool]]
) -> dict[str, bool]:
    """compute(sampling_info), reused while the host top_ks / top_ps / min_ps hold
    the same values and dtypes and vocab_size holds (the flags depend on nothing else)."""
    global _filter_entry
    if not tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.get():
        return compute(sampling_info)
    tensors = (sampling_info.top_ks, sampling_info.top_ps, sampling_info.min_ps)
    if not all(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in tensors):
        return compute(sampling_info)
    key = (
        compute,  # the flags are compute's; another compute never shares an entry
        sampling_info.vocab_size,
        tuple((t.dtype, tuple(t.shape)) for t in tensors),
        tuple(t.tolist() for t in tensors),
    )
    entry = _filter_entry
    if entry is not None and entry[0] == key:
        _stats.filter_hit += 1
        return dict(entry[1])
    result = compute(sampling_info)
    _stats.filter_miss += 1
    _filter_entry = (key, dict(result))
    return result


def reset() -> None:
    """Drop every memo and counter (tests)."""
    global _filter_entry, _stats
    _active.set(None)
    _filter_entry = None
    _stats = _Stats()


def stats() -> dict[str, int]:
    return {name: getattr(_stats, name) for name in _Stats.__slots__}
