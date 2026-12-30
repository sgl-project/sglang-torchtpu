# SPDX-License-Identifier: Apache-2.0
"""Host-side batch-composition statistics for TPU profiling spans and JSONL logs.

Kept outside ``sglang_tpu.hooks`` so compilation and auto-profile modules can
share target-policy and ``batch_id`` state without importing
``sglang_tpu/hooks/__init__.py`` (which eagerly imports model-specific hook
modules).
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Optional

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

# Process-local target compile policy (one target model per worker process) and
# bounded FIFO queue of scheduler-assigned (batch_id, stats_path) entries for
# the worker step-span hook (FIFO keeps IDs aligned even when overlap scheduling
# queues batch N+1 before batch N enters ModelRunner.forward).
_target_compile_policy: Any = None
_active_steps: deque[tuple[int, Optional[Path]]] = deque(maxlen=64)


def set_target_compile_policy(policy: Any) -> None:
    """Register the worker's target ``DecoderTpuCompilePolicy`` for bucket lookup.

    Assumes one target model per worker process.
    """
    global _target_compile_policy
    _target_compile_policy = policy


def enqueue_active_step(batch_id: int, stats_path: Optional[Path] = None) -> None:
    """Enqueue scheduler ``(batch_id, stats_path)`` for the next target forward span."""
    _active_steps.append((batch_id, stats_path))


def clear_active_steps() -> None:
    """Drop any pending scheduler step entries (e.g. on profile stop)."""
    _active_steps.clear()


def consume_active_step() -> Optional[tuple[int, Optional[Path]]]:
    """Pop the oldest scheduler-supplied ``(batch_id, stats_path)`` entry."""
    return _active_steps.popleft() if _active_steps else None


def write_batch_stats_line(stats_path: Path, stats: dict[str, Any]) -> None:
    """Append one JSONL batch-composition stats row to ``stats_path``."""
    try:
        with stats_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(stats) + "\n")
    except Exception:
        logger.warning("Failed to write batch composition stats", exc_info=True)


def _as_cpu_int_list(values: Any) -> Optional[list[int]]:
    """Convert a host sequence or CPU tensor to ``list[int]`` without D2H sync."""
    if values is None:
        return None
    if isinstance(values, torch.Tensor):
        if values.device.type != "cpu":
            return None
        return [int(x) for x in values.tolist()]
    return [int(x) for x in values]


def _verify_tokens_per_req(spec_info: Any) -> int:
    """Return the positive speculative verify width per request, defaulting to 1."""
    for attr in ("num_tokens_per_req", "draft_token_num"):
        val = getattr(spec_info, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return 1


def _extract_live_verify_seq_lens(batch: Any) -> Optional[list[int]]:
    """Return live (non-padded) KV lengths for a ``TARGET_VERIFY`` batch.

    ``TpuSpecWorker._build_verify_batch`` zero-pads ``ForwardBatch.seq_lens_cpu``
    to ``padded_bs``; prefer ``spec_info.live_seq_lens_cpu`` when present, else
    filter out zero-padded rows.
    """
    spec_info = getattr(batch, "spec_info", None)
    live = _as_cpu_int_list(getattr(spec_info, "live_seq_lens_cpu", None))
    if live:
        return live
    seq_lens = _as_cpu_int_list(getattr(batch, "seq_lens_cpu", None))
    if seq_lens:
        non_zero = [s for s in seq_lens if s > 0]
        if non_zero:
            return non_zero
    return None


def _extract_min_kv_len(batch: Any, mode: Any) -> int:
    if mode is not None and mode.is_target_verify():
        live = _extract_live_verify_seq_lens(batch)
        return min(live) if live else 0

    seq_lens = _as_cpu_int_list(getattr(batch, "seq_lens_cpu", None))
    if mode is not None and mode.is_decode() and seq_lens:
        return min(seq_lens)

    # For EXTEND and MIXED, read prefix + extend lengths first: on a MIXED
    # ScheduleBatch, seq_lens_cpu covers only the prefill subset while
    # prefix_lens/extend_lens include all prefill + running decode requests.
    ext_prefix = _as_cpu_int_list(
        getattr(batch, "extend_prefix_lens_cpu", None)
    ) or _as_cpu_int_list(getattr(batch, "prefix_lens", None))
    ext_seq = _as_cpu_int_list(
        getattr(batch, "extend_seq_lens_cpu", None)
    ) or _as_cpu_int_list(getattr(batch, "extend_lens", None))
    if ext_prefix and ext_seq:
        return min(p + q for p, q in zip(ext_prefix, ext_seq))

    return min(seq_lens) if seq_lens else 0


def _determine_phase(num_prefill_tokens: int, num_decode_tokens: int) -> str:
    if num_prefill_tokens > 0 and num_decode_tokens == 0:
        return "PREFILL_ONLY"
    if num_decode_tokens > 0 and num_prefill_tokens == 0:
        return "DECODE_ONLY"
    if num_prefill_tokens > 0 and num_decode_tokens > 0:
        return "MIXED"
    return "UNKNOWN"


def _compute_padded_num_tokens(
    batch: Any,
    policy: Any,
    total_tokens: int,
    num_reqs: int,
    verify_width: Optional[int] = None,
) -> int:
    """Return the padded token bucket matching ``CompiledForwardShim``."""
    if total_tokens <= 0 or policy is None:
        return total_tokens
    t_bucketer = getattr(policy, "t_bucketer", None)
    b_bucketer = getattr(policy, "b_bucketer", None)
    mode = getattr(batch, "forward_mode", None)
    if t_bucketer is None or b_bucketer is None or mode is None:
        return total_tokens

    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang_tpu.compilation.compiled_forward_shim import (
        _dp_attn_select_bucket_shape,
        forward_pad_shape,
        speculative_tokens_per_req,
    )

    try:
        if is_dp_attention_enabled():
            # Match _dp_attn_compute_padding: ForwardBatch.global_num_tokens_cpu
            # is already scaled by verify width on DP spec verify.
            counts = _as_cpu_int_list(getattr(batch, "global_num_tokens_cpu", None))
            max_tokens = max(max(counts), total_tokens) if counts else total_tokens
            pad_t, _ = _dp_attn_select_bucket_shape(
                batch, t_bucketer, b_bucketer, max_tokens, total_tokens, num_reqs
            )
            return pad_t
        tokens_per_req = (
            verify_width
            if mode.is_target_verify()
            else speculative_tokens_per_req(mode, getattr(batch, "spec_info", None))
        )
        pad_t, _ = forward_pad_shape(
            mode,
            total_tokens,
            num_reqs,
            tokens_per_req,
            t_bucketer,
            b_bucketer,
            getattr(policy, "extend_bs", None),
        )
        return pad_t
    except (AssertionError, ValueError):
        return total_tokens


def get_batch_composition_stats(
    batch: Any,
    batch_id: Optional[int] = None,
) -> dict[str, Any]:
    """Compute host-side batch composition statistics without D2H transfers."""
    mode = getattr(batch, "forward_mode", None)
    raw_bs = getattr(batch, "batch_size", 0)
    bs = raw_bs() if callable(raw_bs) else raw_bs
    num_reqs = bs if isinstance(bs, int) else 0
    num_prefill_tokens = 0
    num_decode_tokens = 0
    verify_width: Optional[int] = None

    ext_seq = _as_cpu_int_list(getattr(batch, "extend_seq_lens_cpu", None))
    if ext_seq is None:
        ext_seq = _as_cpu_int_list(getattr(batch, "extend_lens", None))
    if mode is not None and mode.is_target_verify():
        # Speculative verify is decode-like with a fixed positive width per live
        # request; ForwardBatch.batch_size may be padded to padded_bs.
        live_seq_lens = _extract_live_verify_seq_lens(batch)
        if live_seq_lens is not None:
            num_reqs = len(live_seq_lens)
        verify_width = _verify_tokens_per_req(getattr(batch, "spec_info", None))
        num_decode_tokens = num_reqs * verify_width
    elif mode is not None and mode.is_decode():
        num_decode_tokens = num_reqs
    elif mode is not None and mode == ForwardMode.MIXED and ext_seq is not None:
        # In MIXED batches, per-request extend lengths of 1 correspond to
        # decode requests (or 1-token prefill chunks after a prefix-cache hit).
        for q in ext_seq:
            if q == 1:
                num_decode_tokens += 1
            else:
                num_prefill_tokens += q
    elif mode is not None and mode.is_prefill():
        ext_num = getattr(batch, "extend_num_tokens", None)
        if ext_num is not None:
            num_prefill_tokens = int(ext_num)
        elif ext_seq is not None:
            num_prefill_tokens = sum(ext_seq)
        else:
            num_prefill_tokens = num_reqs

    total_tokens = num_prefill_tokens + num_decode_tokens
    # CompiledForwardShim buckets from ForwardBatch.seq_lens.shape[0]
    # (= batch_size, already padded_bs under TARGET_VERIFY), not live_bs.
    pad_bs = bs if isinstance(bs, int) else num_reqs
    padded_tokens = _compute_padded_num_tokens(
        batch,
        _target_compile_policy,
        total_tokens,
        pad_bs,
        verify_width=verify_width,
    )

    stats: dict[str, Any] = {
        "num_reqs": num_reqs,
        "num_prefill_tokens": num_prefill_tokens,
        "num_decode_tokens": num_decode_tokens,
        "phase": _determine_phase(num_prefill_tokens, num_decode_tokens),
    }
    if batch_id is not None:
        stats["batch_id"] = batch_id
    stats["total_num_scheduled_tokens"] = total_tokens
    stats["padded_total_num_scheduled_tokens"] = padded_tokens
    stats["min_kv_len"] = _extract_min_kv_len(batch, mode)
    return stats
