# SPDX-License-Identifier: Apache-2.0
"""Attach batch-composition TraceMe metadata to per-step profiler spans.

Why: Upstream ``step[...]`` spans report batch size and extend token count,
     but TPU performance analysis also needs prefill/decode token splits,
     phase classification, padded bucket token count, minimum KV length, and
     a ``batch_id`` that joins 1:1 with auto-profile batch stats JSONL rows.
How: AFTER ``sglang.srt.observability.profile_utils.build_step_span_name``;
     no-op when ``is_draft_worker=True`` or ``torch.autograd._profiler_enabled()``
     is False, otherwise computes stats from ``ForwardBatch``, writes the
     matching JSONL row when an auto-profile step path is active, and appends
     ``#num_reqs=...,phase=...,...#`` (omitting ``batch_id`` when not
     scheduler-sourced and deduplicating keys in any existing ``#...#`` block).
Upstream PR or issue: none (TraceMe metadata syntax and TPU bucket metrics).
Remove when: core exposes a platform hook for step-span metadata.
"""

from __future__ import annotations

from typing import Any

import torch

from sglang_tpu.profile_batch_stats import (
    consume_active_step,
    get_batch_composition_stats,
    write_batch_stats_line,
)
from sglang_tpu.profile_metadata import append_span_metadata


def append_batch_stats_to_step_span(
    result: str,
    forward_batch: Any,
    *args: Any,
    **kwargs: Any,
) -> str:
    """AFTER hook on ``build_step_span_name`` to embed batch composition stats."""
    if kwargs.get("is_draft_worker", False) or not torch.autograd._profiler_enabled():
        return result
    step = consume_active_step()
    batch_id, stats_path = step if step is not None else (None, None)
    stats = get_batch_composition_stats(forward_batch, batch_id=batch_id)
    if stats_path is not None:
        write_batch_stats_line(stats_path, stats)
    metadata = {
        ("min_kv_length" if k == "min_kv_len" else k): v for k, v in stats.items()
    }
    return append_span_metadata(result, metadata)
