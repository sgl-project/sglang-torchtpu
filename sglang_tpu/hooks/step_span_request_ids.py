# SPDX-License-Identifier: Apache-2.0
"""Attach request-ID TraceMe metadata to per-step profiler spans.

Why: Upstream ``step[...]`` spans only report batch-level aggregates; embedding
     ``Name#k1=v1,k2=v2#`` TraceMe metadata surfaces active ``ForwardBatch.rids``
     as structured event attributes in XProf Trace Viewer so tail latency and
     stragglers can be traced back to specific requests.
How: AFTER ``sglang.srt.observability.profile_utils.build_step_span_name``;
     no-op when ``is_draft_worker=True`` or ``torch.autograd._profiler_enabled()``
     is False, otherwise appends ``#num_rids=N,request_id1=...,...#``.
Upstream PR or issue: none (TraceMe metadata syntax for TPU profiling).
Remove when: core exposes a platform hook for step-span metadata.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from sglang_tpu.profile_metadata import append_span_metadata, clean_req_id


def extract_request_ids_for_tracing(
    rids: Sequence[Any] | None,
) -> dict[str, str]:
    """Convert ``ForwardBatch.rids`` into 1-indexed ``request_idN`` entries."""
    if not rids:
        return {}
    cleaned_ids = [
        cleaned for rid in rids if rid is not None and (cleaned := clean_req_id(rid))
    ]
    return {
        f"request_id{idx}": cleaned for idx, cleaned in enumerate(cleaned_ids, start=1)
    }


def append_request_ids_to_step_span(
    result: str,
    forward_batch: Any,
    *args: Any,
    **kwargs: Any,
) -> str:
    """AFTER hook on ``build_step_span_name`` to embed active request IDs."""
    if kwargs.get("is_draft_worker", False) or not torch.autograd._profiler_enabled():
        return result
    req_ids = extract_request_ids_for_tracing(getattr(forward_batch, "rids", None))
    if not req_ids:
        return result
    return append_span_metadata(
        result, {"num_rids": len(req_ids), **req_ids}, sanitize=False
    )
