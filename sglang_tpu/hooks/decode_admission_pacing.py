# SPDX-License-Identifier: Apache-2.0
"""Opt-in admission and preallocation pacing for disaggregated Decode on TPU.

Why: In long-context AgentX P/D workloads, Prefill releases waves of 7-12 ready
     requests simultaneously. Without pacing, Decode (1) preallocates 20+
     in-flight transfer requests at once, driving HBM usage above 90% and
     evicting active prefix cache, and (2) admits all ready prebuilt requests in
     one scheduler iteration, causing multi-second main-thread pauses that
     degrade p90 bottom interactivity.
How: Registers optional ``HookType.AROUND`` wrappers when configured (> 0):
     - ``SGLANG_TPU_DECODE_MAX_ADMIT_PER_STEP`` wraps
       ``SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch`` to clamp
       effective ``max_running_requests`` to ``curr_batch_size + limit`` for the
       duration of the call so at most ``limit`` new requests enter per step.
     - ``SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC`` wraps
       ``DecodePreallocQueue.move_preallocated`` with a budgeted proxy around
       ``req_to_metadata_buffer_idx_allocator`` so at most
       ``max(0, limit - len(dst) - len(waiting_queue))`` new requests are
       preallocated while still resolving pending handshakes and draining
       aborted requests.
     Zero hooks are registered when both env vars are unset or <= 0.
Upstream PR or issue: none (TPU P/D tail-latency pacing hook; candidate seam on
                      DecodePreallocQueue / SchedulerDisaggregationDecodeMixin).
Remove when: core disaggregated Decode exposes native admission and prealloc
             pacing knobs.
"""

from __future__ import annotations

from typing import Any, Callable

from sglang.srt.plugins.hook_registry import HookType
from sglang_tpu.envs import envs


class _BudgetedMetadataAllocator:
    """Delegating proxy that caps new allocations within one move_preallocated call."""

    def __init__(self, orig: Any, budget: int) -> None:
        self._orig = orig
        self._budget = max(0, int(budget))
        self._allocated = 0

    def available_size(self) -> int:
        remaining = self._budget - self._allocated
        if remaining <= 0:
            return 0
        return min(self._orig.available_size(), remaining)

    def alloc(self) -> Any:
        idx = self._orig.alloc()
        if idx is not None:
            self._allocated += 1
        return idx

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


def make_prebuilt_admit_pacer(limit: int) -> Callable[..., Any]:
    """Build an AROUND hook limiting prebuilt admissions per scheduler step."""
    max_admit = int(limit)

    def _pace_prebuilt_admit(
        original_fn: Callable[..., Any],
        self: Any,
        running_batch: Any,
        *args: Any,
        health_check_only: bool = False,
        **kwargs: Any,
    ) -> Any:
        if health_check_only or max_admit <= 0:
            return original_fn(
                self,
                running_batch,
                *args,
                health_check_only=health_check_only,
                **kwargs,
            )

        from sglang.srt.disaggregation.decode import finished_probe_count

        finished_probes = finished_probe_count(running_batch.reqs)
        if finished_probes is None:
            return original_fn(
                self,
                running_batch,
                *args,
                health_check_only=health_check_only,
                **kwargs,
            )

        orig_max = self.max_running_requests
        curr_bs = running_batch.batch_size() - finished_probes
        self.max_running_requests = min(orig_max, curr_bs + max_admit)
        try:
            return original_fn(
                self,
                running_batch,
                *args,
                health_check_only=health_check_only,
                **kwargs,
            )
        finally:
            self.max_running_requests = orig_max

    _pace_prebuilt_admit.__name__ = "pace_prebuilt_admit"
    return _pace_prebuilt_admit


def make_prealloc_inflight_cap(limit: int) -> Callable[..., Any]:
    """Build an AROUND hook capping transfer_queue + waiting_queue preallocs."""
    max_inflight = int(limit)

    def _cap_prealloc_inflight(
        original_fn: Callable[..., Any],
        self: Any,
        dst: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if max_inflight <= 0:
            return original_fn(self, dst, *args, **kwargs)

        inflight = len(dst) + len(self.scheduler.waiting_queue)
        budget = max(0, max_inflight - inflight)
        orig_allocator = self.req_to_metadata_buffer_idx_allocator
        self.req_to_metadata_buffer_idx_allocator = _BudgetedMetadataAllocator(
            orig_allocator, budget
        )
        try:
            return original_fn(self, dst, *args, **kwargs)
        finally:
            self.req_to_metadata_buffer_idx_allocator = orig_allocator

    _cap_prealloc_inflight.__name__ = "cap_prealloc_inflight"
    return _cap_prealloc_inflight


def hook_specs(
    *,
    max_admit_per_step: int | None = None,
    max_inflight_prealloc: int | None = None,
) -> list[tuple[str, Any, HookType]]:
    """Return enabled AROUND pacing hook specs."""
    admit_limit = (
        envs.SGLANG_TPU_DECODE_MAX_ADMIT_PER_STEP.get()
        if max_admit_per_step is None
        else int(max_admit_per_step)
    )
    prealloc_limit = (
        envs.SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC.get()
        if max_inflight_prealloc is None
        else int(max_inflight_prealloc)
    )
    specs: list[tuple[str, Any, HookType]] = []
    if admit_limit > 0:
        specs.append(
            (
                "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch",
                make_prebuilt_admit_pacer(admit_limit),
                HookType.AROUND,
            )
        )
    if prealloc_limit > 0:
        specs.append(
            (
                "sglang.srt.disaggregation.decode.DecodePreallocQueue.move_preallocated",
                make_prealloc_inflight_cap(prealloc_limit),
                HookType.AROUND,
            )
        )
    return specs
