# SPDX-License-Identifier: Apache-2.0
"""Opt-in wall-clock stall profiler for disaggregated Decode scheduler phases.

Why: Multi-second Decode freezes on TPU (e.g. 2-9s pauses between Decode batch
     logs while running requests > 0) occur across silent scheduler phases
     (DRAM offload victim landings, Raiden engine drains, prebuilt admission,
     radix checkpointing, or TPU result copy synchronization). Without
     phase-level timing, logs cannot separate host control-plane stalls from
     device stream waits.
How: When ``SGLANG_TPU_DECODE_STALL_LOG_MS > 0``, registers ``HookType.AROUND``
     timers on top-level disaggregated Decode scheduler loop phases and key
     offload/Raiden/admission/copy sub-phases, logging a WARNING line whenever
     a call exceeds the configured millisecond threshold. Zero hooks are
     registered when unset or <= 0.
Upstream PR or issue: none (TPU diagnostic hook).
Remove when: core scheduler stage metrics expose sub-phase stall logging on
             disaggregated decode queues and plugin offload paths.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

from sglang.srt.plugins.hook_registry import HookType
from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

# (phase_label, fully-qualified hook target) covering top-level disaggregated
# Decode loop stages and the silent plugin/core sub-phases suspected of stalls.
STALL_TARGETS: tuple[tuple[str, str], ...] = (
    # Top-level Decode scheduler loop stages
    ("ingest_requests", "sglang.srt.managers.scheduler.Scheduler.ingest_requests"),
    (
        "process_decode_queue",
        "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin.process_decode_queue",
    ),
    (
        "get_next_disagg_decode_batch",
        "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin.get_next_disagg_decode_batch_to_run",
    ),
    ("run_batch", "sglang.srt.managers.scheduler.Scheduler.run_batch"),
    (
        "process_batch_result",
        "sglang.srt.managers.scheduler.Scheduler.process_batch_result",
    ),
    # Disaggregated Decode queue & prebuilt admission sub-phases
    (
        "move_preallocated",
        "sglang.srt.disaggregation.decode.DecodePreallocQueue.move_preallocated",
    ),
    (
        "update_handshake_waiters",
        "sglang.srt.disaggregation.decode.DecodePreallocQueue._update_handshake_waiters",
    ),
    (
        "reclaim_prealloc",
        "sglang.srt.disaggregation.decode.DecodePreallocQueue._reclaim_prealloc_capacity",
    ),
    (
        "publish_destination",
        "sglang.srt.disaggregation.decode.DecodePreallocQueue._publish_destination",
    ),
    (
        "publish_pending_destinations",
        "sglang.srt.disaggregation.decode.DecodePreallocQueue.publish_pending_destinations",
    ),
    (
        "move_transferred",
        "sglang.srt.disaggregation.decode.DecodeTransferQueue.move_transferred_with_outcomes",
    ),
    (
        "publish_pending_metadata",
        "sglang.srt.disaggregation.decode.DecodeTransferQueue.publish_pending_metadata",
    ),
    (
        "resolve_deferred_releases",
        "sglang.srt.disaggregation.decode.DecodeTransferQueue.resolve_deferred_releases",
    ),
    (
        "get_new_prebuilt_batch",
        "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch",
    ),
    (
        "prepare_for_prebuilt",
        "sglang.srt.disaggregation.decode_schedule_batch_mixin.ScheduleBatchDisaggregationDecodeMixin.prepare_for_prebuilt",
    ),
    (
        "process_prebuilt",
        "sglang.srt.disaggregation.decode_schedule_batch_mixin.ScheduleBatchDisaggregationDecodeMixin.process_prebuilt",
    ),
    (
        "merge_batch",
        "sglang.srt.managers.schedule_batch.ScheduleBatch.merge_batch",
    ),
    (
        "filter_batch",
        "sglang.srt.managers.schedule_batch.ScheduleBatch.filter_batch",
    ),
    (
        "pre_alloc",
        "sglang.srt.disaggregation.decode.DecodePreallocQueue._pre_alloc",
    ),
    (
        "radix_match_prefix",
        "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.match_prefix",
    ),
    (
        "radix_insert",
        "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.insert",
    ),
    (
        "radix_evict",
        "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.evict_for_alloc",
    ),
    (
        "radix_checkpoint",
        "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.checkpoint",
    ),
    # TPU plugin sub-phases: DFlash2 seeding, DRAM offload, Raiden, result copy
    (
        "seed_dflash2_mk",
        "sglang_tpu.experimental.speculative.block_spec_worker.TpuBlockSpecWorker.seed_dflash2_megakernel_from_pd",
    ),
    (
        "victim_admit",
        "sglang_tpu.disaggregation.decode_dram_offload.decode_dram_victim_receiver.DecodeDramVictimReceiver._admit_agreed_pushes",
    ),
    (
        "victim_finish",
        "sglang_tpu.disaggregation.decode_dram_offload.decode_dram_victim_receiver.DecodeDramVictimReceiver.finish_agreed_landings",
    ),
    (
        "offer_host_prefix",
        "sglang_tpu.disaggregation.decode_dram_offload.decode_dram_prefix_offerer.DecodeDramPrefixOfferer.offer_host_prefix",
    ),
    (
        "settle_offers",
        "sglang_tpu.disaggregation.decode_dram_offload.decode_dram_prefix_offerer.DecodeDramPrefixOfferer.settle_offers",
    ),
    (
        "raiden_host_start_read",
        "sglang_tpu.raiden_transfer.RaidenKVTransfer.start_read",
    ),
    (
        "raiden_host_poll_transfer",
        "sglang_tpu.raiden_transfer.RaidenKVTransfer.poll_transfer",
    ),
    (
        "raiden_drain_engine",
        "sglang_tpu.disaggregation.raiden.conn.RaidenKVManager._drain_engine",
    ),
    (
        "raiden_pipeline_poll",
        "sglang_tpu.disaggregation.raiden.pool_transfer.RaidenPoolTransfer.poll",
    ),
    (
        "copy_done_sync",
        "sglang_tpu.result_copy_worker.TpuAsyncCopyEvent.synchronize",
    ),
)


# Parent phases that accumulate direct-child durations in a thread-local stack
# and append `breakdown=child1:xx.x,child2:yy.y` whenever the parent crosses
# threshold_ms. Eliminates blind spots when several sub-threshold children sum
# past threshold_ms without logging individual warnings.
_BREAKDOWN_PARENTS = frozenset({"process_decode_queue", "move_preallocated"})
_MIN_BREAKDOWN_S = 0.0001  # Omit sub-0.1ms noise from breakdown logs.
_TLS = threading.local()


def _breakdown_stack() -> list[dict[str, float]]:
    stack = getattr(_TLS, "stack", None)
    if stack is None:
        stack = []
        _TLS.stack = stack
    return stack


def _format_breakdown(frame: dict[str, float]) -> str:
    parts = [
        f"{name}:{sec * 1000.0:.1f}"
        for name, sec in sorted(frame.items(), key=lambda kv: (-kv[1], kv[0]))
        if sec >= _MIN_BREAKDOWN_S
    ]
    return ",".join(parts)


def make_stall_timer(
    phase: str,
    threshold_ms: float,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> Callable[..., Any]:
    """Build a HookType.AROUND wrapper that logs calls exceeding ``threshold_ms``."""
    threshold_s = float(threshold_ms) / 1000.0
    track_children = phase in _BREAKDOWN_PARENTS

    def _timed(original_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        frame: dict[str, float] | None = None
        stack: list[dict[str, float]] | None = None
        if track_children:
            stack = _breakdown_stack()
            frame = {}
            stack.append(frame)
        t0 = clock()
        try:
            return original_fn(*args, **kwargs)
        finally:
            dt = clock() - t0
            if track_children:
                assert stack is not None and frame is not None
                stack.pop()
                if stack:
                    stack[-1][phase] = stack[-1].get(phase, 0.0) + dt
            else:
                active_stack = getattr(_TLS, "stack", None)
                if active_stack:
                    active_stack[-1][phase] = active_stack[-1].get(phase, 0.0) + dt
            if dt >= threshold_s:
                breakdown = _format_breakdown(frame) if frame else ""
                if breakdown:
                    logger.warning(
                        "[decode-stall] phase=%s elapsed_ms=%.1f thread=%s breakdown=%s",
                        phase,
                        dt * 1000.0,
                        threading.current_thread().name,
                        breakdown,
                    )
                else:
                    logger.warning(
                        "[decode-stall] phase=%s elapsed_ms=%.1f thread=%s",
                        phase,
                        dt * 1000.0,
                        threading.current_thread().name,
                    )

    _timed.__name__ = f"stall_timer_{phase}"
    return _timed


def make_copy_done_stall_timer(
    threshold_ms: float,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> Callable[..., Any]:
    """Build an AROUND timer for ``TpuAsyncCopyEvent.synchronize`` that splits
    host copy-worker submission wait (``sub_ms``) from TPU event wait (``ev_ms``).
    """
    threshold_s = float(threshold_ms) / 1000.0

    def _timed_copy_done(
        original_fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        copy_event = args[0] if len(args) == 1 and not kwargs else None
        submitted = getattr(copy_event, "submitted", None)
        device_event = getattr(copy_event, "event", None)
        if submitted is None or device_event is None:
            t0 = clock()
            try:
                return original_fn(*args, **kwargs)
            finally:
                dt = clock() - t0
                if dt >= threshold_s:
                    logger.warning(
                        "[decode-stall] phase=copy_done_sync elapsed_ms=%.1f thread=%s",
                        dt * 1000.0,
                        threading.current_thread().name,
                    )
        t0 = clock()
        t1 = t0
        try:
            submitted.result()
            t1 = clock()
            return device_event.synchronize()
        finally:
            t2 = clock()
            if t1 == t0:
                t1 = t2
            dt = t2 - t0
            if dt >= threshold_s:
                logger.warning(
                    "[decode-stall] phase=copy_done_sync elapsed_ms=%.1f "
                    "sub_ms=%.1f ev_ms=%.1f thread=%s",
                    dt * 1000.0,
                    (t1 - t0) * 1000.0,
                    (t2 - t1) * 1000.0,
                    threading.current_thread().name,
                )

    _timed_copy_done.__name__ = "stall_timer_copy_done_sync"
    return _timed_copy_done


def hook_specs(
    threshold_ms: int | None = None,
) -> list[tuple[str, Any, HookType]]:
    """Return AROUND timer specs when stall logging is enabled (> 0 ms)."""
    ms = (
        envs.SGLANG_TPU_DECODE_STALL_LOG_MS.get()
        if threshold_ms is None
        else int(threshold_ms)
    )
    if ms <= 0:
        return []
    return [
        (
            target,
            (
                make_copy_done_stall_timer(ms)
                if phase == "copy_done_sync"
                else make_stall_timer(phase, ms)
            ),
            HookType.AROUND,
        )
        for phase, target in STALL_TARGETS
    ]
