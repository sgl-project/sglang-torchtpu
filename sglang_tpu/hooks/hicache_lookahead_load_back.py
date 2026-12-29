# SPDX-License-Identifier: Apache-2.0
"""Deterministically start async HiCache H2D load-back for upcoming queued
requests right after ``get_new_batch_prefill`` so H2D overlaps the current
forward and PD bootstrap wait.

Why: Under PP8 and overlap scheduling, waiting requests whose prefixes sit in
     L2 host DRAM wait until admission inside ``get_new_batch_prefill`` before
     issuing their H2D ``load_back``. That puts the full host->device DMA on the
     critical path of the admitted batch on every PP stage. Starting lookahead
     ``load_back`` for the next microbatch's worth of ``waiting_queue``
     requests — and, under PD prefill, requests waiting in the lockstep
     ``disagg_prefill_bootstrap_queue`` — immediately after the current batch is
     built lets one merged H2D transfer overlap the current forward and
     bootstrap handshake, while guaranteeing the next step waits for completion
     before reading the loaded pages (including PD prefill early-send).
How: Gated behind ``SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK`` (default ``0``),
     with ``SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS`` (default ``1``) scaling
     multi-microbatch lookahead depth and
     ``SGLANG_TPU_HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION`` (default ``0.0``)
     controlling opt-in excess evictable HBM reuse for bootstrap lookahead.
     BEFORE ``Scheduler.get_new_batch_prefill`` snapshots
     ``BatchGateCounter.latest_seq`` (``pre_build_seq``).
     AFTER ``Scheduler.get_new_batch_prefill`` stamps ``pre_build_seq`` and
     ``post_build_seq`` onto ``plan.batch_to_run`` and, if deterministic
     eligibility and capacity checks pass, packs eligible requests from
     ``waiting_queue`` (and ``disagg_prefill_bootstrap_queue.queue`` under PD
     prefill) up to ``max_chunks`` microbatches' new-token / request budget via
     ``tree_cache.load_back(best_node, mem_quota=..., req=None)`` followed by
     one merged ``tree_cache.ready_to_load_host_cache()`` call.
     Registered before ``hicache_dma_ordering`` so deferred write-through D2H
     flushes behind both the batch H2D and the lookahead H2D.
     BEFORE ``Scheduler.run_batch`` extracts host-resident prefix KV/SWA/
     DRAFT_SWA page IDs for ``batch`` (falling back to unscoped waits if
     incomplete or non-CPU), updates
     ``BatchGateCounter.set_consumer_watermark(post_build_seq, page_ids_by_pool=...)``
     so ``CompiledForwardShim`` waits only on overlapping prior lookahead loads
     even when ``batch.hicache_consumer_index == -1`` while COLD and disjoint
     WARM_HBM/CONT batches continue overlapping, and under PD prefill waits on
     overlapping loads ``<= pre_build_seq`` before
     ``maybe_send_cached_prefix_chunk`` can read lookahead-loaded pages.
     When ``SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK=1`` (single-host, PP=1,
     non-PD), ``TpuSchedulerExtension.prefill_adder_options`` wraps
     ``PrefillAdder`` with a deterministic ``should_defer`` gate (bounded by
     ``SGLANG_TPU_HICACHE_DEFER_MAX_STEPS`` and disabled below
     ``SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS``) that defers waiting-queue
     candidates whose prefix overlaps an in-flight TP-lockstep
     ``ack_load_queue`` load (allowing ready branch-disjoint prefixes and cold
     prompts to admit immediately, and splitting packs behind an already-admitted
     ``chunked_req`` or ready request), or starts async
     ``load_back(..., req=None)`` plus ``ready_to_load_host_cache()`` on an
     unstarted head request and defers so decode steps continue overlapping H2D;
     ``BEFORE get_next_batch_to_run`` advances the lockstep step epoch and
     ``AFTER _should_defer_prefill`` short-circuits deferred FCFS decode ticks
     and (when ``SGLANG_TPU_HICACHE_LOOKAHEAD_ON_DEFER_TICK=1``) triggers
     bounded lookahead during deferred decode windows (e.g. ``pdi``) whenever
     lockstep queue/ack/batch state changes.
Upstream PR or issue: none yet (TPU-only lookahead DMA overlap).
Remove when: upstream scheduler adds a native deterministic lookahead
     load-back hook with watermark-gated read-before-DMA-complete waits.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs as core_envs
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.common import _req_radix_key
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.tpu_dma_hybrid_cache_controller import (
    _KV_PAGE_POOLS,
    BatchGateCounter,
    PageIdsByPool,
    TpuDMAHybridCacheController,
)

logger = logging.getLogger(__name__)

# Cap per-tick lookahead H2D loads so multi-request warm microbatches pack
# without over-evicting live HBM prefixes.
_MAX_LOOKAHEAD_REQS = 8
# Scan past cold prompts ahead of warm turns (for example under
# shortest-prefill-first before the next admission re-sorts the queue).
_MAX_LOOKAHEAD_SCAN_REQS = 24
# Cap bootstrap-queue lookahead fan-out more conservatively because those
# requests have not finished Decode handshake yet.
_MAX_BOOTSTRAP_LOOKAHEAD_REQS = 4
_MAX_BOOTSTRAP_SCAN_REQS = 12
# Periodic lookahead / readiness-gate telemetry cadence (seconds, TP0 only).
_LOOKAHEAD_STATS_LOG_INTERVAL_S = 30.0

_DEFER_ADDER_CLASS_CACHE: dict[type, type] = {}


@dataclass
class _LookaheadStats:
    """Per-tree-cache lookahead and readiness-gate telemetry (never affects scheduling)."""

    lookahead_starts: int = 0
    lookahead_host_tokens: int = 0
    defer_tick_lookahead_starts: int = 0
    admit_sync_loads: int = 0
    defer_inflight: int = 0
    defer_cold_start: int = 0
    defer_pack_split: int = 0
    defer_fastpath_skips: int = 0
    defer_disjoint_admits: int = 0
    defer_cap_fallback: int = 0
    defer_min_bs_bypass: int = 0
    defer_chunked_bypass: int = 0
    defer_no_ack_start_miss: int = 0
    defer_start_miss_quota: int = 0
    defer_start_miss_load_back: int = 0
    defer_start_miss_inflight_cap: int = 0
    defer_start_miss_other: int = 0
    la_skip_budget: int = 0
    la_skip_resident: int = 0
    la_skip_quota: int = 0
    la_skip_load_back: int = 0
    last_log_t: float = 0.0


def _get_lookahead_stats(tree_cache) -> _LookaheadStats:
    stats = getattr(tree_cache, "_tpu_lookahead_stats", None)
    if not isinstance(stats, _LookaheadStats):
        stats = _LookaheadStats(last_log_t=time.monotonic())
        tree_cache._tpu_lookahead_stats = stats
    return stats


def _is_tp0() -> bool:
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        return (
            int(getattr(parallel, "attn_tp_rank", 0)) == 0
            and int(getattr(parallel, "pp_rank", 0)) == 0
        )
    except Exception:  # noqa: BLE001 - uninitialized runtime context in unit tests
        return False


def _maybe_log_lookahead_stats(tree_cache, counter: BatchGateCounter) -> None:
    stats = _get_lookahead_stats(tree_cache)
    now = time.monotonic()
    if now - stats.last_log_t < _LOOKAHEAD_STATS_LOG_INTERVAL_S:
        return
    stats.last_log_t = now
    if not _is_tp0():
        return
    total_events = (
        stats.lookahead_starts
        + stats.defer_tick_lookahead_starts
        + stats.admit_sync_loads
        + stats.defer_inflight
        + stats.defer_cold_start
        + stats.defer_pack_split
        + stats.defer_fastpath_skips
        + stats.defer_disjoint_admits
        + stats.defer_cap_fallback
        + stats.defer_chunked_bypass
        + stats.defer_no_ack_start_miss
        + stats.la_skip_budget
        + stats.la_skip_resident
        + stats.la_skip_quota
        + stats.la_skip_load_back
        + counter.wait_sync_count
        + counter.wait_watermark_sync_count
    )
    if total_events == 0:
        return
    logger.info(
        "TPU HiCache lookahead/defer: starts=%d(defer_tick=%d) host_tok=%d sync_admit=%d "
        "defer(inflight=%d cold_start=%d pack_split=%d fastpath=%d disjoint=%d cap_fb=%d min_bs_byp=%d) "
        "gate_wait(sync=%d %.1fms wm=%d %.1fms) "
        "diag(chunk_byp=%d no_ack_miss=%d[q=%d lb=%d cap=%d oth=%d] la_skip[bud=%d res=%d q=%d lb=%d])",
        stats.lookahead_starts,
        stats.defer_tick_lookahead_starts,
        stats.lookahead_host_tokens,
        stats.admit_sync_loads,
        stats.defer_inflight,
        stats.defer_cold_start,
        stats.defer_pack_split,
        stats.defer_fastpath_skips,
        stats.defer_disjoint_admits,
        stats.defer_cap_fallback,
        stats.defer_min_bs_bypass,
        counter.wait_sync_count,
        counter.wait_sync_time_s * 1000.0,
        counter.wait_watermark_sync_count,
        counter.wait_watermark_sync_time_s * 1000.0,
        stats.defer_chunked_bypass,
        stats.defer_no_ack_start_miss,
        stats.defer_start_miss_quota,
        stats.defer_start_miss_load_back,
        stats.defer_start_miss_inflight_cap,
        stats.defer_start_miss_other,
        stats.la_skip_budget,
        stats.la_skip_resident,
        stats.la_skip_quota,
        stats.la_skip_load_back,
    )


def _watermark_gating_enabled() -> bool:
    """Return True whenever async lookahead or readiness deferral can have
    unconsumed H2D loads in flight that require BatchGateCounter watermark waits."""
    return bool(
        tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK.get()
        or tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK.get()
    )


def _is_single_host_non_pd(
    tree_cache, *, scheduler=None, kv_awaiting_transfer: bool = False
) -> bool:
    """Return True only for PP=1, non-disaggregated single-host serving."""
    if kv_awaiting_transfer:
        return False
    if scheduler is not None:
        disagg = getattr(scheduler, "disaggregation_mode", DisaggregationMode.NULL)
        if disagg is not None and disagg != DisaggregationMode.NULL:
            return False
        if int(getattr(scheduler, "pp_size", 1) or 1) > 1:
            return False
    if int(getattr(tree_cache, "pp_size", 1) or 1) > 1:
        return False
    try:
        from sglang.srt.runtime_context import get_disagg, get_parallel

        if int(getattr(get_parallel(), "pp_size", 1) or 1) > 1:
            return False
        mode = getattr(get_disagg(), "disaggregation_mode", "null")
        if mode not in (None, "null", DisaggregationMode.NULL):
            return False
    except Exception:  # noqa: BLE001 - uninitialized runtime context in unit tests
        pass
    return True


def _effective_lookahead_max_inflight(counter: BatchGateCounter) -> int:
    """Return lockstep cap on ``len(controller.ack_load_queue)`` before starting
    another speculative lookahead load."""
    slot_limit = max(1, counter.num_counters - 1)
    cfg = int(tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_INFLIGHT.get())
    if cfg > 0:
        return min(cfg, slot_limit)
    if tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK.get():
        # Single in-flight lookahead avoids lockstep readiness ambiguity across
        # overlapping ops and prevents over-prefetch LRU ping-pong.
        return 1
    return slot_limit


def _lookahead_context(
    scheduler,
) -> tuple[object, TpuDMAHybridCacheController, BatchGateCounter] | None:
    """Return ``(tree_cache, controller, counter)`` if lookahead applies."""
    if not getattr(scheduler, "enable_hierarchical_cache", False):
        return None
    tree_cache = getattr(scheduler, "tree_cache", None)
    if tree_cache is None:
        return None
    controller = getattr(tree_cache, "cache_controller", None)
    if not isinstance(controller, TpuDMAHybridCacheController):
        return None
    counter = getattr(controller, "layer_done_counter", None)
    if not isinstance(counter, BatchGateCounter):
        return None
    return tree_cache, controller, counter


def _available_deterministic_headroom(
    scheduler,
    tree_cache,
    *,
    chunk_size_override: int | None = None,
    extra_full_reserve: int = 0,
) -> tuple[int, int | None, int]:
    """Return ``(full_headroom, swa_headroom_or_none_if_shared, swa_pages_per_id)``.

    Args:
        scheduler: Active scheduler holding ``chunked_prefill_size`` (or ``None``
            when ``chunk_size_override`` is supplied).
        tree_cache: Radix cache owning device allocator and evictable counts.
        chunk_size_override: Optional prefill chunk size in tokens when no
            scheduler reference is available.
        extra_full_reserve: Additional Full-KV token headroom to preserve (for
            example, running decode growth across deferred steps).

    Uses only lockstep-identical counts (``available_size()``,
    ``full_evictable_size()``, ``window_evictable_size()``) so every TP and PP
    rank computes the exact same headroom in tokens.
    """
    allocator = tree_cache.token_to_kv_pool_allocator
    page_size = int(getattr(tree_cache, "page_size", 1) or 1)
    if chunk_size_override is not None:
        chunk_size = int(chunk_size_override or 0)
    else:
        chunk_size = int(getattr(scheduler, "chunked_prefill_size", 0) or 0)
    # Keep at least one full prefill chunk (and >= 2 pages) of unencumbered
    # Full-KV headroom so lookahead never starves admission or triggers
    # preemption of running batches.
    full_reserve = max(chunk_size, 2 * page_size) + max(0, int(extra_full_reserve))
    swa_reserve = 2 * page_size

    full_alloc = getattr(allocator, "full_attn_allocator", allocator)
    swa_alloc = getattr(allocator, "swa_attn_allocator", None)

    full_avail = int(full_alloc.available_size())
    full_evict = int(tree_cache.full_evictable_size())
    full_headroom = max(0, full_avail + full_evict - full_reserve)

    # Unified shared-page allocator: Full and SWA draw from one physical pool.
    if (
        swa_alloc is not None
        and getattr(full_alloc, "held_pages", None) is not None
        and full_alloc.held_pages is getattr(swa_alloc, "held_pages", None)
    ):
        swa_pages_per_id = int(getattr(swa_alloc, "_pages_per_id", 1))
        return full_headroom, None, swa_pages_per_id

    if swa_alloc is None:
        return full_headroom, None, 0

    swa_avail = int(swa_alloc.available_size())
    swa_evict = int(tree_cache.window_evictable_size(BaseSWAKVPool.WINDOW_SUB_POOL))
    swa_headroom = max(0, swa_avail + swa_evict - swa_reserve)
    return full_headroom, swa_headroom, 1


def _compute_deterministic_budgets(
    scheduler,
    tree_cache,
    *,
    host_hit_tokens: int,
    swa_host_hit_tokens: int,
    chunk_size_override: int | None = None,
    extra_full_reserve: int = 0,
) -> int | None:
    """Return Full-KV ``mem_quota`` (in tokens) if lookahead fits deterministically,
    or ``None`` if HBM headroom would be violated.

    Args:
        scheduler: Active scheduler holding ``chunked_prefill_size`` (or ``None``
            when ``chunk_size_override`` is supplied).
        tree_cache: Radix cache owning device allocator and evictable counts.
        host_hit_tokens: Full-attention host-only tokens to load (in tokens).
        swa_host_hit_tokens: SWA window host-only tokens to load (in tokens).
        chunk_size_override: Optional prefill chunk size in tokens.
        extra_full_reserve: Additional Full-KV token reserve (in tokens).
    """
    full_headroom, swa_headroom, swa_pages_per_id = _available_deterministic_headroom(
        scheduler,
        tree_cache,
        chunk_size_override=chunk_size_override,
        extra_full_reserve=extra_full_reserve,
    )
    if full_headroom <= 0:
        return None
    if swa_headroom is None and swa_pages_per_id > 0:
        total_full_equiv = host_hit_tokens + swa_host_hit_tokens * swa_pages_per_id
        if total_full_equiv > full_headroom:
            return None
        return full_headroom
    if host_hit_tokens > full_headroom:
        return None
    if swa_host_hit_tokens > 0 and swa_headroom is not None:
        if swa_host_hit_tokens > swa_headroom:
            return None
    return full_headroom


def _iter_lookahead_candidates(scheduler, running_batch=None):
    """Yield ``(req, is_bootstrap)`` in deterministic admission order across all
    TP and PP ranks.

    When single-host Iso pacing is active, yields any live deferred L2 co-pack
    priority requests first, then follows Iso's deterministic next-admission
    ranking so lookahead prefetches the requests Iso will actually admit next
    instead of stalling behind skipped head requests.
    """
    waiting_queue = getattr(scheduler, "waiting_queue", None)
    if waiting_queue:
        waiting_ids = {id(req) for req in waiting_queue}
        seen_ids: set[int] = set()
        priority_reqs = getattr(scheduler, "_tpu_lookahead_priority_reqs", None) or ()
        for req in priority_reqs:
            req_id = id(req)
            if req_id in waiting_ids and req_id not in seen_ids:
                seen_ids.add(req_id)
                yield req, False

        ordered_waiting = None
        try:
            from sglang_tpu.hooks.singlehost_p90_pacing import (
                rank_lookahead_candidates,
            )

            ordered_waiting = rank_lookahead_candidates(
                scheduler, running_batch=running_batch
            )
        except Exception:  # noqa: BLE001 - safe fallback to raw waiting_queue order
            ordered_waiting = None

        source = ordered_waiting if ordered_waiting is not None else waiting_queue
        for req in source:
            req_id = id(req)
            if req_id in waiting_ids and req_id not in seen_ids:
                seen_ids.add(req_id)
                yield req, False
    if getattr(scheduler, "disaggregation_mode", None) == DisaggregationMode.PREFILL:
        bootstrap_obj = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
        bootstrap_queue = getattr(bootstrap_obj, "queue", None)
        if bootstrap_queue:
            for req in bootstrap_queue:
                yield req, True


def _loaded_start_depth(
    device_hit_tokens: int, host_hit_tokens: int, swa_host_hit_tokens: int
) -> int:
    """Return the lowest token offset (from radix root) touched by an H2D load.

    Every Full-KV page loaded lies strictly past ``device_hit_tokens``, and any
    SWA window loaded sits at the tail of ``device_hit_tokens + host_hit_tokens``.
    Nodes on the root-to-``best_match_node`` path with ``path_end`` strictly
    above this depth may hold newly DMA-loaded KV (including nodes created by a
    subsequent split); ancestors at or below this depth were already resident.
    """
    dev = max(0, int(device_hit_tokens))
    host = max(0, int(host_hit_tokens))
    swa = max(0, int(swa_host_hit_tokens))
    if swa <= 0:
        return dev
    return min(dev, max(0, dev + host - swa))


def _record_ack_loading_spans(
    controller: TpuDMAHybridCacheController,
    ack: object,
    spans: Sequence[tuple[object, int]],
) -> None:
    """Attach TP-lockstep ``(node_id, loaded_start_depth)`` spans to ``ack`` on
    ``controller`` (``HiCacheAck`` uses ``slots=True``) and prune retired acks."""
    spans_map: dict[int, tuple[tuple[object, int], ...]] | None = getattr(
        controller, "_tpu_ack_loading_spans", None
    )
    if spans_map is None:
        spans_map = {}
        controller._tpu_ack_loading_spans = spans_map
    spans_map[id(ack)] = tuple(spans)
    if len(spans_map) > len(controller.ack_load_queue):
        live_ids = {id(a) for a in controller.ack_load_queue}
        for stale_id in [k for k in spans_map if k not in live_ids]:
            spans_map.pop(stale_id, None)


def _overlapping_inflight_acks(
    tree_cache,
    controller: TpuDMAHybridCacheController,
    req,
    *,
    last_node_override=None,
) -> tuple[object, ...]:
    """Return the TP-lockstep subset of ``controller.ack_load_queue`` whose
    in-flight H2D load may overlap ``req``'s matched prefix.

    Uses ``tree_core.collect_path_info`` over lockstep radix node IDs and each
    ack's recorded loading spans so already-resident requests on disjoint
    branches (even sharing an already-resident system prompt ancestor) admit
    without false deferral. Conservatively returns all in-flight acks whenever
    span metadata or path inspection is unavailable.
    """
    acks = tuple(controller.ack_load_queue)
    if not acks:
        return ()
    tree_core = getattr(tree_cache, "tree_core", None)
    collect_path_info = getattr(tree_core, "collect_path_info", None)
    if collect_path_info is None:
        return acks
    last_node = (
        last_node_override
        if last_node_override is not None
        else getattr(req, "last_node", None)
    )
    if last_node is None:
        return acks
    req_node_id = getattr(last_node, "id", last_node)

    spans_map: dict[int, tuple[tuple[object, int], ...]] = (
        getattr(controller, "_tpu_ack_loading_spans", None) or {}
    )
    span_entries: list[tuple[object, object, int]] = []
    unscoped_acks: list[object] = []
    for ack in acks:
        ack_spans = spans_map.get(id(ack))
        if not ack_spans:
            unscoped_acks.append(ack)
            continue
        for node_id, start_depth in ack_spans:
            span_entries.append((ack, node_id, start_depth))

    if not span_entries:
        return tuple(unscoped_acks)

    query_ids = [req_node_id, *(node_id for _, node_id, _ in span_entries)]
    try:
        paths = collect_path_info(query_ids)
    except Exception:  # noqa: BLE001 - safe fallback on unexpected tree core state
        return acks
    if not paths or len(paths) != len(query_ids):
        return acks

    req_node_ids = {info.node_id for info in paths[0]}
    matched: list[object] = list(unscoped_acks)
    if req_node_ids:
        seen_ack_ids = {id(a) for a in matched}
        for path, (ack, _, start_depth) in zip(paths[1:], span_entries, strict=True):
            if id(ack) in seen_ack_ids:
                continue
            for info in path:
                if info.path_end > start_depth and info.node_id in req_node_ids:
                    matched.append(ack)
                    seen_ack_ids.add(id(ack))
                    break
    return tuple(matched)


def _lookahead_scan_key(
    scheduler, controller: TpuDMAHybridCacheController, running_batch
) -> tuple[object, object, int, int, int, bool]:
    """Lockstep signature of queue/ack/running state used to gate decode-tick
    and full-batch lookahead rescans in O(1)."""
    wq = getattr(scheduler, "waiting_queue", None) or ()
    prio = getattr(scheduler, "_tpu_lookahead_priority_reqs", None) or ()
    return (
        getattr(wq[0], "rid", None) if wq else None,
        getattr(prio[0], "rid", None) if prio else None,
        len(wq),
        len(controller.ack_load_queue),
        len(getattr(running_batch, "reqs", ())) if running_batch is not None else -1,
        getattr(scheduler, "chunked_req", None) is not None,
    )


def _maybe_start_lookahead_load_back(
    scheduler,
    tree_cache,
    controller: TpuDMAHybridCacheController,
    counter: BatchGateCounter,
    *,
    running_batch=None,
    admitted_batch=None,
    extra_full_reserve: int = 0,
) -> bool:
    """Start deterministic merged async lookahead ``load_back`` for the next
    microbatch of queued requests (``waiting_queue``, plus lockstep
    ``disagg_prefill_bootstrap_queue`` under PD prefill)."""
    if core_envs.SGLANG_RADIX_FORCE_MISS.get():
        return False
    if getattr(tree_cache, "buffer_pipeline", None) is not None:
        return False
    if getattr(tree_cache, "linker", None) is not None:
        return False
    if getattr(tree_cache, "supports_mamba", lambda: False)():
        # MambaComponent.prepare_load_back allocates per-request state slots
        # owned by an admitted Req; unadmitted waiting requests cannot hold them.
        return False
    if controller.load_queue:
        return False
    # Leave at least one BatchGateCounter slot free for the next admitted
    # batch's synchronous load, and honor any tighter single-host in-flight cap.
    # ``len(ack_load_queue)`` stays lockstep across TP and PP ranks through
    # ``_sync_hicache_ready_counts``.
    if len(controller.ack_load_queue) >= _effective_lookahead_max_inflight(counter):
        return False

    max_chunks = max(1, int(tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS.get()))
    max_host_tokens = max(
        0, int(tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_HOST_TOKENS.get())
    )
    bootstrap_evict_frac = min(
        1.0,
        max(
            0.0,
            float(tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION.get()),
        ),
    )

    chunk_size = int(getattr(scheduler, "chunked_prefill_size", 0) or 0)
    token_budget = chunk_size * max_chunks if chunk_size > 0 else 0
    pp_max_bs = int(getattr(scheduler, "pp_max_micro_batch_size", 0) or 0)
    base_microbatch_reqs = pp_max_bs if pp_max_bs > 0 else _MAX_LOOKAHEAD_REQS
    max_microbatch_reqs = base_microbatch_reqs * max_chunks
    max_load_reqs = min(max_microbatch_reqs, _MAX_LOOKAHEAD_REQS * max_chunks)
    max_scan_reqs = max(max_microbatch_reqs, _MAX_LOOKAHEAD_SCAN_REQS * max_chunks)
    max_bootstrap_reqs = _MAX_BOOTSTRAP_LOOKAHEAD_REQS * max_chunks
    max_bootstrap_scan = _MAX_BOOTSTRAP_SCAN_REQS * max_chunks

    slot_headroom = int(tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_SLOT_HEADROOM.get())
    if slot_headroom > 0 and running_batch is not None:
        max_running = int(getattr(scheduler, "max_running_requests", 0) or 0)
        if max_running > 0:
            running_bs = len(getattr(running_batch, "reqs", ()))
            admitted_n = (
                len(getattr(admitted_batch, "reqs", ()))
                if admitted_batch is not None
                else 0
            )
            free_slots = max(0, max_running - running_bs - admitted_n)
            slot_cap = max(1, free_slots + slot_headroom)
            max_microbatch_reqs = min(max_microbatch_reqs, slot_cap)
            max_load_reqs = min(max_load_reqs, slot_cap)

    full_remaining, swa_remaining, swa_pages_per_id = _available_deterministic_headroom(
        scheduler, tree_cache, extra_full_reserve=extra_full_reserve
    )
    if full_remaining <= 0:
        return False
    # Size speculative bootstrap-queue lookahead from half of unallocated HBM
    # above full_reserve plus an opt-in fraction (default 0.0) of excess
    # evictable HBM beyond already-resident waiting_queue prefixes.
    allocator = tree_cache.token_to_kv_pool_allocator
    page_size = int(getattr(tree_cache, "page_size", 1) or 1)
    full_reserve = max(chunk_size, 2 * page_size) + max(0, int(extra_full_reserve))
    full_alloc = getattr(allocator, "full_attn_allocator", allocator)
    swa_alloc = getattr(allocator, "swa_attn_allocator", None)
    unallocated_full = max(0, int(full_alloc.available_size()) - full_reserve)
    unallocated_swa = (
        None
        if swa_remaining is None or swa_alloc is None
        else max(0, int(swa_alloc.available_size()) - 2 * page_size)
    )

    loaded_any = False
    scanned_reqs = 0
    loaded_reqs = 0
    resident_reqs = 0
    resident_tokens = 0
    bootstrap_scanned = 0
    bootstrap_loaded = 0
    bootstrap_full_used = 0
    bootstrap_swa_used = 0
    new_tokens_accum = 0
    host_tokens_accum = 0
    seen_nodes: set[object] = set()
    loaded_spans: list[tuple[object, int]] = []

    for req, is_bootstrap in _iter_lookahead_candidates(
        scheduler, running_batch=running_batch
    ):
        if (
            loaded_reqs >= max_load_reqs
            or (resident_reqs + loaded_reqs) >= max_microbatch_reqs
            or scanned_reqs >= max_scan_reqs
        ):
            break
        if is_bootstrap and (
            bootstrap_loaded >= max_bootstrap_reqs
            or bootstrap_scanned >= max_bootstrap_scan
        ):
            break
        if token_budget > 0 and new_tokens_accum >= token_budget:
            _get_lookahead_stats(tree_cache).la_skip_budget += 1
            break

        if (
            getattr(req, "to_finish", None) is not None
            or getattr(req, "positional_embed_overrides", None) is not None
            or getattr(req, "session", None) is not None
        ):
            continue

        token_ids = req.origin_input_ids + req.output_ids
        if not token_ids:
            continue
        compute_max = getattr(req, "_compute_max_prefix_len", None)
        max_prefix_len = (
            compute_max(len(token_ids)) if compute_max is not None else None
        )
        if max_prefix_len is not None and max_prefix_len <= 0:
            continue

        scanned_reqs += 1
        if is_bootstrap:
            bootstrap_scanned += 1

        key = _req_radix_key(tree_cache, req, token_ids, max_prefix_len=max_prefix_len)
        match = tree_cache.match_prefix(MatchPrefixParams(key=key))

        device_hit_tokens = int(getattr(match, "device_prefix_len", 0) or 0)
        host_hit_tokens = int(getattr(match, "host_hit_length", 0) or 0)
        window_hits = getattr(match, "window_host_hit_lengths", None) or {}
        swa_host_hit_tokens = sum(int(v) for v in window_hits.values())
        est_new_tokens = max(0, len(token_ids) - device_hit_tokens - host_hit_tokens)

        if host_hit_tokens <= 0 and swa_host_hit_tokens <= 0:
            if device_hit_tokens > 0:
                # Already resident in HBM (e.g. promoted by an earlier lookahead
                # tick): count against microbatch packing and subtract its
                # unlocked resident tokens from eff_full below so later loads
                # can pack the same microbatch when HBM has room without
                # ping-pong evicting these hot prefixes when HBM is tight.
                resident_reqs += 1
                resident_tokens += device_hit_tokens
                _get_lookahead_stats(tree_cache).la_skip_resident += 1
                if is_bootstrap:
                    bootstrap_loaded += 1
                new_tokens_accum += est_new_tokens
            # Purely cold prompts need no H2D lookahead; skip without charging
            # so warm turns behind a cold prompt still overlap their H2D load.
            continue

        best_node = getattr(match, "best_match_node", None)
        node_key = getattr(best_node, "id", best_node)
        if (
            best_node is None
            or node_key in seen_nodes
            or node_key in tree_cache.ongoing_load_back
        ):
            continue

        # Re-read live deterministic headroom (shrinks as earlier lookahead
        # calls lock nodes), protect already-resident earlier warm turns from
        # ping-pong eviction, and cap against our running per-tick budget.
        live_full, live_swa, _ = _available_deterministic_headroom(
            scheduler, tree_cache, extra_full_reserve=extra_full_reserve
        )
        eff_full = min(full_remaining, max(0, live_full - resident_tokens))
        eff_swa = (
            None
            if swa_remaining is None or live_swa is None
            else min(swa_remaining, live_swa)
        )
        if is_bootstrap:
            live_full_evict = int(tree_cache.full_evictable_size())
            excess_evict_full = max(0, live_full_evict - resident_tokens)
            bootstrap_full_cap = unallocated_full // 2 + int(
                bootstrap_evict_frac * excess_evict_full
            )
            bootstrap_full_avail = max(0, bootstrap_full_cap - bootstrap_full_used)
            if bootstrap_full_avail <= 0:
                break
            eff_full = min(eff_full, bootstrap_full_avail)
            if eff_swa is not None and unallocated_swa is not None:
                live_swa_evict = int(
                    tree_cache.window_evictable_size(BaseSWAKVPool.WINDOW_SUB_POOL)
                )
                bootstrap_swa_cap = unallocated_swa + int(
                    bootstrap_evict_frac * live_swa_evict
                )
                bootstrap_swa_avail = max(0, bootstrap_swa_cap - bootstrap_swa_used)
                eff_swa = min(eff_swa, bootstrap_swa_avail)

        if eff_swa is None and swa_pages_per_id > 0:
            need_full_equiv = host_hit_tokens + swa_host_hit_tokens * swa_pages_per_id
            if need_full_equiv > eff_full:
                _get_lookahead_stats(tree_cache).la_skip_quota += 1
                continue
        else:
            if host_hit_tokens > eff_full:
                _get_lookahead_stats(tree_cache).la_skip_quota += 1
                continue
            if swa_host_hit_tokens > 0 and eff_swa is not None:
                if swa_host_hit_tokens > eff_swa:
                    _get_lookahead_stats(tree_cache).la_skip_quota += 1
                    continue

        if (
            max_host_tokens > 0
            and loaded_reqs > 0
            and (host_tokens_accum + host_hit_tokens) > max_host_tokens
        ):
            # Preserve strict FIFO lookahead order and prevent multi-chunk
            # lookahead from flooding PCIe with multiple huge H2D loads in one
            # tick, while still letting a solo huge head request prefetch.
            break

        # Passing ``req=None`` binds locks solely to
        # ``ongoing_load_back[best_node]`` (never to ``req``), so request
        # abort/cancellation or bootstrap failure before admission cannot leak
        # device/host pages or refcounts.
        if not tree_cache.load_back(best_node, mem_quota=eff_full, req=None):
            _get_lookahead_stats(tree_cache).la_skip_load_back += 1
            continue
        seen_nodes.add(node_key)
        loaded_spans.append(
            (
                node_key,
                _loaded_start_depth(
                    device_hit_tokens, host_hit_tokens, swa_host_hit_tokens
                ),
            )
        )
        loaded_any = True
        loaded_reqs += 1
        host_tokens_accum += host_hit_tokens
        if is_bootstrap:
            bootstrap_loaded += 1
        new_tokens_accum += est_new_tokens

        if eff_swa is None and swa_pages_per_id > 0:
            consumed = host_hit_tokens + swa_host_hit_tokens * swa_pages_per_id
            full_remaining = max(0, full_remaining - consumed)
            if is_bootstrap:
                bootstrap_full_used += consumed
        else:
            full_remaining = max(0, full_remaining - host_hit_tokens)
            if is_bootstrap:
                bootstrap_full_used += host_hit_tokens
                bootstrap_swa_used += swa_host_hit_tokens
            if swa_remaining is not None:
                swa_remaining = max(0, swa_remaining - swa_host_hit_tokens)

    if not loaded_any or not controller.load_queue:
        return False
    prev_ack_len = len(controller.ack_load_queue)
    tree_cache.ready_to_load_host_cache()
    if len(controller.ack_load_queue) > prev_ack_len and loaded_spans:
        _record_ack_loading_spans(
            controller, controller.ack_load_queue[-1], loaded_spans
        )
    stats = _get_lookahead_stats(tree_cache)
    stats.lookahead_starts += 1
    stats.lookahead_host_tokens += host_tokens_accum
    return True


def _req_needs_host_load_back(req) -> bool:
    fn = getattr(req, "needs_host_load_back", None)
    if callable(fn):
        return bool(fn())
    if int(getattr(req, "host_hit_length", 0) or 0) > 0:
        return True
    window_hits = getattr(req, "window_host_hit_lengths", None) or {}
    return any(int(v) > 0 for v in window_hits.values())


def filter_ready_copack_candidates(
    scheduler,
    candidates: Sequence[object],
    *,
    running_bs: int,
) -> tuple[list[object], list[object]]:
    """Split Iso co-pack candidates alongside an active ``chunked_req`` into
    ``(ready, deferred_l2)`` using only TP-lockstep radix/ack state.

    Args:
        scheduler: Active scheduler holding ``tree_cache`` and lockstep step epoch.
        candidates: Iso-selected waiting requests considered for co-packing with
            the continuing ``chunked_req``.
        running_bs: Number of active non-health-check decode requests.

    Returns:
        ``(ready, deferred_l2)`` where ``ready`` requests are cold, fully
        HBM-resident (or branch-disjoint from in-flight DMAs), or have reached
        ``SGLANG_TPU_HICACHE_DEFER_MAX_STEPS``; ``deferred_l2`` requests need a
        host->device load (or overlap an in-flight load) and should be
        prefetched asynchronously behind ``chunked_req``'s full chunk instead
        of stalling the pass synchronously.
    """
    cand_list = list(candidates)
    if not cand_list:
        return [], []
    if not tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK.get():
        return cand_list, []
    max_steps = int(tpu_envs.SGLANG_TPU_HICACHE_DEFER_MAX_STEPS.get())
    if max_steps <= 0:
        return cand_list, []
    if core_envs.SGLANG_RADIX_FORCE_MISS.get():
        return cand_list, []
    ctx = _lookahead_context(scheduler)
    if ctx is None:
        return cand_list, []
    tree_cache, controller, _ = ctx
    if (
        getattr(tree_cache, "buffer_pipeline", None) is not None
        or getattr(tree_cache, "linker", None) is not None
        or getattr(tree_cache, "supports_mamba", lambda: False)()
    ):
        return cand_list, []
    if not _is_single_host_non_pd(
        tree_cache,
        scheduler=scheduler,
        kv_awaiting_transfer=bool(
            getattr(scheduler, "disagg_prefill_transfer_queue", None)
        ),
    ):
        return cand_list, []

    stats = _get_lookahead_stats(tree_cache)
    min_bs = max(1, int(tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS.get()))
    if running_bs < min_bs:
        stats.defer_min_bs_bypass += 1
        return cand_list, []

    step_epoch = int(getattr(tree_cache, "_tpu_defer_step_epoch", 0))
    inflight_acks = len(controller.ack_load_queue)
    ready: list[object] = []
    deferred: list[object] = []

    for req in cand_list:
        if (
            getattr(req, "to_finish", None) is not None
            or getattr(req, "positional_embed_overrides", None) is not None
            or getattr(req, "session", None) is not None
        ):
            ready.append(req)
            continue

        origin_ids = getattr(req, "origin_input_ids", None)
        output_ids = getattr(req, "output_ids", None)
        if origin_ids is None:
            ready.append(req)
            continue
        token_ids = origin_ids + (output_ids if output_ids is not None else [])
        if not token_ids:
            ready.append(req)
            continue
        compute_max = getattr(req, "_compute_max_prefix_len", None)
        max_prefix_len = (
            compute_max(len(token_ids)) if compute_max is not None else None
        )
        if max_prefix_len is not None and max_prefix_len <= 0:
            ready.append(req)
            continue

        key = _req_radix_key(tree_cache, req, token_ids, max_prefix_len=max_prefix_len)
        match = tree_cache.match_prefix(MatchPrefixParams(key=key))
        device_hit_tokens = int(getattr(match, "device_prefix_len", 0) or 0)
        host_hit_tokens = int(getattr(match, "host_hit_length", 0) or 0)
        window_hits = getattr(match, "window_host_hit_lengths", None) or {}
        swa_host_hit_tokens = sum(int(v) for v in window_hits.values())
        needs_load = host_hit_tokens > 0 or swa_host_hit_tokens > 0
        has_prefix = device_hit_tokens > 0 or needs_load

        if needs_load:
            start_step = getattr(req, "_tpu_defer_start_step", None)
            if start_step is not None and (step_epoch - start_step) >= max_steps:
                req._tpu_defer_awaiting_ack = False
                stats.defer_cap_fallback += 1
                ready.append(req)
                continue
            if start_step is None:
                req._tpu_defer_start_step = step_epoch
            req._tpu_defer_awaiting_ack = False
            stats.defer_pack_split += 1
            deferred.append(req)
            continue

        if inflight_acks > 0 and has_prefix:
            last_node = getattr(match, "last_device_node", None)
            if last_node is None:
                last_node = getattr(match, "best_match_node", None)
            blocking_acks = _overlapping_inflight_acks(
                tree_cache, controller, req, last_node_override=last_node
            )
            if not blocking_acks:
                req._tpu_defer_awaiting_ack = False
                req._tpu_defer_blocking_acks = ()
                req._tpu_defer_start_step = None
                stats.defer_disjoint_admits += 1
                ready.append(req)
                continue
            start_step = getattr(req, "_tpu_defer_start_step", None)
            if start_step is None:
                req._tpu_defer_start_step = step_epoch
                start_step = step_epoch
            if (step_epoch - start_step) >= max_steps:
                req._tpu_defer_awaiting_ack = False
                req._tpu_defer_blocking_acks = ()
                stats.defer_cap_fallback += 1
                ready.append(req)
                continue
            req._tpu_defer_awaiting_ack = False
            req._tpu_defer_blocking_acks = blocking_acks
            stats.defer_inflight += 1
            deferred.append(req)
            continue

        req._tpu_defer_awaiting_ack = False
        req._tpu_defer_blocking_acks = ()
        if inflight_acks == 0:
            req._tpu_defer_start_step = None
        ready.append(req)

    return ready, deferred


def _try_start_head_async_load_back(
    tree_cache,
    controller: TpuDMAHybridCacheController,
    req,
    *,
    chunk_size: int,
    running_bs: int,
) -> bool:
    """Start lockstep async ``load_back(..., req=None)`` for a single deferred
    head request and immediately flush ``ready_to_load_host_cache()`` so an
    empty prefill pass never leaves ``controller.load_queue`` stranded."""
    stats = _get_lookahead_stats(tree_cache)
    if core_envs.SGLANG_RADIX_FORCE_MISS.get():
        stats.defer_start_miss_other += 1
        return False
    if getattr(tree_cache, "buffer_pipeline", None) is not None:
        stats.defer_start_miss_other += 1
        return False
    if getattr(tree_cache, "linker", None) is not None:
        stats.defer_start_miss_other += 1
        return False
    if getattr(tree_cache, "supports_mamba", lambda: False)():
        stats.defer_start_miss_other += 1
        return False
    if controller.load_queue:
        stats.defer_start_miss_other += 1
        return False
    best_node = getattr(req, "best_match_node", None)
    node_key = getattr(best_node, "id", best_node)
    if best_node is None or node_key in getattr(tree_cache, "ongoing_load_back", ()):
        stats.defer_start_miss_other += 1
        return False
    host_hit_tokens = int(getattr(req, "host_hit_length", 0) or 0)
    window_hits = getattr(req, "window_host_hit_lengths", None) or {}
    swa_host_hit_tokens = sum(int(v) for v in window_hits.values())
    if host_hit_tokens <= 0 and swa_host_hit_tokens <= 0:
        stats.defer_start_miss_other += 1
        return False
    page_size = int(getattr(tree_cache, "page_size", 1) or 1)
    # Reserve one page per active decode sequence on top of the chunk reserve so
    # decode growth across deferred steps does not trigger preemption.
    quota = _compute_deterministic_budgets(
        None,
        tree_cache,
        host_hit_tokens=host_hit_tokens,
        swa_host_hit_tokens=swa_host_hit_tokens,
        chunk_size_override=chunk_size,
        extra_full_reserve=running_bs * page_size,
    )
    if quota is None:
        stats.defer_start_miss_quota += 1
        return False
    if not tree_cache.load_back(best_node, mem_quota=quota, req=None):
        stats.defer_start_miss_load_back += 1
        return False
    if not controller.load_queue:
        stats.defer_start_miss_other += 1
        return False
    # Critical: returning True from should_defer exits _get_new_batch_prefill_raw
    # early on an empty pass before scheduler's normal ready_to_load_host_cache()
    # call, so flush immediately to submit the H2D transfer and enqueue its ack.
    prev_ack_len = len(controller.ack_load_queue)
    tree_cache.ready_to_load_host_cache()
    if len(controller.ack_load_queue) > prev_ack_len:
        device_hit_tokens = int(getattr(req, "prefix_len", 0) or 0)
        _record_ack_loading_spans(
            controller,
            controller.ack_load_queue[-1],
            (
                (
                    node_key,
                    _loaded_start_depth(
                        device_hit_tokens, host_hit_tokens, swa_host_hit_tokens
                    ),
                ),
            ),
        )
    stats = _get_lookahead_stats(tree_cache)
    stats.lookahead_starts += 1
    stats.lookahead_host_tokens += host_hit_tokens + swa_host_hit_tokens
    return True


def make_defer_prefill_adder_class(adder_cls: type) -> type:
    """Return a cached ``adder_cls`` subclass implementing TP-lockstep
    readiness-gated deferral for in-flight or unstarted HiCache H2D loads."""
    cached = _DEFER_ADDER_CLASS_CACHE.get(adder_cls)
    if cached is not None:
        return cached

    class _TpuHiCacheDeferPrefillAdder(adder_cls):
        def __init__(self, *args, tpu_chunked_req=None, **kwargs):
            self._tpu_chunked_req = tpu_chunked_req
            super().__init__(*args, **kwargs)

        def should_defer(self, req) -> bool:
            if super().should_defer(req):
                return True
            if not tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK.get():
                return False
            # Never defer waiting_queue candidates while a chunked_req is active:
            # PrefillChunkSharer (prefill_chunk_share_min_tokens) deliberately
            # shrinks chunked_req down to ~1024 tokens expecting the head waiting
            # request to co-pack into the remaining 8192-token bucket; splitting
            # here strands 1024-token micro-chunks padded to the 4096 bucket and
            # starves waiting_queue until defer_cap_fallback.
            if self._tpu_chunked_req is not None:
                req._tpu_defer_awaiting_ack = False
                tree_cache = getattr(self, "tree_cache", None)
                if tree_cache is not None and _req_needs_host_load_back(req):
                    _get_lookahead_stats(tree_cache).defer_chunked_bypass += 1
                return False
            max_steps = int(tpu_envs.SGLANG_TPU_HICACHE_DEFER_MAX_STEPS.get())
            if max_steps <= 0:
                req._tpu_defer_awaiting_ack = False
                return False
            tree_cache = getattr(self, "tree_cache", None)
            if tree_cache is None:
                return False
            controller = getattr(tree_cache, "cache_controller", None)
            counter = getattr(controller, "layer_done_counter", None)
            if not isinstance(
                controller, TpuDMAHybridCacheController
            ) or not isinstance(counter, BatchGateCounter):
                return False
            if not _is_single_host_non_pd(
                tree_cache,
                kv_awaiting_transfer=bool(getattr(self, "kv_awaiting_transfer", False)),
            ):
                return False
            if (
                getattr(req, "to_finish", None) is not None
                or getattr(req, "positional_embed_overrides", None) is not None
                or getattr(req, "session", None) is not None
            ):
                req._tpu_defer_awaiting_ack = False
                return False

            stats = _get_lookahead_stats(tree_cache)
            running_batch = getattr(self, "running_batch", None)
            running_bs = (
                len(getattr(running_batch, "reqs", ()))
                if running_batch is not None
                else 0
            )
            min_bs = max(1, int(tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS.get()))
            if running_bs < min_bs:
                req._tpu_defer_awaiting_ack = False
                stats.defer_min_bs_bypass += 1
                return False

            step_epoch = int(getattr(tree_cache, "_tpu_defer_step_epoch", 0))
            needs_load = _req_needs_host_load_back(req)
            has_prefix = int(getattr(req, "prefix_len", 0) or 0) > 0 or needs_load
            inflight_acks = len(controller.ack_load_queue)

            # Handle requests whose prefix still needs a host->device load
            # (whether or not another request's load is already in flight).
            if needs_load:
                start_step = getattr(req, "_tpu_defer_start_step", None)
                if start_step is not None and (step_epoch - start_step) >= max_steps:
                    req._tpu_defer_awaiting_ack = False
                    stats.defer_cap_fallback += 1
                    return False
                if self.can_run_list:
                    # An already-admitted continuing chunk or ready request
                    # already forms a stall-free prefill batch; split here so
                    # post-build lookahead overlaps this request's H2D behind
                    # that forward and ensuing decode steps.
                    if start_step is None:
                        req._tpu_defer_start_step = step_epoch
                    req._tpu_defer_awaiting_ack = False
                    stats.defer_pack_split += 1
                    return True
                if inflight_acks < _effective_lookahead_max_inflight(counter):
                    chunk_size = int(getattr(self, "rem_chunk_tokens", 0) or 0)
                    if _try_start_head_async_load_back(
                        tree_cache,
                        controller,
                        req,
                        chunk_size=chunk_size,
                        running_bs=running_bs,
                    ):
                        if start_step is None:
                            req._tpu_defer_start_step = step_epoch
                        req._tpu_defer_awaiting_ack = True
                        req._tpu_defer_blocking_acks = (
                            (controller.ack_load_queue[-1],)
                            if controller.ack_load_queue
                            else ()
                        )
                        stats.defer_cold_start += 1
                        return True
                else:
                    stats.defer_start_miss_inflight_cap += 1
                if inflight_acks > 0:
                    if start_step is None:
                        req._tpu_defer_start_step = step_epoch
                    req._tpu_defer_awaiting_ack = True
                    req._tpu_defer_blocking_acks = tuple(controller.ack_load_queue)
                    stats.defer_inflight += 1
                    return True
                stats.defer_no_ack_start_miss += 1

            # Because UnifiedRadixCache.load_back commits device_indices on
            # submission (before DMA completes), a second match_prefix() sees
            # host_hit_length == 0 with prefix_len > 0 while DMA is still
            # in flight — including for shared/split prefixes with a different
            # best_match_node. Check exact TP-lockstep radix-path overlap so
            # ready requests on disjoint branches admit immediately while
            # overlapping prefixes defer cleanly until their ack lands.
            if inflight_acks > 0 and has_prefix and not needs_load:
                blocking_acks = _overlapping_inflight_acks(tree_cache, controller, req)
                if not blocking_acks:
                    req._tpu_defer_awaiting_ack = False
                    req._tpu_defer_blocking_acks = ()
                    req._tpu_defer_start_step = None
                    stats.defer_disjoint_admits += 1
                    return False
                start_step = getattr(req, "_tpu_defer_start_step", None)
                if start_step is None:
                    req._tpu_defer_start_step = step_epoch
                    start_step = step_epoch
                if (step_epoch - start_step) >= max_steps:
                    req._tpu_defer_awaiting_ack = False
                    req._tpu_defer_blocking_acks = ()
                    stats.defer_cap_fallback += 1
                    return False
                req._tpu_defer_awaiting_ack = len(self.can_run_list) == 0
                req._tpu_defer_blocking_acks = blocking_acks
                stats.defer_inflight += 1
                return True

            req._tpu_defer_awaiting_ack = False
            req._tpu_defer_blocking_acks = ()
            if inflight_acks == 0 and not needs_load:
                req._tpu_defer_start_step = None
            return False

    _TpuHiCacheDeferPrefillAdder.__name__ = f"TpuHiCacheDefer{adder_cls.__name__}"
    _TpuHiCacheDeferPrefillAdder.__qualname__ = _TpuHiCacheDeferPrefillAdder.__name__
    _DEFER_ADDER_CLASS_CACHE[adder_cls] = _TpuHiCacheDeferPrefillAdder
    return _TpuHiCacheDeferPrefillAdder


def advance_defer_step_epoch(scheduler, *args, **kwargs):
    """Advance the lockstep per-iteration step epoch used to bound deferral."""
    del args, kwargs
    if not _watermark_gating_enabled():
        return
    ctx = _lookahead_context(scheduler)
    if ctx is None:
        return
    tree_cache, _, counter = ctx
    tree_cache._tpu_defer_step_epoch = (
        int(getattr(tree_cache, "_tpu_defer_step_epoch", 0)) + 1
    )
    _maybe_log_lookahead_stats(tree_cache, counter)


def _maybe_lookahead_on_defer_tick(scheduler, running_batch) -> None:
    """Start bounded async lookahead on a deferred decode tick (e.g. during
    ``prefill-decode-interval``) whenever lockstep queue/ack/batch state
    changed and an in-flight lookahead slot is available.

    Runs inside ``AFTER Scheduler._should_defer_prefill`` while
    ``hicache_dma_ordering`` still defers write-through D2H backups until
    ``AFTER get_next_batch_to_run``, preserving H2D-ahead-of-D2H FIFO priority.
    """
    if not (
        tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK.get()
        and tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_ON_DEFER_TICK.get()
    ):
        return
    waiting_queue = getattr(scheduler, "waiting_queue", None)
    if not waiting_queue:
        return
    ctx = _lookahead_context(scheduler)
    if ctx is None:
        return
    tree_cache, controller, counter = ctx
    if not _is_single_host_non_pd(
        tree_cache,
        scheduler=scheduler,
        kv_awaiting_transfer=bool(
            getattr(scheduler, "disagg_prefill_transfer_queue", None)
        ),
    ):
        return
    if controller.load_queue or len(
        controller.ack_load_queue
    ) >= _effective_lookahead_max_inflight(counter):
        return
    scan_key = _lookahead_scan_key(scheduler, controller, running_batch)
    if getattr(scheduler, "_tpu_lookahead_last_scan_key", None) == scan_key:
        return
    running_bs = (
        len(getattr(running_batch, "reqs", ())) if running_batch is not None else 0
    )
    page_size = int(getattr(tree_cache, "page_size", 1) or 1)
    started = _maybe_start_lookahead_load_back(
        scheduler,
        tree_cache,
        controller,
        counter,
        running_batch=running_batch,
        admitted_batch=None,
        extra_full_reserve=running_bs * page_size,
    )
    if started:
        _get_lookahead_stats(tree_cache).defer_tick_lookahead_starts += 1
    scheduler._tpu_lookahead_last_scan_key = _lookahead_scan_key(
        scheduler, controller, running_batch
    )


def fastpath_defer_unready_prefill(result, scheduler, running_batch, *args, **kwargs):
    """Zero-overhead lockstep short-circuit on ``_should_defer_prefill`` while
    waiting for an already-in-flight H2D load for ``waiting_queue[0]``, plus
    optional state-change-gated decode-tick lookahead on deferred ticks.

    Avoids re-copying ``origin_input_ids + output_ids`` and re-walking the radix
    tree on every ~12 ms decode step while the head request's H2D load is still
    in ``controller.ack_load_queue``.
    """
    del args, kwargs
    if result:
        _maybe_lookahead_on_defer_tick(scheduler, running_batch)
        return None
    if not tpu_envs.SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK.get():
        return None
    max_steps = int(tpu_envs.SGLANG_TPU_HICACHE_DEFER_MAX_STEPS.get())
    if max_steps <= 0:
        return None
    if getattr(scheduler, "chunked_req", None) is not None:
        return None
    if (
        getattr(scheduler, "enable_lora", False)
        or getattr(scheduler, "enable_priority_scheduling", False)
        or getattr(scheduler, "prefill_delayer", None) is not None
    ):
        return None
    policy_obj = getattr(scheduler, "policy", None)
    policy_val = getattr(policy_obj, "policy", None)
    if getattr(policy_val, "value", policy_val) != "fcfs":
        return None
    grammar_mgr = getattr(scheduler, "grammar_manager", None)
    if grammar_mgr is not None and grammar_mgr.has_waiting_grammars():
        return None
    ctx = _lookahead_context(scheduler)
    if ctx is None:
        return None
    tree_cache, controller, _ = ctx
    if not _is_single_host_non_pd(
        tree_cache,
        scheduler=scheduler,
        kv_awaiting_transfer=bool(
            getattr(scheduler, "disagg_prefill_transfer_queue", None)
        ),
    ):
        return None
    if not controller.ack_load_queue:
        return None
    if running_batch is None or getattr(running_batch, "batch_is_full", False):
        return None
    min_bs = max(1, int(tpu_envs.SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS.get()))
    if len(getattr(running_batch, "reqs", ())) < min_bs:
        return None
    waiting_queue = getattr(scheduler, "waiting_queue", None)
    if not waiting_queue:
        return None
    head = waiting_queue[0]
    if not getattr(head, "_tpu_defer_awaiting_ack", False):
        return None
    blocking_acks = getattr(head, "_tpu_defer_blocking_acks", None)
    if blocking_acks is not None and not any(
        ack in blocking_acks for ack in controller.ack_load_queue
    ):
        # All acks that specifically blocked head have landed (even if another
        # request's lookahead ack remains in flight); re-enter admission now.
        return None
    if getattr(head, "to_finish", None) is not None:
        return None
    step_epoch = int(getattr(tree_cache, "_tpu_defer_step_epoch", 0))
    start_step = getattr(head, "_tpu_defer_start_step", None)
    if start_step is None or (step_epoch - start_step) >= max_steps:
        return None
    _get_lookahead_stats(tree_cache).defer_fastpath_skips += 1
    _maybe_lookahead_on_defer_tick(scheduler, running_batch)
    return True


def record_pre_build_seq(scheduler, *args, **kwargs):
    del args, kwargs
    if not _watermark_gating_enabled():
        return
    ctx = _lookahead_context(scheduler)
    scheduler._tpu_hicache_pre_build_seq = ctx[2].latest_seq if ctx is not None else -1


def stamp_and_lookahead_after_prefill_build(result, scheduler, *args, **kwargs):
    del args, kwargs
    if not _watermark_gating_enabled():
        return None
    ctx = _lookahead_context(scheduler)
    if ctx is None:
        return None
    tree_cache, controller, counter = ctx
    pre_build_seq = getattr(scheduler, "_tpu_hicache_pre_build_seq", -1)
    post_build_seq = counter.latest_seq
    batch = getattr(result, "batch_to_run", None)
    running_batch = getattr(result, "running_batch", None)
    if batch is not None:
        batch._tpu_hicache_pre_build_seq = pre_build_seq
        batch._tpu_hicache_load_seq = post_build_seq
        if int(getattr(batch, "hicache_consumer_index", -1)) >= 0:
            _get_lookahead_stats(tree_cache).admit_sync_loads += 1
    if tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK.get():
        # While running_batch is full (batch is None), get_new_batch_prefill
        # exits early on every decode step; skip re-scanning waiting_queue
        # unless lockstep queue/batch/ack state changed so decode steps do not
        # repeatedly copy 100k-1M token prompt lists and walk the radix tree.
        skip_empty_rescan = False
        if (
            batch is None
            and running_batch is not None
            and getattr(running_batch, "batch_is_full", False)
        ):
            scan_key = _lookahead_scan_key(scheduler, controller, running_batch)
            if getattr(scheduler, "_tpu_lookahead_last_scan_key", None) == scan_key:
                skip_empty_rescan = True
        if not skip_empty_rescan:
            _maybe_start_lookahead_load_back(
                scheduler,
                tree_cache,
                controller,
                counter,
                running_batch=running_batch,
                admitted_batch=batch,
            )
            scheduler._tpu_lookahead_last_scan_key = _lookahead_scan_key(
                scheduler, controller, running_batch
            )
    # PD prefill loops (e.g. event_loop_pp_disagg_prefill) call
    # get_new_batch_prefill() directly without get_next_batch_to_run(), so
    # also tick the 60s stats logger here (single monotonic-time guard).
    _maybe_log_lookahead_stats(tree_cache, counter)
    return None


def _batch_prefix_page_ids(scheduler, tree_cache, batch) -> PageIdsByPool | None:
    """Extract the host-resident KV page IDs read by ``batch``'s cached prefix
    (across Full KV, SWA, and DRAFT_SWA pools) without any device-to-host read.

    Returns:
        - ``{pool: frozenset()}`` for every KV page pool when every request in
          ``batch`` is purely cold (``prefix_len == 0``), allowing cold batches
          to skip waiting on unrelated in-flight lookahead DMAs.
        - A per-pool mapping of read page IDs when ``req_to_token`` and any
          active SWA/sidecar mappings are host-resident.
        - ``None`` when metadata is incomplete or non-CPU, forcing a
          conservative unscoped watermark wait on ``BatchGateCounter``.
    """
    reqs = getattr(batch, "reqs", None)
    if reqs is None:
        return None
    prefix_lens = getattr(batch, "prefix_lens", None)
    if prefix_lens is not None:
        if len(prefix_lens) != len(reqs):
            return None
        resolved_prefix_lens = [int(p) for p in prefix_lens]
    else:
        resolved_prefix_lens = []
        for req in reqs:
            p_len = getattr(req, "prefix_len", None)
            if p_len is None:
                return None
            resolved_prefix_lens.append(int(p_len))

    if not any(p > 0 for p in resolved_prefix_lens):
        return {pool: frozenset() for pool in _KV_PAGE_POOLS}

    req_to_token_pool = getattr(scheduler, "req_to_token_pool", None)
    req_to_token = getattr(req_to_token_pool, "req_to_token", None)
    if not isinstance(req_to_token, torch.Tensor) or req_to_token.device.type != "cpu":
        return None

    allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    page_size = int(getattr(tree_cache, "page_size", 0) or 0)
    if allocator is None or page_size <= 0:
        return None

    swa_alloc = getattr(allocator, "swa_attn_allocator", None)
    full_to_swa = None
    swa_page_size = page_size
    sidecar = None
    if swa_alloc is not None:
        full_to_swa = getattr(allocator, "full_to_swa_index_mapping", None)
        swa_page_size = int(getattr(swa_alloc, "page_size", page_size) or page_size)
        if (
            not isinstance(full_to_swa, torch.Tensor)
            or full_to_swa.device.type != "cpu"
            or swa_page_size <= 0
        ):
            return None
        sidecar = getattr(allocator, "draft_swa_sidecar", None)
        if sidecar is not None:
            sc_mapping = getattr(sidecar, "mapping", None)
            if sc_mapping is not None and (
                not isinstance(sc_mapping, torch.Tensor)
                or sc_mapping.device.type != "cpu"
            ):
                return None

    step = math.gcd(page_size, swa_page_size) if swa_alloc is not None else page_size
    if step <= 0:
        return None

    full_pages: set[int] = set()
    swa_pages: set[int] = set()
    draft_swa_pages: set[int] = set()

    for req, p_len in zip(reqs, resolved_prefix_lens, strict=True):
        if p_len <= 0:
            continue
        req_kv = getattr(req, "kv", None)
        row = getattr(req_kv, "req_pool_idx", None) if req_kv is not None else None
        if row is None:
            row = getattr(req, "req_pool_idx", None)
        if row is None or int(row) < 0:
            return None
        slots = req_to_token[int(row), :p_len:step]
        full_slots = slots[slots > 0]
        if full_slots.numel() == 0:
            continue
        full_pages.update((full_slots // page_size).tolist())

        if full_to_swa is not None:
            swa_slots = full_to_swa[full_slots]
            valid_swa = swa_slots[swa_slots > 0]
            swa_page_ids = (
                valid_swa // swa_page_size if valid_swa.numel() > 0 else valid_swa
            )
            if swa_page_ids.numel() > 0:
                swa_pages.update(swa_page_ids.tolist())
            if sidecar is not None:
                sc_mapping = getattr(sidecar, "mapping", None)
                sc_page_size = int(
                    getattr(sidecar, "page_size", swa_page_size) or swa_page_size
                )
                if sc_mapping is not None and sc_page_size > 0:
                    sc_slots = sc_mapping[full_slots]
                    valid_sc = sc_slots[sc_slots > 0]
                    if valid_sc.numel() > 0:
                        draft_swa_pages.update((valid_sc // sc_page_size).tolist())
                translate_pages = getattr(sidecar, "translate_pages", None)
                if translate_pages is not None and swa_page_ids.numel() > 0:
                    tr = translate_pages(swa_page_ids)
                    valid_tr = tr[tr > 0]
                    if valid_tr.numel() > 0:
                        draft_swa_pages.update(valid_tr.tolist())
            elif swa_page_ids.numel() > 0:
                draft_swa_pages.update(swa_page_ids.tolist())

    result: PageIdsByPool = {PoolName.KV: frozenset(full_pages)}
    if swa_alloc is not None:
        result[PoolName.SWA] = frozenset(swa_pages)
        result[PoolName.DRAFT_SWA] = frozenset(draft_swa_pages)
    return result


def gate_lookahead_before_run_batch(scheduler, batch, *args, **kwargs):
    del args, kwargs
    if not _watermark_gating_enabled():
        return
    ctx = _lookahead_context(scheduler)
    if ctx is None:
        return
    tree_cache, _, counter = ctx
    forward_mode = getattr(batch, "forward_mode", None)
    if forward_mode is not None and forward_mode.is_decode():
        # Decode batches only read already-resident KV pages and may reuse a
        # ScheduleBatch object promoted from an earlier prefill step. Clear both
        # the watermark and any stale batch slot consumer index so draft/decode
        # forwards never re-wait on an old prefill slot.
        counter.set_consumer_watermark(-1)
        counter.set_consumer(-1)
        if getattr(batch, "hicache_consumer_index", -1) >= 0:
            batch.hicache_consumer_index = -1
        return
    pre_build_seq = getattr(batch, "_tpu_hicache_pre_build_seq", -1)
    post_build_seq = getattr(batch, "_tpu_hicache_load_seq", -1)
    batch_pages = _batch_prefix_page_ids(scheduler, tree_cache, batch)
    # CompiledForwardShim calls ``counter.wait()`` before every forward, which
    # waits on overlapping loads up to ``post_build_seq`` even when
    # ``hicache_consumer_index == -1``. Decode batches carry ``-1`` and never
    # wait on waiting-queue lookahead.
    counter.set_consumer_watermark(post_build_seq, page_ids_by_pool=batch_pages)
    # PD prefill early-send runs inside ``run_batch`` before
    # ``CompiledForwardShim`` and only clips this batch's own
    # ``hicache_load_page_ids``; wait for overlapping prior lookahead loads
    # (``<= pre_build_seq``) when any request in this batch has a cached prefix
    # so early-send never reads half-DMA'd KV pages (purely cold batches have no
    # cached prefix to send).
    reqs = getattr(batch, "reqs", None)
    prefix_lens = getattr(batch, "prefix_lens", None)
    has_prefix_hit = (
        reqs is None
        or (prefix_lens is not None and any(int(p) > 0 for p in prefix_lens))
        or (
            prefix_lens is None
            and any(int(getattr(r, "prefix_len", 1) or 0) > 0 for r in reqs)
        )
    )
    if (
        getattr(scheduler, "disaggregation_mode", None) == DisaggregationMode.PREFILL
        and pre_build_seq >= 0
        and has_prefix_hit
    ):
        counter.wait_up_to(pre_build_seq, page_ids_by_pool=batch_pages)


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.managers.scheduler.Scheduler.get_next_batch_to_run",
            advance_defer_step_epoch,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._should_defer_prefill",
            fastpath_defer_unready_prefill,
            HookType.AFTER,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.get_new_batch_prefill",
            record_pre_build_seq,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.get_new_batch_prefill",
            stamp_and_lookahead_after_prefill_build,
            HookType.AFTER,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.run_batch",
            gate_lookahead_before_run_batch,
            HookType.BEFORE,
        ),
    ]
