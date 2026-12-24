# SPDX-License-Identifier: Apache-2.0
"""Deterministic head-of-line (HOL) waiting-queue bypass for PD prefill workers.

Why: On disaggregated PP8 prefill workers under FCFS, an oversized prompt at
     ``waiting_queue[0]`` (for example, a 738k-token cold prompt requiring ~20%
     of the entire HBM KV pool) can fail ``PrefillAdder``'s memory budget check
     while earlier finished prefills drain to Decode. Because ``get_new_batch_prefill``
     breaks on the first ``AddReqResult.NO_TOKEN``, small high-cache-hit warm
     turns queued behind it stall with idle TPU chips until enough KV frees for
     the oversized head.
How: ``HookType.AROUND`` on
     ``sglang.srt.managers.schedule_policy.SchedulePolicy.calc_priority``.
     When ``SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS > 0`` on a PD prefill
     worker, queries the same stage-agreed ``create_prefill_budget`` oracle
     used by ``PrefillAdder`` (``ChainAllocator.admits`` on unified memory —
     zero rank-local HBM reads, preserving ``STAGE_CAPACITY_AGREEMENT`` across
     all PP stages). If ``ordered[0]`` does not fit, promotes the first fitting
     later candidate within both ``max_skips`` and a cumulative bypassed-token
     cap (``head_ratio * head_demand``), tracking bypass counters directly on
     the head ``Req`` object so aborted/completed requests never leak state.
Upstream PR or issue: none.
Remove when: core ``SchedulePolicy`` / ``PrefillAdder`` natively supports
             bounded stage-agreed memory-aware HOL bypass on prefill workers.
"""

from __future__ import annotations

import logging
import time
from array import array
from collections.abc import Callable
from typing import Any

from sglang.srt.environ import envs as core_envs
from sglang.srt.managers.schedule_policy import CLIP_MAX_NEW_TOKENS
from sglang.srt.mem_cache.base_prefix_cache import (
    MatchPrefixParams,
    MatchResult,
    zero_match_result,
)
from sglang.srt.mem_cache.capacity import capacity_decision, create_prefill_budget
from sglang.srt.mem_cache.common import _req_radix_key
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.runtime_context import get_context, get_disagg, get_schedule
from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

_TARGET = "sglang.srt.managers.schedule_policy.SchedulePolicy.calc_priority"
_LOG_INTERVAL_S = 60.0

# Request-attached attribute names (no hook-local dict; GC'd with Req).
_ATTR_SKIP_COUNT = "_tpu_hol_skip_count"
_ATTR_BYPASSED_TOKENS = "_tpu_hol_bypassed_tokens"
_ATTR_LAST_PROMOTED_RID = "_tpu_hol_last_promoted_rid"


class _HolBypassTelemetry:
    """Periodic summary counters for prefill HOL admission bypass."""

    def __init__(self, log_interval_s: float = _LOG_INTERVAL_S) -> None:
        self._log_interval_s = log_interval_s
        self._last_log_t = 0.0
        self.head_blocked_ticks = 0
        self.bypasses = 0
        self.reused_pending_promotions = 0
        self.skip_cap_hits = 0
        self.ratio_cap_hits = 0
        self.bypassed_tokens_total = 0

    def maybe_log(self, now: float | None = None) -> None:
        if self.head_blocked_ticks == 0:
            return
        t = time.monotonic() if now is None else now
        if self._last_log_t == 0.0:
            self._last_log_t = t
            return
        if t - self._last_log_t < self._log_interval_s:
            return
        logger.info(
            "prefill_hol_bypass: blocked_ticks=%d bypasses=%d reused=%d "
            "skip_cap_hits=%d ratio_cap_hits=%d avg_bypass_tok=%.0f",
            self.head_blocked_ticks,
            self.bypasses,
            self.reused_pending_promotions,
            self.skip_cap_hits,
            self.ratio_cap_hits,
            (self.bypassed_tokens_total / self.bypasses) if self.bypasses else 0.0,
        )
        self._last_log_t = t


_telemetry = _HolBypassTelemetry()


def _resolve_chunk_limit() -> int | None:
    """Return the configured chunked_prefill_size when published, else None."""
    ctx = get_context()
    if not ctx.is_config_namespace_published("schedule"):
        return None
    chunk_size = int(getattr(get_schedule(), "chunked_prefill_size", 0) or 0)
    return chunk_size if chunk_size > 0 else None


def _is_prefill_disagg() -> bool:
    ctx = get_context()
    if not ctx.is_config_namespace_published("disagg"):
        return False
    return get_disagg().disaggregation_mode == "prefill"


def _req_token_ids(req: Any) -> array:
    """Return ``origin_input_ids + output_ids`` as ``array('q')`` for ``RadixKey``.

    ``RadixKey.match_at`` asserts exact container type equality against tree
    node keys (``array('q')`` in ``UnifiedRadixCache`` / ``RadixCache``).
    Returns ``origin_input_ids`` directly without an O(context) copy when
    ``output_ids`` is empty and ``origin_input_ids`` is already ``array('q')``.
    """
    origin = req.origin_input_ids
    output = req.output_ids
    if not output:
        if isinstance(origin, array) and origin.typecode == "q":
            return origin
        return array("q", origin)
    if (
        isinstance(origin, array)
        and origin.typecode == "q"
        and isinstance(output, array)
        and output.typecode == "q"
    ):
        return origin + output
    combined = array("q", origin)
    combined.extend(output)
    return combined


def _match_req_prefix(tree_cache: Any, req: Any) -> MatchResult:
    """Match ``req`` against ``tree_cache`` without mutating ``req``."""
    if getattr(req, "positional_embed_overrides", None) is not None:
        token_ids = array("q")
        max_prefix_len = None
    else:
        token_ids = _req_token_ids(req)
        compute_max = getattr(req, "_compute_max_prefix_len", None)
        max_prefix_len = (
            int(compute_max(len(token_ids))) if callable(compute_max) else None
        )
    match_result = tree_cache.match_prefix(
        MatchPrefixParams(
            key=_req_radix_key(
                tree_cache, req, token_ids, max_prefix_len=max_prefix_len
            )
        )
    )
    if core_envs.SGLANG_RADIX_FORCE_MISS.get():
        match_result = zero_match_result(
            tree_cache, match_result, extra_key=getattr(req, "extra_key", None)
        )
    return match_result


def _req_max_new_tokens(req: Any) -> int:
    sampling_params = getattr(req, "sampling_params", None)
    max_new = int(getattr(sampling_params, "max_new_tokens", 1) or 0)
    output_len = len(getattr(req, "output_ids", ()))
    return min(max(max_new - output_len, 0), CLIP_MAX_NEW_TOKENS)


@capacity_decision
def _check_req_fits(
    budget: Any,
    tree_cache: Any,
    allocator: Any,
    req: Any,
    chunk_limit: int | None,
) -> tuple[bool, int]:
    """Query whether ``req`` fits ``budget`` using only stage-agreed capacity.

    Temporarily pins ``req``'s matched device prefix node during the check (as
    ``PrefillAdder.add_one_req`` does) so a warm request's own resident prefix
    is never counted as evictable space, then releases the lock before returning.

    Args:
        budget: Stage-agreed ``PrefillBudget`` or ``ChainPrefillBudget``.
        tree_cache: Prefix cache shared identically across all PP stages.
        allocator: Token-to-KV pool allocator backing ``budget``.
        req: Candidate waiting request (not mutated).
        chunk_limit: Scheduler's ``chunked_prefill_size`` in tokens, or None.

    Returns:
        ``(fits, new_kv_tokens)`` where ``new_kv_tokens`` is the page-overhead
        inclusive count of new FULL-KV tokens ``req`` will materialize into HBM.
    """
    input_tokens = len(req.origin_input_ids) + len(req.output_ids)
    match_result = _match_req_prefix(tree_cache, req)
    if hasattr(req, "_compute_max_prefix_len"):
        max_prefix = int(req._compute_max_prefix_len(input_tokens))
    else:
        max_prefix = max(input_tokens - 1, 0)
    device_prefix = min(int(match_result.device_prefix_len), max_prefix)
    raw_host_hit = int(getattr(match_result, "host_hit_length", 0) or 0)
    host_hit = min(raw_host_hit, max(max_prefix - device_prefix, 0))
    extend_len = max(input_tokens - device_prefix - host_hit, 0)
    max_new = _req_max_new_tokens(req)
    page_size = int(getattr(budget, "page_size", getattr(allocator, "page_size", 1)))

    slot_reserve_fn = getattr(allocator, "request_slot_reserve", None)
    kv_meta = getattr(req, "kv", None)
    has_req_slot = getattr(kv_meta, "req_pool_idx", None) is not None
    slot_reserve = (
        int(
            slot_reserve_fn(
                has_req_pool_slot=has_req_slot,
                prefill_tokens=input_tokens,
            )
        )
        if callable(slot_reserve_fn)
        else 0
    )

    new_kv_tokens = extend_len + host_hit + page_size
    total_tokens = extend_len + host_hit + max_new + page_size + slot_reserve

    state_slots = 0
    held_state_slots = 0
    if getattr(budget, "has_state_slots", False):
        state_slots = int(budget.request_state_slots(req)) + int(
            getattr(match_result, "mamba_host_hit_length", 0) or 0
        )
        held_state_slots = int(budget.request_held_state_slots(req))
        if not budget.state_slots_fit(state_slots):
            return False, new_kv_tokens

    request_rows = int(budget.request_rows(req))
    window_hits = dict(getattr(match_result, "window_host_hit_lengths", None) or {})
    last_node = getattr(match_result, "last_device_node", None)
    lock_fn = getattr(tree_cache, "lock", None)
    unlock_fn = getattr(tree_cache, "unlock", None)
    lock_token = None
    locked = False
    if last_node is not None and callable(lock_fn) and callable(unlock_fn):
        lock_token = lock_fn(last_node)
        locked = True
    try:
        fits, _ = budget.check_prefill(
            extend_input_len=extend_len,
            total_tokens=total_tokens,
            state_slots=state_slots,
            request_rows=request_rows,
            max_new_tokens=max_new,
            input_tokens=input_tokens,
            chunk_limit=chunk_limit,
            window_host_hit_lengths=window_hits,
            host_hit_tokens=host_hit,
            held_state_slots=held_state_slots,
        )
    finally:
        if locked:
            unlock_fn(lock_token)
    return bool(fits), new_kv_tokens


def apply_prefill_hol_bypass(
    policy: Any,
    ordered: list[Any],
    running_batch: Any = None,
    *,
    max_skips: int,
    head_ratio: float,
    scan_limit: int,
    chunk_limit: int | None = None,
    telemetry: _HolBypassTelemetry | None = None,
) -> list[Any]:
    """Deterministically promote one fitting waiting request past a blocked head.

    Every PP stage invokes ``calc_priority`` with the same ``waiting_queue``,
    ``running_batch``, and ``tree_cache`` and queries the stage-agreed
    ``PrefillBudget`` (``ChainAllocator.admits``), guaranteeing identical queue
    order and per-request bypass counters on all pipeline stages.

    Args:
        policy: Scheduler ``SchedulePolicy`` instance.
        ordered: Priority-ordered list of waiting ``Req`` objects.
        running_batch: Current running ``ScheduleBatch``, if any.
        max_skips: Maximum times a blocked head may be bypassed (<= 0 disables).
        head_ratio: Max cumulative bypassed new-KV tokens as a fraction of the
            head request's own new-KV demand (<= 0 disables the ratio cap).
        scan_limit: Maximum waiting entries behind head to scan.
        chunk_limit: Optional override for ``chunked_prefill_size`` in tests.
        telemetry: Optional counter sink (defaults to module telemetry).
    """
    if max_skips <= 0 or len(ordered) < 2:
        return ordered
    if getattr(policy, "_bounded_active", False):
        return ordered
    tree_cache = getattr(policy, "tree_cache", None)
    if tree_cache is None or getattr(tree_cache, "disable", True):
        return ordered
    allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    if allocator is None:
        return ordered

    budget = create_prefill_budget(allocator, tree_cache)
    if running_batch is not None and getattr(running_batch, "reqs", None):
        budget.total_offset += sum(_req_max_new_tokens(r) for r in running_batch.reqs)

    eff_chunk_limit = _resolve_chunk_limit() if chunk_limit is None else chunk_limit
    head = ordered[0]
    head_fits, head_demand = _check_req_fits(
        budget, tree_cache, allocator, head, eff_chunk_limit
    )
    if head_fits:
        return ordered

    stats = _telemetry if telemetry is None else telemetry
    stats.head_blocked_ticks += 1
    window_end = min(len(ordered), 1 + max(1, int(scan_limit)))

    # If a request we already promoted ahead of ``head`` on the prior tick is
    # still queued (e.g. a continuing chunk spent the pass's compute budget),
    # keep it at index 0 without double-charging ``head``'s skip budget.
    last_promoted_rid = getattr(head, _ATTR_LAST_PROMOTED_RID, None)
    if last_promoted_rid is not None:
        for idx in range(1, window_end):
            cand = ordered[idx]
            if getattr(cand, "rid", None) == last_promoted_rid:
                cand_fits, _ = _check_req_fits(
                    budget, tree_cache, allocator, cand, eff_chunk_limit
                )
                if cand_fits:
                    stats.reused_pending_promotions += 1
                    stats.maybe_log()
                    return [cand, *ordered[:idx], *ordered[idx + 1 :]]
                break

    skips = int(getattr(head, _ATTR_SKIP_COUNT, 0))
    if skips >= max_skips:
        stats.skip_cap_hits += 1
        stats.maybe_log()
        return ordered

    bypassed = int(getattr(head, _ATTR_BYPASSED_TOKENS, 0))
    enforce_ratio = head_ratio > 0.0
    bypass_cap = int(head_demand * head_ratio) if enforce_ratio else 0
    respect_priority = bool(getattr(policy, "enable_priority_scheduling", False))
    head_priority = getattr(head, "priority", None)
    saw_ratio_reject = False

    for idx in range(1, window_end):
        cand = ordered[idx]
        if respect_priority and getattr(cand, "priority", None) != head_priority:
            continue
        cand_fits, cand_demand = _check_req_fits(
            budget, tree_cache, allocator, cand, eff_chunk_limit
        )
        if not cand_fits:
            continue
        if enforce_ratio and (bypassed + cand_demand) > bypass_cap:
            saw_ratio_reject = True
            continue
        setattr(head, _ATTR_SKIP_COUNT, skips + 1)
        setattr(head, _ATTR_BYPASSED_TOKENS, bypassed + cand_demand)
        setattr(head, _ATTR_LAST_PROMOTED_RID, getattr(cand, "rid", None))
        stats.bypasses += 1
        stats.bypassed_tokens_total += cand_demand
        stats.maybe_log()
        return [cand, *ordered[:idx], *ordered[idx + 1 :]]

    if saw_ratio_reject:
        stats.ratio_cap_hits += 1
    stats.maybe_log()
    return ordered


def calc_priority_with_hol_bypass(
    original_fn: Callable[..., Any],
    self: Any,
    waiting: Any,
    running_batch: Any = None,
    *args: Any,
    **kwargs: Any,
) -> Any:
    ordered = original_fn(self, waiting, running_batch, *args, **kwargs)
    max_skips = envs.SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS.get()
    if max_skips <= 0 or len(ordered) < 2 or not _is_prefill_disagg():
        return ordered
    return apply_prefill_hol_bypass(
        self,
        ordered,
        running_batch,
        max_skips=max_skips,
        head_ratio=envs.SGLANG_TPU_PREFILL_HOL_BYPASS_HEAD_RATIO.get(),
        scan_limit=envs.SGLANG_TPU_PREFILL_HOL_BYPASS_SCAN_LIMIT.get(),
    )


def hook_specs() -> list[tuple[str, Any, HookType]]:
    if envs.SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS.get() <= 0:
        return []
    return [(_TARGET, calc_priority_with_hol_bypass, HookType.AROUND)]
