# SPDX-License-Identifier: Apache-2.0
"""Opt-in admission and preallocation pacing for disaggregated Decode on TPU.

Why: In long-context AgentX P/D workloads, (1) Prefill releases waves of 7-12
     ready requests simultaneously; admitting all in one scheduler step causes
     multi-second main-thread pauses that degrade p90 bottom interactivity.
     (2) Without prealloc caps, Decode preallocates 20+ in-flight transfer
     requests at once, driving HBM usage above 90% and evicting active prefix
     cache. (3) During synchronized multi-turn wake-ups (e.g., idle-gap caps),
     FIFO preallocation lets 15-24 giant cold prompts (>16k tokens, unseen
     session_id) fill all in-flight prealloc slots and pin 85%-96% of Decode HBM
     while Prefill grinds through millions of uncached tokens, starving warm
     follow-up turns from ever reaching Prefill's shortest-prefill-first queue.
How: Registers optional ``HookType.AROUND`` wrappers when configured (> 0):
     - ``SGLANG_TPU_DECODE_MAX_ADMIT_PER_STEP`` wraps
       ``SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch`` to clamp
       effective ``max_running_requests`` to ``curr_batch_size + limit`` for the
       duration of the call so at most ``limit`` new requests enter per step.
     - ``SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC`` /
       ``SGLANG_TPU_DECODE_PREALLOC_WARM_FIRST`` /
       ``SGLANG_TPU_DECODE_MAX_COLD_INFLIGHT_PREALLOC`` /
       ``SGLANG_TPU_DECODE_MAX_DRAM_WARM_INFLIGHT_PREALLOC`` /
       ``SGLANG_TPU_DECODE_PREALLOC_MAX_FULL_USAGE`` wraps
       ``DecodePreallocQueue.move_preallocated`` with a budgeted proxy around
       ``req_to_metadata_buffer_idx_allocator`` and (when warm-first or tier
       capping is enabled) deterministic TP-lockstep reordering after
       ``_update_handshake_waiters`` so HBM-warm, DRAM-warm (opaque offload
       backing tree or incremental seen session), and short prompts preallocate
       ahead of heavy cold starts with independent per-tier caps and HBM/usage
       safety gates.
     - ``SGLANG_TPU_DECODE_DEFER_PREALLOC`` wraps
       ``SchedulerDisaggregationDecodeMixin.process_decode_queue`` (activating
       core's native ``defer_prealloc=True`` seam on single-stage overlap
       decode so ``move_transferred`` runs before ``run_batch`` and
       ``_preallocate_new_requests`` overlaps with the launched TPU forward)
       and ``SchedulerDisaggregationDecodeMixin._preallocate_new_requests``
       (entering ``KVFreeFence.launched_pending_batch`` while running between
       ``run_batch`` and ``on_forward_launched``). Mutually exclusive with
       ``SGLANG_TPU_DECODE_STAGGER_PREALLOC``.
     Zero hooks are registered when all env vars are unset or disabled.
Upstream PR or issue: none (TPU P/D tail-latency pacing hook; candidate seam on
                      DecodePreallocQueue / SchedulerDisaggregationDecodeMixin).
Remove when: core disaggregated Decode exposes native admission and prealloc
             pacing knobs.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable

from sglang.srt.plugins.hook_registry import HookType
from sglang_tpu.envs import envs

# Prompts at or below 16,384 tokens (two 8192-token PP8 prefill chunks) finish
# quickly even when cold and are not throttled as heavy cold starts.
_DEFAULT_COLD_TOKEN_THRESHOLD = 16384
# Promote a waiting heavy cold request after this many other preallocations
# complete (when a cold slot is available) so warm traffic never starves it.
_DEFAULT_MAX_COLD_AGING_SKIPS = 24
# Default bounded FIFO backfill skips allowed past a non-fitting waiting head
# under the running sigma-seq admission cap.
_DEFAULT_SIGMA_BACKFILL_SKIPS = 8
# Oversize head prompts (L > sigma_budget) enter once running sigma drops to
# this fraction of sigma_budget instead of draining the batch to bs=0.
_OVERSIZE_HEAD_SIGMA_FRACTION = 0.25
# Companion prealloc pipeline sigma hysteresis multipliers (relative to
# max_running_sigma_seq), measured over running_batch + waiting_queue only:
# pause Tier-1/2 at 1.4x, resume at 1.25x, hard-cap Lane C at 1.6x so parked
# waiting_queue KV never stalls HBM. Excludes transfer_queue (dst), which is
# bounded independently by max_prealloc_hbm_ratio, max_full_usage, and
# max_inflight.
_SIGMA_PREALLOC_PAUSE_MULTIPLIER = 1.4
_SIGMA_PREALLOC_RESUME_MULTIPLIER = 1.25
_SIGMA_PREALLOC_HARD_MULTIPLIER = 1.6
# In two-lane prealloc mode, Tier-0 (HBM-warm / short <=16k) bypass slots stay
# open until active Decode KV usage reaches 0.90 (10% HBM headroom for active
# decode growth) and projected pre-allocated usage stays below 0.80 (>=20% HBM
# headroom for running decode batches), while Lane C (Tier-1/2) hard-pauses at
# min(0.75, ratio + 0.12).
_TIER0_HARD_FULL_USAGE = 0.90
_TIER0_HARD_PREALLOC_RATIO = 0.80
_TWO_LANE_HARD_RATIO_OFFSET = 0.12
_TWO_LANE_MAX_HARD_RATIO = 0.75
# Minimum dispatch-count age before a starving Tier-1/Tier-2 request may
# override soft HBM/usage/per-tier caps while still respecting Lane-C open,
# projected 0.90/0.80 HBM safety ceilings, and physical KV capacity.
_STARVATION_OVERRIDE_MIN_AGE = 64
# Deterministic radix-tree probe caching across TP8 ranks: re-probe a queued
# request at most once every 8 _reorder_and_budget steps (~80-130ms at steady
# decode) and run at most 16 new tree probes per step so MainThread never stalls
# re-walking 48+ long prompts on every 10ms scheduler tick.
_PROBE_RECHECK_INTERVAL = 8
_PROBE_MAX_SCAN_ITEMS = 16
# Bounded LRU size for seen session IDs per DecodePreallocQueue instance.
_MAX_SEEN_SESSIONS = 8192


class _BudgetedMetadataAllocator:
    """Delegating proxy that caps new allocations within one move_preallocated call."""

    def __init__(self, orig: Any, budget: int | None) -> None:
        self._orig = orig
        self._budget: int | None = None if budget is None else max(0, int(budget))
        self._allocated = 0

    def set_budget(self, budget: int | None) -> None:
        self._budget = None if budget is None else max(0, int(budget))

    def available_size(self) -> int:
        if self._budget is None:
            return self._orig.available_size()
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


class _PreallocOrderState:
    """Deterministic per-queue state shared identically across all TP ranks."""

    def __init__(self) -> None:
        # Maps seen session_id -> last dispatched prompt_len so compaction
        # resets (prompt_len < prev_len) and giant uncached turns
        # (prompt_len - prev_len > cold_threshold) are classified as heavy cold
        # instead of bypassing the cold cap.
        self.seen_sessions: OrderedDict[str, int] = OrderedDict()
        self.tier0_rids: set[str] = set()
        self.cold_rids: set[str] = set()
        self.dram_warm_rids: set[str] = set()
        self.arrival_seq: dict[str, int] = {}
        self.first_seen_dispatch: dict[str, int] = {}
        # Deterministic per-rid cached tier probe: rid -> (tier, probe_step).
        self.probe_cache: dict[str, tuple[int, int]] = {}
        self.next_arrival = 0
        self.dispatch_count = 0
        self.probe_step = 0
        self.sigma_prealloc_paused = False

    def mark_session_seen(self, session_id: str, prompt_len: int = 0) -> None:
        if session_id in self.seen_sessions:
            self.seen_sessions[session_id] = prompt_len
            self.seen_sessions.move_to_end(session_id)
            return
        self.seen_sessions[session_id] = prompt_len
        while len(self.seen_sessions) > _MAX_SEEN_SESSIONS:
            self.seen_sessions.popitem(last=False)


def _extract_rid(item: Any) -> str | None:
    req = getattr(item, "req", item)
    return getattr(req, "rid", None)


def _preallocated_hbm_tokens(queue_obj: Any) -> int:
    """Return private HBM KV tokens reserved by in-flight transfers."""
    counts_fn = getattr(queue_obj, "pre_allocated_token_counts", None)
    if callable(counts_fn):
        full_tokens, _ = counts_fn()
        return int(full_tokens)
    return int(getattr(queue_obj, "num_tokens_pre_allocated", 0) or 0)


def _actual_uncached_tokens(dr: Any) -> int | None:
    """Return non-cached prompt tokens resolved during preallocation, if known."""
    req = getattr(dr, "req", dr)
    origin_ids = getattr(req, "origin_input_ids", None)
    prefix_match = getattr(dr, "prefix_match", None)
    if origin_ids is not None and prefix_match is not None:
        l1_len = getattr(prefix_match, "l1_prefix_len", None)
        if isinstance(l1_len, int):
            return max(0, len(origin_ids) - l1_len)
    return None


def _req_seq_len(item: Any) -> int:
    """Return deterministic sequence length ``len(origin_input_ids) + len(output_ids)``."""
    req = getattr(item, "req", item)
    origin_ids = getattr(req, "origin_input_ids", None)
    output_ids = getattr(req, "output_ids", None)
    return (len(origin_ids) if origin_ids is not None else 0) + (
        len(output_ids) if output_ids is not None else 0
    )


def _is_health_check(req: Any) -> bool:
    rid = getattr(req, "rid", None)
    if not isinstance(rid, str):
        return False
    from sglang.srt.constants import is_health_check_request

    return is_health_check_request(rid)


def _has_pending_host_restore(req: Any) -> bool:
    kv = getattr(req, "kv", None)
    return getattr(kv, "restore_done_event", None) is not None


def _current_full_token_usage(queue_obj: Any) -> float | None:
    """Return Decode's active KV pool usage (max of full and SWA windows,
    excluding evictable radix cache)."""
    scheduler = getattr(queue_obj, "scheduler", None)
    observer = getattr(scheduler, "pool_stats_observer", None)
    if observer is None or not hasattr(observer, "get_pool_stats"):
        return None
    stats = observer.get_pool_stats()
    usage = getattr(stats, "full_token_usage", None)
    best = float(usage) if isinstance(usage, (int, float)) else None
    kv_stats_fn = getattr(stats, "get_kv_token_stats", None)
    if callable(kv_stats_fn):
        _, kv_usage = kv_stats_fn()
        if isinstance(kv_usage, (int, float)):
            kv_f = float(kv_usage)
            best = kv_f if best is None else max(best, kv_f)
    return best


def _available_kv_capacity(queue_obj: Any) -> int | None:
    """Return deterministic TP-lockstep free + evictable full KV token capacity,
    or ``None`` when the queue does not expose a token allocator."""
    alloc = getattr(queue_obj, "token_to_kv_pool_allocator", None)
    if alloc is None:
        return None
    full_alloc = getattr(alloc, "full_attn_allocator", alloc)
    avail_fn = getattr(full_alloc, "available_size", None)
    if not callable(avail_fn):
        return None
    avail = avail_fn()
    if not isinstance(avail, int):
        return None
    tree_cache = getattr(queue_obj, "tree_cache", None)
    if tree_cache is None:
        scheduler = getattr(queue_obj, "scheduler", None)
        tree_cache = getattr(scheduler, "tree_cache", None)
    evictable = 0
    if tree_cache is not None:
        evictable_fn = getattr(tree_cache, "evictable_size", None)
        if callable(evictable_fn):
            ev = evictable_fn()
            if isinstance(ev, int):
                evictable = max(0, ev)
    return max(0, avail) + evictable


def _resolve_offload_cache(tree_cache: Any) -> Any:
    """Return Decode's paired opaque PP-peer offload tree if distinct, else None."""
    if tree_cache is None:
        return None
    try:
        from sglang_tpu.pd_decode_swa_hicache import opaque_offload_cache_of
    except Exception:
        return None
    offload = opaque_offload_cache_of(tree_cache)
    return offload if offload is not None and offload is not tree_cache else None


def _make_aligned_probe_key(tree_core: Any, req: Any, page_size: int) -> Any:
    """Build (and cache per-request) a zero-copy page-aligned RadixKey."""
    origin_ids = getattr(req, "origin_input_ids", None)
    if not origin_ids:
        return None
    is_eagle = bool(getattr(tree_core, "is_eagle", False))
    n_tokens = len(origin_ids)
    cached = getattr(req, "_tpu_probe_key_cache", None)
    if (
        cached is not None
        and cached[0] == page_size
        and cached[1] == is_eagle
        and cached[2] == n_tokens
    ):
        return cached[3]

    from sglang.srt.mem_cache.radix_cache import RadixKey

    key = RadixKey(
        origin_ids,
        getattr(req, "extra_key", None),
        cache_salt=getattr(req, "cache_salt", None),
    )
    key, _ = key.maybe_to_bigram_view(is_eagle)
    aligned_len = (len(key) // page_size) * page_size
    if aligned_len <= 0:
        aligned_key = None
    else:
        # Cap via ``limit`` instead of ``page_aligned()`` slicing so probing
        # queued 100k-600k prompts on Decode MainThread stays O(1) zero-copy.
        aligned_key = RadixKey(
            key.token_ids,
            key.extra_key,
            is_bigram=key.is_bigram,
            limit=aligned_len + (1 if key.is_bigram else 0),
            cache_salt=key.cache_salt,
        )
    try:
        req._tpu_probe_key_cache = (page_size, is_eagle, n_tokens, aligned_key)
    except Exception:
        pass
    return aligned_key


def _probe_hbm_prefix_len(tree_cache: Any, req: Any) -> int | None:
    """Read-only walk of Decode's HBM radix tree without splitting or touching LRU.

    Returns the number of prompt tokens currently resident in Decode HBM, or
    ``None`` when the cache backend does not expose a Python radix tree (falling
    back to session-history heuristics). Deterministic across all TP ranks.
    """
    if tree_cache is None or getattr(tree_cache, "disable", False):
        return None
    tree_core = getattr(tree_cache, "tree_core", tree_cache)
    root = getattr(tree_core, "root_node", None)
    page_size = getattr(tree_core, "page_size", None)
    if root is None or not isinstance(page_size, int) or page_size <= 0:
        return None
    key = _make_aligned_probe_key(tree_core, req, page_size)
    if key is None:
        return 0
    node = root
    offset = 0
    matched = 0
    while offset < len(key):
        child_key = key.child_key_at(offset, page_size)
        child = node.children.get(child_key)
        if child is None or getattr(child, "evicted", False):
            break
        prefix_len = child.key.match_at(key, offset, page_size=page_size)
        matched += prefix_len
        if prefix_len < len(child.key):
            break
        node = child
        offset += prefix_len
    return matched


def _node_has_settled_component_host_copy(node: Any, component: Any) -> bool:
    """Return True if ``node`` carries a settled host copy for ``component``.

    ``UnifiedTreeNode.component_data`` is a ``list[ComponentData]`` indexed by
    ``ComponentType`` (an ``int`` subclass); dict storage is also handled for
    lightweight mocks.
    """
    if getattr(node, "write_through_pending_id", None) is not None:
        return False
    comp_data = getattr(node, "component_data", None)
    if comp_data is not None:
        comp_idx = int(component)
        if isinstance(comp_data, dict):
            cd = comp_data.get(component)
        elif isinstance(comp_data, (list, tuple)) and len(comp_data) > comp_idx:
            cd = comp_data[comp_idx]
        else:
            cd = None
        return cd is not None and getattr(cd, "host_value", None) is not None
    return getattr(node, "host_value", None) is not None


def _node_has_settled_full_host_copy(node: Any) -> bool:
    """Return True if ``node`` carries a settled FULL KV host copy."""
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    return _node_has_settled_component_host_copy(node, ComponentType.FULL)


def _swa_window_tokens(tree_cache: Any, page_size: int) -> int:
    """Return page-aligned SWA window length in tokens when ``tree_cache`` is a
    hybrid SWA cache exposing ``supports_swa()`` and ``components[SWA]``, else 0."""
    supports_swa = getattr(tree_cache, "supports_swa", None)
    if not (callable(supports_swa) and supports_swa()):
        return 0
    components = getattr(tree_cache, "components", None)
    if components is None:
        return 0
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    swa_comp = (
        components.get(ComponentType.SWA)
        if isinstance(components, dict)
        else (
            components[int(ComponentType.SWA)]
            if isinstance(components, (list, tuple))
            and len(components) > int(ComponentType.SWA)
            else None
        )
    )
    window = getattr(swa_comp, "sliding_window_size", 0) if swa_comp is not None else 0
    if not isinstance(window, int) or window <= 0:
        return 0
    return -(-window // page_size) * page_size


def _probe_host_prefix_len(tree_cache: Any, req: Any) -> int | None:
    """Read-only walk of a host-backed radix tree (e.g. opaque PP offload DRAM).

    Nodes in Decode's opaque offload tree have no device HBM allocation
    (``evicted=True``) and store settled FULL host pages in
    ``component_data[ComponentType.FULL].host_value``. On hybrid SWA caches
    (``supports_swa()``), the returned prefix also requires an intact settled
    ``ComponentType.SWA`` tail window (matching ``deepest_host_backed_path``)
    so SWA-evicted sessions are never misclassified as DRAM-warm. Because
    landings and evictions run under TP lockstep, this probe is deterministic
    across all TP ranks.
    """
    if tree_cache is None or getattr(tree_cache, "disable", False):
        return None
    tree_core = getattr(tree_cache, "tree_core", tree_cache)
    root = getattr(tree_core, "root_node", None)
    page_size = getattr(tree_core, "page_size", None)
    if root is None or not isinstance(page_size, int) or page_size <= 0:
        return None
    key = _make_aligned_probe_key(tree_core, req, page_size)
    if key is None:
        return 0
    node = root
    offset = 0
    matched = 0
    matched_nodes: list[tuple[Any, int, int]] = []
    while offset < len(key):
        child_key = key.child_key_at(offset, page_size)
        child = node.children.get(child_key)
        if child is None or not _node_has_settled_full_host_copy(child):
            break
        prefix_len = child.key.match_at(key, offset, page_size=page_size)
        matched += prefix_len
        if prefix_len > 0:
            matched_nodes.append((child, prefix_len, matched))
        if prefix_len < len(child.key):
            break
        node = child
        offset += prefix_len
    if matched <= 0:
        return 0
    swa_window = _swa_window_tokens(tree_cache, page_size)
    if swa_window <= 0:
        return matched
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    # Mirror deepest_host_backed_path: step back from the deepest FULL-backed
    # node until the SWA tail window (min(cum_tokens, swa_window)) is whole.
    for idx in range(len(matched_nodes) - 1, -1, -1):
        cum_tokens = matched_nodes[idx][2]
        remaining = min(cum_tokens, swa_window)
        swa_ok = True
        for k in range(idx, -1, -1):
            cand_node, cand_len, _ = matched_nodes[k]
            if not _node_has_settled_component_host_copy(cand_node, ComponentType.SWA):
                swa_ok = False
                break
            remaining -= cand_len
            if remaining <= 0:
                break
        if swa_ok and remaining <= 0:
            return cum_tokens
    return 0


def _is_aborted(req: Any) -> bool:
    reason = getattr(req, "finished_reason", None)
    if reason is None:
        return False
    from sglang.srt.managers.req_types import FINISH_ABORT

    return isinstance(reason, FINISH_ABORT)


def make_prebuilt_admit_pacer(
    limit: int,
    *,
    max_running_sigma_seq: int = 0,
    max_backfill_skips: int = _DEFAULT_SIGMA_BACKFILL_SKIPS,
) -> Callable[..., Any]:
    """Build an AROUND hook limiting prebuilt admissions per scheduler step
    and/or summed running sequence length (``sigma_seq``).

    Args:
        limit: Max new user requests admitted per scheduler step (``<= 0``
            disables the per-step count cap).
        max_running_sigma_seq: Max summed sequence length (tokens) across the
            running decode batch when admitting new prebuilt requests (``<= 0``
            disables the sigma-seq gate). All TP ranks read identical request
            lengths and deterministic dispatch counters (zero wall-clock /
            rank-local checks).
        max_backfill_skips: Max bounded FIFO backfill admissions allowed to
            bypass a non-fitting head before reserving freed budget for it.
    """
    max_admit = int(limit)
    sigma_budget = max(0, int(max_running_sigma_seq))
    backfill_skips = max(0, int(max_backfill_skips))
    oversize_head_sigma = int(_OVERSIZE_HEAD_SIGMA_FRACTION * sigma_budget)

    def _pace_prebuilt_admit(
        original_fn: Callable[..., Any],
        self: Any,
        running_batch: Any,
        *args: Any,
        health_check_only: bool = False,
        **kwargs: Any,
    ) -> Any:
        if health_check_only or (max_admit <= 0 and sigma_budget <= 0):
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
        if sigma_budget <= 0:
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

        waiting_q = getattr(self, "waiting_queue", None)
        if waiting_q is None or len(waiting_q) == 0:
            return original_fn(
                self,
                running_batch,
                *args,
                health_check_only=health_check_only,
                **kwargs,
            )

        items = list(waiting_q)
        probes = [r for r in items if _is_health_check(r)]
        users = [r for r in items if not _is_health_check(r)]
        # Admit health-check probes unconditionally when no user traffic waits.
        if not users:
            return original_fn(
                self,
                running_batch,
                *args,
                health_check_only=health_check_only,
                **kwargs,
            )

        sigma_skips: dict[str, int] = getattr(self, "_tpu_sigma_skips", None)
        if sigma_skips is None:
            sigma_skips = {}
            self._tpu_sigma_skips = sigma_skips
        live_user_rids = {
            rid for r in users if (rid := getattr(r, "rid", None)) is not None
        }
        for stale_rid in set(sigma_skips) - live_user_rids:
            sigma_skips.pop(stale_rid, None)

        slot_cap = max(0, orig_max - curr_bs)
        if max_admit > 0:
            slot_cap = min(slot_cap, max_admit)

        running_sigma = sum(
            _req_seq_len(r) for r in running_batch.reqs if not _is_health_check(r)
        )
        # Presence check on restore_done_event only (never .is_set(), which is
        # rank-local and would break TP8 lockstep).
        ready_users = [r for r in users if not _has_pending_host_restore(r)]

        chosen: list[Any] = []
        if slot_cap > 0 and ready_users:
            head = ready_users[0]
            head_len = _req_seq_len(head)
            head_rid = getattr(head, "rid", None)
            head_fits = (
                curr_bs == 0
                or running_sigma + head_len <= sigma_budget
                or (head_len > sigma_budget and running_sigma <= oversize_head_sigma)
            )
            if head_fits:
                curr_sigma = running_sigma
                for req in ready_users:
                    if len(chosen) >= slot_cap:
                        break
                    req_len = _req_seq_len(req)
                    fits = (
                        (curr_bs + len(chosen) == 0)
                        or (curr_sigma + req_len <= sigma_budget)
                        or (
                            len(chosen) == 0
                            and req_len > sigma_budget
                            and curr_sigma <= oversize_head_sigma
                        )
                    )
                    if not fits:
                        break
                    chosen.append(req)
                    curr_sigma += req_len
                if head_rid is not None:
                    sigma_skips.pop(head_rid, None)
            elif backfill_skips > 0:
                skips_used = (
                    sigma_skips.get(head_rid, 0)
                    if head_rid is not None
                    else backfill_skips
                )
                backfill_cap = min(slot_cap, max(0, backfill_skips - skips_used))
                if backfill_cap > 0:
                    curr_sigma = running_sigma
                    for req in ready_users[1:]:
                        if len(chosen) >= backfill_cap:
                            break
                        req_len = _req_seq_len(req)
                        if curr_sigma + req_len <= sigma_budget:
                            chosen.append(req)
                            curr_sigma += req_len
                    if chosen and hasattr(waiting_q, "reorder"):
                        chosen_ids = {id(r) for r in chosen}
                        reordered = (
                            probes
                            + chosen
                            + [r for r in users if id(r) not in chosen_ids]
                        )
                        waiting_q.reorder(reordered)
                        if head_rid is not None:
                            sigma_skips[head_rid] = skips_used + len(chosen)
                    else:
                        chosen = []

        # Clamp explicitly to curr_bs + len(chosen) so a reordered backfill pass
        # never also admits the waiting head and violates sigma_budget.
        self.max_running_requests = min(orig_max, curr_bs + len(chosen))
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


def make_prealloc_inflight_cap(
    limit: int,
    *,
    warm_first: bool = False,
    max_cold_inflight: int = 0,
    max_dram_warm_inflight: int = 0,
    max_prealloc_per_step: int = 0,
    max_heavy_prealloc_per_step: int = 0,
    max_prealloc_hbm_ratio: float = 0.0,
    max_full_usage: float = 0.0,
    max_running_sigma_seq: int = 0,
    tier0_bypass_slots: int = 0,
    cold_token_threshold: int = _DEFAULT_COLD_TOKEN_THRESHOLD,
    max_cold_aging_skips: int = _DEFAULT_MAX_COLD_AGING_SKIPS,
) -> Callable[..., Any]:
    """Build an AROUND hook capping/ordering DecodePreallocQueue.move_preallocated.

    Args:
        limit: Max combined requests in ``transfer_queue + waiting_queue``
            (``<= 0`` disables the total cap). In two-lane mode
            (``tier0_bypass_slots > 0``), caps Lane C (Tier-1/Tier-2) while
            Tier 0 keeps its own reserved bypass slots.
        warm_first: When True (or when ``max_cold_inflight > 0``,
            ``max_dram_warm_inflight > 0``, or ``tier0_bypass_slots > 0``),
            reorder ``self.queue`` after TP-synchronized
            ``_update_handshake_waiters`` so warm turns and short prompts
            preallocate ahead of heavy cold starts, shortest prompt first
            within each tier.
        max_cold_inflight: Max simultaneous heavy cold requests held across
            ``transfer_queue + waiting_queue`` (``<= 0`` disables cold-only
            throttling).
        max_dram_warm_inflight: Max simultaneous Tier-1 DRAM-warm requests
            (missed Decode HBM, but matched in Decode's opaque offload DRAM or
            an incremental turn of a seen session). Setting ``> 0`` enables
            3-tier classification (Tier 0 HBM-warm, Tier 1 DRAM-warm, Tier 2
            true-cold); ``<= 0`` keeps legacy 2-tier classification.
        max_prealloc_per_step: Max requests preallocated within a single
            ``move_preallocated`` call (``<= 0`` disables per-step capping).
        max_prealloc_hbm_ratio: Max fraction of ``scheduler.max_total_num_tokens``
            that in-flight ``transfer_queue`` private KV allocations may occupy
            before new preallocations pause (``<= 0.0`` disables the cap). In
            3-tier single-lane mode, soft caps are ``ratio - 0.10`` for Tier 2,
            ``ratio`` for Tier 1, and ``min(0.65, ratio + 0.10)`` hard cap. In
            two-lane mode, Lane C hard-pauses at ``min(0.75, ratio + 0.12)``
            while Tier-0 bypass slots remain open up to ``full_usage < 0.90``.
            Never blocks when ``transfer_queue`` is empty.
        max_full_usage: Max active Decode ``full_token_usage`` (excluding
            evictable radix cache) above which Tier-1/Tier-2 heavy preallocs
            pause to prevent HBM eviction storms (``<= 0.0`` disables). Never
            blocks when ``transfer_queue`` is empty.
        tier0_bypass_slots: Reserved Tier-0 (HBM-warm or short ``<= 16k``)
            bypass slots active whenever ``full_usage < 0.90`` (or ``dst`` is
            empty), preventing Lane-C saturation or HBM hard caps from locking
            out warm follow-up turns. Cold aging promotes only within Lane C
            and never consumes Tier-0 slots. ``0`` keeps single-lane behavior.
        cold_token_threshold: Prompt token length (or uncached delta beyond
            matched prefix / previous session length) above which a request is
            classified as heavy cold.
        max_cold_aging_skips: Deterministic dispatch-count age threshold after
            which a waiting heavy cold request is promoted ahead of warm
            requests (or to the head of Lane C in two-lane mode) whenever a
            cold slot is available (and at ``2x`` this age, grants +1 overflow
            slot if Lane C and HBM/usage gates are clear).
    """
    max_inflight = int(limit)
    max_cold = int(max_cold_inflight)
    max_dram_warm = int(max_dram_warm_inflight)
    per_step_cap = max(0, int(max_prealloc_per_step))
    heavy_per_step = max(0, int(max_heavy_prealloc_per_step))
    hbm_ratio_cap = max(0.0, float(max_prealloc_hbm_ratio))
    full_usage_cap = max(0.0, float(max_full_usage))
    sigma_budget = max(0, int(max_running_sigma_seq))
    tier0_bypass = max(0, int(tier0_bypass_slots))
    use_two_lane = tier0_bypass > 0
    use_three_tier = max_dram_warm > 0
    use_ordering = bool(warm_first) or max_cold > 0 or use_three_tier or use_two_lane
    cold_threshold = max(0, int(cold_token_threshold))
    aging_skips = max(1, int(max_cold_aging_skips))

    def _cap_prealloc_inflight(
        original_fn: Callable[..., Any],
        self: Any,
        dst: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if (
            max_inflight <= 0
            and per_step_cap <= 0
            and heavy_per_step <= 0
            and hbm_ratio_cap <= 0.0
            and full_usage_cap <= 0.0
            and sigma_budget <= 0
            and not use_ordering
        ):
            return original_fn(self, dst, *args, **kwargs)

        inflight = len(dst) + len(self.scheduler.waiting_queue)
        hbm_cold_capped = False
        hbm_dram_warm_capped = False
        lane_c_hard_capped = False
        max_total_tokens = (
            int(getattr(self.scheduler, "max_total_num_tokens", 0) or 0)
            if len(dst) > 0
            else 0
        )
        prealloc_tokens = 0
        hard_ratio: float | None = None
        if (
            len(dst) > 0
            and max_total_tokens > 0
            and (hbm_ratio_cap > 0.0 or use_two_lane)
        ):
            prealloc_tokens = _preallocated_hbm_tokens(self)
        if hbm_ratio_cap > 0.0 and len(dst) > 0 and max_total_tokens > 0:
            if not use_ordering:
                hard_ratio = hbm_ratio_cap
                if prealloc_tokens >= int(hbm_ratio_cap * max_total_tokens):
                    lane_c_hard_capped = True
            elif use_three_tier:
                # 3-tier HBM gates: e.g. single-lane ratio=0.50 -> 0.40
                # cold soft, 0.50 DRAM-warm soft, 0.60 hard; two-lane
                # ratio=0.60 -> 0.50 cold soft, 0.60 DRAM-warm soft, 0.72
                # Lane-C hard (while Tier-0 bypass stays open < 0.90 usage
                # and < 0.80 projected prealloc usage).
                cold_ratio = max(0.0, hbm_ratio_cap - 0.10)
                hard_ratio = (
                    min(
                        _TWO_LANE_MAX_HARD_RATIO,
                        hbm_ratio_cap + _TWO_LANE_HARD_RATIO_OFFSET,
                    )
                    if use_two_lane
                    else min(0.65, hbm_ratio_cap + 0.10)
                )
                if prealloc_tokens >= int(cold_ratio * max_total_tokens):
                    hbm_cold_capped = True
                if prealloc_tokens >= int(hbm_ratio_cap * max_total_tokens):
                    hbm_dram_warm_capped = True
                if prealloc_tokens >= int(hard_ratio * max_total_tokens):
                    lane_c_hard_capped = True
            else:
                soft_cap_tokens = int(hbm_ratio_cap * max_total_tokens)
                hard_ratio = min(0.65, max(hbm_ratio_cap * 2.0, hbm_ratio_cap + 0.20))
                if prealloc_tokens >= soft_cap_tokens:
                    # Pause heavy cold admissions once preallocated private
                    # KV hits the soft ratio, while still letting warm
                    # follow-ups (which allocate only a few tail pages)
                    # sail through up to a hard HBM safety ceiling so they
                    # never stall behind giant cold transfers.
                    hbm_cold_capped = True
                    if prealloc_tokens >= int(hard_ratio * max_total_tokens):
                        lane_c_hard_capped = True

        full_usage: float | None = None
        if len(dst) > 0 and (full_usage_cap > 0.0 or use_two_lane):
            full_usage = _current_full_token_usage(self)
            if (
                full_usage_cap > 0.0
                and full_usage is not None
                and full_usage >= full_usage_cap
            ):
                if not use_ordering:
                    lane_c_hard_capped = True
                else:
                    # Pause full-KV Tier-1/Tier-2 allocations when active HBM
                    # usage is high so Decode never triggers an eviction storm;
                    # Tier-0 HBM-warm / short turns still proceed within the
                    # projected 0.90/0.80 safety ceilings.
                    hbm_cold_capped = True
                    hbm_dram_warm_capped = True

        tier0_max_full_tokens: int | None = (
            int(_TIER0_HARD_FULL_USAGE * max_total_tokens)
            if len(dst) > 0 and max_total_tokens > 0 and full_usage is not None
            else None
        )
        tier0_max_prealloc_tokens: int | None = (
            int(
                max(
                    _TIER0_HARD_PREALLOC_RATIO,
                    (hard_ratio + 0.08) if hard_ratio is not None else 0.0,
                )
                * max_total_tokens
            )
            if len(dst) > 0 and max_total_tokens > 0 and hbm_ratio_cap > 0.0
            else None
        )
        lane_c_hard_tokens: int | None = (
            int(hard_ratio * max_total_tokens)
            if len(dst) > 0 and max_total_tokens > 0 and hard_ratio is not None
            else None
        )
        tier0_prealloc_safe = (
            tier0_max_prealloc_tokens is None
            or prealloc_tokens < tier0_max_prealloc_tokens
        )
        tier0_hbm_safe = len(dst) == 0 or (
            (full_usage is None or full_usage < _TIER0_HARD_FULL_USAGE)
            and tier0_prealloc_safe
        )

        state: _PreallocOrderState | None = getattr(self, "_tpu_prealloc_state", None)
        if state is None:
            state = _PreallocOrderState()
            self._tpu_prealloc_state = state

        # Companion sigma-seq prealloc gate with hysteresis (pause Tier-1/2 at
        # 1.4x budget, resume at 1.25x, hard-cap Lane C at 1.6x) measured over
        # running_batch + waiting_queue only. Exclude transfer_queue (dst),
        # which normally holds ~2.0-2.5M tokens on healthy 1P2D Decode and is
        # already bounded by max_prealloc_hbm_ratio / max_full_usage /
        # max_inflight. Never blocks when waiting_queue is empty so a solo
        # prompt cannot deadlock; deterministic aging still overrides 1.4x when
        # HBM/usage gates are healthy.
        sigma_paused_heavy = False
        if sigma_budget > 0:
            waiting_q_check = getattr(self.scheduler, "waiting_queue", ())
            if len(waiting_q_check) == 0:
                state.sigma_prealloc_paused = False
            else:
                running_b = getattr(self.scheduler, "running_batch", None)
                running_reqs = (
                    ()
                    if running_b is None
                    or getattr(running_b, "is_empty", lambda: False)()
                    else getattr(running_b, "reqs", ())
                )
                pipeline_sigma = sum(
                    _req_seq_len(r) for r in running_reqs if not _is_health_check(r)
                ) + sum(
                    _req_seq_len(r) for r in waiting_q_check if not _is_health_check(r)
                )
                if pipeline_sigma >= int(
                    _SIGMA_PREALLOC_HARD_MULTIPLIER * sigma_budget
                ):
                    state.sigma_prealloc_paused = True
                    lane_c_hard_capped = True
                elif pipeline_sigma >= int(
                    _SIGMA_PREALLOC_PAUSE_MULTIPLIER * sigma_budget
                ):
                    state.sigma_prealloc_paused = True
                elif pipeline_sigma <= int(
                    _SIGMA_PREALLOC_RESUME_MULTIPLIER * sigma_budget
                ):
                    state.sigma_prealloc_paused = False
                if state.sigma_prealloc_paused and not lane_c_hard_capped:
                    if not use_ordering:
                        lane_c_hard_capped = True
                    else:
                        sigma_paused_heavy = True

        # Prune tracked rids that have left both transfer_queue (dst) and
        # waiting_queue so completed transfers queued behind running_batch
        # still hold their tier slots until admitted to Decode.
        live_rids = {rid for item in dst if (rid := _extract_rid(item)) is not None}
        waiting_q = getattr(self.scheduler, "waiting_queue", ())
        live_rids.update(
            rid for item in waiting_q if (rid := _extract_rid(item)) is not None
        )
        state.tier0_rids.intersection_update(live_rids)
        state.cold_rids.intersection_update(live_rids)
        state.dram_warm_rids.intersection_update(live_rids)

        if use_two_lane:
            # Reserved Tier-0 bypass slots do not consume Lane-C capacity,
            # while any Tier-0 requests above tier0_bypass count as borrowing
            # Lane-C slots so total inflight stays <= max_inflight + tier0_bypass.
            effective_tier0_reserved = min(len(state.tier0_rids), tier0_bypass)
            lane_c_inflight = max(0, inflight - effective_tier0_reserved)
            tier0_bypass_rem = (
                max(0, tier0_bypass - len(state.tier0_rids)) if tier0_hbm_safe else 0
            )
        else:
            lane_c_inflight = inflight
            tier0_bypass_rem = 0

        lane_c_total_budget: int | None = (
            max(0, max_inflight - lane_c_inflight) if max_inflight > 0 else None
        )
        lane_c_budget: int | None = 0 if lane_c_hard_capped else lane_c_total_budget
        tier0_cap: int | None = None
        if use_two_lane:
            if not tier0_hbm_safe:
                tier0_cap = 0
            elif lane_c_budget is None:
                tier0_cap = None
            else:
                tier0_cap = tier0_bypass_rem + lane_c_budget
            if tier0_cap == 0 and lane_c_budget == 0:
                total_budget: int | None = 0
            elif tier0_cap is None or lane_c_budget is None:
                total_budget = per_step_cap if per_step_cap > 0 else None
            else:
                total_budget = tier0_bypass_rem + lane_c_budget
                if per_step_cap > 0:
                    total_budget = min(total_budget, per_step_cap)
        else:
            total_budget = lane_c_budget
            if per_step_cap > 0:
                total_budget = (
                    per_step_cap
                    if total_budget is None
                    else min(total_budget, per_step_cap)
                )

        orig_allocator = self.req_to_metadata_buffer_idx_allocator
        proxy_allocator = _BudgetedMetadataAllocator(orig_allocator, total_budget)
        self.req_to_metadata_buffer_idx_allocator = proxy_allocator

        if not use_ordering:
            try:
                return original_fn(self, dst, *args, **kwargs)
            finally:
                self.req_to_metadata_buffer_idx_allocator = orig_allocator

        heavy_cold_rids_this_pass: set[str] = set()
        dram_warm_rids_this_pass: set[str] = set()
        orig_update_waiters = getattr(self, "_update_handshake_waiters", None)

        def _reorder_and_budget(
            pp_good_rids: Any = None,
            pp_bad_rids: Any = None,
        ) -> None:
            if total_budget == 0:
                return
            queue_obj = getattr(self, "queue", None)
            if not queue_obj or not hasattr(queue_obj, "items"):
                return
            items = list(queue_obj.items())
            if not items:
                return

            # Deterministic TP-lockstep step counter for radix probe caching.
            state.probe_step += 1
            probes_this_pass = 0

            pp_size = getattr(self, "pp_size", 1)
            rids_to_check = (
                (set(pp_good_rids) | set(pp_bad_rids))
                if pp_size > 1 and pp_good_rids is not None and pp_bad_rids is not None
                else None
            )

            lane_c_closed = use_two_lane and lane_c_budget == 0
            cold_budget: int | None
            if lane_c_closed or hbm_cold_capped or sigma_paused_heavy:
                cold_budget = 0
            elif max_cold > 0:
                cold_budget = max(0, max_cold - len(state.cold_rids))
            else:
                cold_budget = None

            dram_warm_budget: int | None
            if lane_c_closed:
                dram_warm_budget = 0
            elif not use_three_tier:
                dram_warm_budget = None
            elif hbm_dram_warm_capped or sigma_paused_heavy:
                dram_warm_budget = 0
            else:
                dram_warm_budget = max(0, max_dram_warm - len(state.dram_warm_rids))

            tree_cache = getattr(self, "tree_cache", None)
            if tree_cache is None:
                tree_cache = getattr(self.scheduler, "tree_cache", None)
            offload_cache = (
                _resolve_offload_cache(tree_cache) if use_three_tier else None
            )

            # Tier tags:
            # 0 = Tier 0 (HBM-warm or short <= cold_threshold)
            # 1 = Tier 1a (opaque offload DRAM-warm, 3-tier mode only)
            # 2 = Tier 1b (seen_sessions incremental DRAM-warm, 3-tier mode only)
            # 3 = Tier 2 (true heavy cold)
            # 4 = not ready / aborted
            hbm_pressure = len(dst) > 0 and (
                lane_c_hard_capped
                or (
                    full_usage_cap > 0.0
                    and full_usage is not None
                    and full_usage >= full_usage_cap
                )
            )
            starvation_age = max(_STARVATION_OVERRIDE_MIN_AGE, aging_skips * 3)
            # Aging candidate keys break ties by arrival sequence (FIFO), not
            # prompt_len, so synchronized bursts never starve the longest prompt.
            aged_tier1_candidates: list[tuple[int, int, str]] = []
            emergency_tier1_candidates: list[tuple[int, int, str]] = []
            cold_candidates: list[tuple[int, int, str]] = []
            emergency_cold_candidates: list[tuple[int, int, str]] = []
            starvation_candidates: list[tuple[int, int, int, str]] = []
            tier0_items: list[tuple[int, int, int, Any]] = []
            tier1_items: list[tuple[int, int, int, Any]] = []
            tier2_items: list[tuple[int, int, Any]] = []
            not_ready_items: list[tuple[int, int, Any]] = []
            age_by_rid: dict[str, int] = {}
            arr_seq_by_rid: dict[str, int] = {}
            dr_by_rid: dict[str, Any] = {}

            for dr in items:
                req = dr.req
                rid = req.rid
                if rid not in state.arrival_seq:
                    state.arrival_seq[rid] = state.next_arrival
                    state.next_arrival += 1
                    state.first_seen_dispatch[rid] = state.dispatch_count
                arr_seq = state.arrival_seq[rid]
                prompt_len = len(req.origin_input_ids)
                is_ready = (
                    bool(dr.waiting_for_input)
                    and not _is_aborted(req)
                    and (rids_to_check is None or rid in rids_to_check)
                )
                if not is_ready:
                    not_ready_items.append((arr_seq, prompt_len, dr))
                    continue

                sid = getattr(req, "session_id", None)
                prev_len = state.seen_sessions.get(sid) if sid is not None else None
                is_incremental_session = (
                    prev_len is not None
                    and prompt_len >= prev_len
                    and (prompt_len - prev_len) <= cold_threshold
                )

                if prompt_len <= cold_threshold:
                    tier = 0
                else:
                    cached_probe = state.probe_cache.get(rid)
                    # Under HBM pressure (active eviction), re-verify cached
                    # Tier-0 hits on large prompts so evicted prefixes cannot
                    # sneak through Tier-0 bypass.
                    stale_tier0_under_pressure = (
                        hbm_pressure
                        and cached_probe is not None
                        and cached_probe[0] == 0
                    )
                    if (
                        cached_probe is not None
                        and not stale_tier0_under_pressure
                        and (state.probe_step - cached_probe[1])
                        < _PROBE_RECHECK_INTERVAL
                    ):
                        tier = cached_probe[0]
                    elif probes_this_pass < _PROBE_MAX_SCAN_ITEMS:
                        hbm_prefix_len = _probe_hbm_prefix_len(tree_cache, req)
                        if hbm_prefix_len is not None:
                            if (prompt_len - hbm_prefix_len) <= cold_threshold:
                                tier = 0
                            elif not use_three_tier:
                                # Legacy 2-tier mode: evicted seen sessions are
                                # treated as heavy cold.
                                tier = 3
                            else:
                                offload_prefix_len = (
                                    _probe_host_prefix_len(offload_cache, req)
                                    if offload_cache is not None
                                    else None
                                )
                                if (
                                    offload_prefix_len is not None
                                    and (prompt_len - offload_prefix_len)
                                    <= cold_threshold
                                ):
                                    tier = 1
                                elif (
                                    offload_prefix_len is None
                                    and is_incremental_session
                                ):
                                    # Only fall back to session-history heuristic
                                    # when no exact offload radix probe exists;
                                    # an explicit offload_cache miss (e.g. after
                                    # SWA/FULL host eviction) is true-cold Tier 2.
                                    tier = 2
                                else:
                                    tier = 3
                        else:
                            if is_incremental_session:
                                tier = 0 if not use_three_tier else 2
                            else:
                                tier = 3
                        state.probe_cache[rid] = (tier, state.probe_step)
                        probes_this_pass += 1
                    elif cached_probe is not None:
                        tier = cached_probe[0]
                    elif is_incremental_session:
                        tier = 0 if not use_three_tier else 2
                    else:
                        tier = 3

                age = state.dispatch_count - state.first_seen_dispatch[rid]
                age_by_rid[rid] = age
                arr_seq_by_rid[rid] = arr_seq
                dr_by_rid[rid] = dr

                if tier == 0:
                    # Promote aged large Tier-0 requests oldest-first FIFO while
                    # keeping non-aged Tier-0 requests shortest-first.
                    if age >= aging_skips:
                        tier0_items.append((0, -age, arr_seq, dr))
                    else:
                        tier0_items.append((1, prompt_len, arr_seq, dr))
                elif tier in (1, 2):
                    dram_warm_rids_this_pass.add(rid)
                    tier1_items.append((tier, prompt_len, arr_seq, dr))
                    if age >= aging_skips and not lane_c_closed:
                        if dram_warm_budget is None or dram_warm_budget > 0:
                            aged_tier1_candidates.append((-age, arr_seq, rid))
                        elif (
                            age >= aging_skips * 2
                            and not hbm_dram_warm_capped
                            and (
                                (
                                    max_dram_warm > 0
                                    and len(state.dram_warm_rids) <= max_dram_warm
                                )
                                or (max_dram_warm <= 0 and sigma_paused_heavy)
                            )
                        ):
                            emergency_tier1_candidates.append((-age, arr_seq, rid))
                        elif age >= starvation_age and tier0_hbm_safe:
                            starvation_candidates.append((-age, arr_seq, 1, rid))
                else:
                    heavy_cold_rids_this_pass.add(rid)
                    tier2_items.append((prompt_len, arr_seq, dr))
                    if age >= aging_skips and not lane_c_closed:
                        if cold_budget is None or cold_budget > 0:
                            cold_candidates.append((-age, arr_seq, rid))
                        elif (
                            age >= aging_skips * 2
                            and not hbm_cold_capped
                            and (
                                (max_cold > 0 and len(state.cold_rids) <= max_cold)
                                or (max_cold <= 0 and sigma_paused_heavy)
                            )
                        ):
                            # Deterministic starvation guard: allow +1 overflow
                            # cold slot past 2x aging_skips when Lane C and
                            # HBM/usage gates are healthy (including overriding
                            # the 1.4x sigma prealloc hysteresis pause).
                            emergency_cold_candidates.append((-age, arr_seq, rid))
                        elif age >= starvation_age and tier0_hbm_safe:
                            starvation_candidates.append((-age, arr_seq, 2, rid))

            effective_dram_warm_budget = dram_warm_budget
            promoted_tier1_rids: set[str] = set()
            if aged_tier1_candidates:
                aged_tier1_candidates.sort()
                t1_promote_limit = (
                    len(aged_tier1_candidates)
                    if effective_dram_warm_budget is None
                    else min(effective_dram_warm_budget, len(aged_tier1_candidates))
                )
                promoted_tier1_rids = {
                    c[2] for c in aged_tier1_candidates[:t1_promote_limit]
                }
            elif emergency_tier1_candidates:
                emergency_tier1_candidates.sort()
                promoted_tier1_rids = {emergency_tier1_candidates[0][2]}
                effective_dram_warm_budget = 1

            effective_cold_budget = cold_budget
            promoted_cold_rids: set[str] = set()
            if cold_candidates:
                cold_candidates.sort()
                promote_limit = (
                    len(cold_candidates)
                    if effective_cold_budget is None
                    else min(effective_cold_budget, len(cold_candidates))
                )
                promoted_cold_rids = {c[2] for c in cold_candidates[:promote_limit]}
            elif emergency_cold_candidates:
                emergency_cold_candidates.sort()
                promoted_cold_rids = {emergency_cold_candidates[0][2]}
                effective_cold_budget = 1

            starvation_candidates.sort()
            starvation_rids_ordered = [
                c[3]
                for c in starvation_candidates
                if c[3] not in promoted_tier1_rids and c[3] not in promoted_cold_rids
            ]

            tier0_items.sort(key=lambda x: (x[0], x[1], x[2]))
            tier1_items.sort(key=lambda x: (x[0], x[1], x[2]))
            tier2_items.sort(key=lambda x: (x[0], x[1]))
            not_ready_items.sort(key=lambda x: (x[0], x[1]))

            promoted_lane_c_rids = promoted_tier1_rids | promoted_cold_rids
            promoted_lane_c_drs = [
                dr_by_rid[rid] for rid in promoted_lane_c_rids if rid in dr_by_rid
            ]
            promoted_lane_c_drs.sort(
                key=lambda dr: (
                    -age_by_rid[dr.req.rid],
                    arr_seq_by_rid[dr.req.rid],
                    dr.req.rid,
                )
            )
            starvation_drs = [
                dr_by_rid[rid] for rid in starvation_rids_ordered if rid in dr_by_rid
            ]
            starvation_rid_set = set(starvation_rids_ordered)

            remaining_tier1_drs = [
                dr
                for _, _, _, dr in tier1_items
                if dr.req.rid not in promoted_tier1_rids
                and dr.req.rid not in starvation_rid_set
            ]
            remaining_tier2_drs = [
                dr
                for _, _, dr in tier2_items
                if dr.req.rid not in promoted_cold_rids
                and dr.req.rid not in starvation_rid_set
            ]

            tier0_drs = [dr for _, _, _, dr in tier0_items]

            if effective_dram_warm_budget is None:
                tier1_admit = remaining_tier1_drs
                tier1_defer: list[Any] = []
            else:
                rem_t1 = max(0, effective_dram_warm_budget - len(promoted_tier1_rids))
                tier1_admit = remaining_tier1_drs[:rem_t1]
                tier1_defer = remaining_tier1_drs[rem_t1:]

            if effective_cold_budget is None:
                tier2_admit = remaining_tier2_drs
                tier2_defer: list[Any] = []
            else:
                rem_cold = max(0, effective_cold_budget - len(promoted_cold_rids))
                tier2_admit = remaining_tier2_drs[:rem_cold]
                tier2_defer = remaining_tier2_drs[rem_cold:]

            # Projected HBM + physical KV fit accounting across this step so
            # multi-request steps and large Tier-0 hits never blast past 0.90
            # active usage / 0.80 prealloc usage or HOL-block core's KV fit
            # check (`if not fits: break`).
            avail_kv_cap = _available_kv_capacity(self)
            proj_prealloc = prealloc_tokens
            proj_full = (
                int(full_usage * max_total_tokens)
                if tier0_max_full_tokens is not None and full_usage is not None
                else None
            )
            proj_kv_alloc = 0

            def _try_accept(
                dr: Any,
                *,
                is_tier0: bool,
                prealloc_ceiling: int | None,
            ) -> bool:
                nonlocal proj_prealloc, proj_full, proj_kv_alloc
                req_tokens = len(dr.req.origin_input_ids)
                needed_kv = min(req_tokens, cold_threshold) if is_tier0 else req_tokens
                if (
                    avail_kv_cap is not None
                    and proj_kv_alloc + needed_kv > avail_kv_cap
                ):
                    return False
                if (
                    tier0_max_full_tokens is not None
                    and proj_full is not None
                    and proj_full + req_tokens > tier0_max_full_tokens
                ):
                    return False
                if (
                    prealloc_ceiling is not None
                    and proj_prealloc + req_tokens > prealloc_ceiling
                ):
                    return False
                proj_kv_alloc += needed_kv
                if (
                    prealloc_ceiling is not None
                    or tier0_max_prealloc_tokens is not None
                ):
                    proj_prealloc += req_tokens
                if proj_full is not None:
                    proj_full += req_tokens
                return True

            # Build the unified aged-Lane-C queue (including at most 1 fitting
            # anti-starvation override candidate ordered oldest-first).
            aged_lane_c_queue = list(promoted_lane_c_drs)
            starvation_unused: list[Any] = []
            if starvation_drs and not lane_c_closed and tier0_hbm_safe:
                # Merge starvation candidates oldest-first ahead of younger
                # promoted requests; accept at most 1 override per step below.
                aged_lane_c_queue.extend(starvation_drs)
                aged_lane_c_queue.sort(
                    key=lambda dr: (
                        -age_by_rid[dr.req.rid],
                        arr_seq_by_rid[dr.req.rid],
                        dr.req.rid,
                    )
                )
            else:
                starvation_unused = list(starvation_drs)

            step_limit: int | None = per_step_cap if per_step_cap > 0 else None
            # Cap heavy Lane-C preallocations per step while Decode is actively
            # generating tokens so two large pre_alloc + radix_evict +
            # offer_host_prefix calls never stack into a single-step TPOT spike,
            # while empty-batch cold startups drain at full per_step_cap.
            running_b_heavy = getattr(self.scheduler, "running_batch", None)
            decode_active = (
                running_b_heavy is not None
                and not getattr(running_b_heavy, "is_empty", lambda: True)()
            )
            heavy_step_cap: int | None = (
                heavy_per_step if (heavy_per_step > 0 and decode_active) else None
            )

            if use_two_lane:
                # Two-lane isolation: Tier 0 always precedes Lane C (keeps slot
                # 0 and its reserved bypass slots even when Lane C is saturated
                # or hard-capped). When per_step_cap >= 2 and an aged Lane-C
                # request waits while Tier 0 would fill every step slot, share
                # slot 1 with 1 aged Lane-C request so continuous Tier-0 traffic
                # cannot starve Lane C indefinitely.
                tier0_admit: list[Any] = []
                tier0_defer: list[Any] = []
                lane_c_admit: list[Any] = []
                lane_c_overflow: list[Any] = []
                starvation_used = False

                def _tier0_limit_reached() -> bool:
                    if tier0_cap is not None and len(tier0_admit) >= tier0_cap:
                        return True
                    if (
                        step_limit is not None
                        and len(tier0_admit) + len(lane_c_admit) >= step_limit
                    ):
                        return True
                    return False

                def _lane_c_limit_reached() -> bool:
                    if (
                        heavy_step_cap is not None
                        and len(lane_c_admit) >= heavy_step_cap
                    ):
                        return True
                    borrowed = max(0, len(tier0_admit) - tier0_bypass_rem)
                    if lane_c_budget is not None and len(lane_c_admit) >= max(
                        0, lane_c_budget - borrowed
                    ):
                        return True
                    if (
                        step_limit is not None
                        and len(tier0_admit) + len(lane_c_admit) >= step_limit
                    ):
                        return True
                    return False

                def _accept_lane_c_one(dr: Any) -> bool:
                    nonlocal starvation_used
                    is_starv = dr.req.rid in starvation_rid_set
                    if is_starv and starvation_used:
                        return False
                    ceiling = (
                        tier0_max_prealloc_tokens if is_starv else lane_c_hard_tokens
                    )
                    if _try_accept(dr, is_tier0=False, prealloc_ceiling=ceiling):
                        lane_c_admit.append(dr)
                        if is_starv:
                            starvation_used = True
                        return True
                    return False

                # Check whether we should reserve slot 1 for an aged Lane-C
                # request under a Tier-0 burst with per_step_cap >= 2.
                share_slot_with_aged = (
                    per_step_cap >= 2
                    and not lane_c_closed
                    and bool(aged_lane_c_queue)
                    and len(tier0_drs) >= per_step_cap
                )

                tier0_cursor = 0
                if share_slot_with_aged:
                    # Slot 0: admit 1 fitting Tier-0 request first.
                    while tier0_cursor < len(tier0_drs) and not tier0_admit:
                        dr = tier0_drs[tier0_cursor]
                        tier0_cursor += 1
                        if not _tier0_limit_reached() and _try_accept(
                            dr,
                            is_tier0=True,
                            prealloc_ceiling=tier0_max_prealloc_tokens,
                        ):
                            tier0_admit.append(dr)
                        else:
                            tier0_defer.append(dr)
                    # Slot 1: admit 1 fitting aged Lane-C request if Lane C has
                    # capacity; any non-fitting aged candidates stay deferred.
                    aged_remaining: list[Any] = []
                    for dr in aged_lane_c_queue:
                        if (
                            not lane_c_admit
                            and not _lane_c_limit_reached()
                            and _accept_lane_c_one(dr)
                        ):
                            continue
                        aged_remaining.append(dr)
                    aged_lane_c_queue = aged_remaining

                # Fill remaining Tier-0 slots.
                for dr in tier0_drs[tier0_cursor:]:
                    if not _tier0_limit_reached() and _try_accept(
                        dr,
                        is_tier0=True,
                        prealloc_ceiling=tier0_max_prealloc_tokens,
                    ):
                        tier0_admit.append(dr)
                    else:
                        tier0_defer.append(dr)

                # Fill remaining Lane-C slots in priority order: aged -> Tier 1 -> Tier 2.
                lane_c_candidates = aged_lane_c_queue + tier1_admit + tier2_admit
                for dr in lane_c_candidates:
                    if not _lane_c_limit_reached() and _accept_lane_c_one(dr):
                        continue
                    lane_c_overflow.append(dr)

                if share_slot_with_aged and tier0_admit and lane_c_admit:
                    eligible = (
                        [tier0_admit[0], lane_c_admit[0]]
                        + tier0_admit[1:]
                        + lane_c_admit[1:]
                    )
                else:
                    eligible = tier0_admit + lane_c_admit

                ordered = (
                    eligible
                    + tier0_defer
                    + lane_c_overflow
                    + starvation_unused
                    + tier1_defer
                    + tier2_defer
                    + [dr for _, _, dr in not_ready_items]
                )
                if hasattr(queue_obj, "reorder"):
                    queue_obj.reorder(ordered)

                effective_budget = len(eligible)
                if per_step_cap > 0:
                    effective_budget = min(effective_budget, per_step_cap)
                proxy_allocator.set_budget(effective_budget)
            else:
                # Single-lane mode: aged Lane-C promotions precede Tier 0,
                # followed by non-aged Tier 1 and Tier 2, all filtered by
                # projected HBM and physical KV capacity.
                eligible: list[Any] = []
                hbm_deferred: list[Any] = []
                starvation_used = False
                heavy_admitted = 0
                single_limit = total_budget

                def _single_limit_reached() -> bool:
                    return single_limit is not None and len(eligible) >= single_limit

                def _heavy_limit_reached() -> bool:
                    return (
                        heavy_step_cap is not None and heavy_admitted >= heavy_step_cap
                    )

                for dr in aged_lane_c_queue:
                    is_starv = dr.req.rid in starvation_rid_set
                    if (
                        _single_limit_reached()
                        or _heavy_limit_reached()
                        or (is_starv and starvation_used)
                        or not _try_accept(
                            dr,
                            is_tier0=False,
                            prealloc_ceiling=(
                                tier0_max_prealloc_tokens
                                if is_starv
                                else lane_c_hard_tokens
                            ),
                        )
                    ):
                        hbm_deferred.append(dr)
                    else:
                        eligible.append(dr)
                        heavy_admitted += 1
                        if is_starv:
                            starvation_used = True

                for dr in tier0_drs:
                    if not _single_limit_reached() and _try_accept(
                        dr,
                        is_tier0=True,
                        prealloc_ceiling=tier0_max_prealloc_tokens,
                    ):
                        eligible.append(dr)
                    else:
                        hbm_deferred.append(dr)

                for dr in tier1_admit + tier2_admit:
                    if (
                        not _single_limit_reached()
                        and not _heavy_limit_reached()
                        and _try_accept(
                            dr,
                            is_tier0=False,
                            prealloc_ceiling=lane_c_hard_tokens,
                        )
                    ):
                        eligible.append(dr)
                        heavy_admitted += 1
                    else:
                        hbm_deferred.append(dr)

                ordered = (
                    eligible
                    + hbm_deferred
                    + starvation_unused
                    + tier1_defer
                    + tier2_defer
                    + [dr for _, _, dr in not_ready_items]
                )
                if hasattr(queue_obj, "reorder"):
                    queue_obj.reorder(ordered)

                if (
                    dram_warm_budget is not None
                    or effective_cold_budget is not None
                    or hbm_deferred
                ):
                    max_allowed = len(eligible)
                    effective_budget = (
                        max_allowed
                        if total_budget is None
                        else min(total_budget, max_allowed)
                    )
                    proxy_allocator.set_budget(effective_budget)

        def _wrapped_update_waiters(
            rids_to_check: Any = None,
            pp_good_rids: Any = None,
            pp_bad_rids: Any = None,
        ) -> Any:
            res = orig_update_waiters(rids_to_check, pp_good_rids, pp_bad_rids)
            _reorder_and_budget(pp_good_rids=pp_good_rids, pp_bad_rids=pp_bad_rids)
            return res

        if orig_update_waiters is not None:
            self._update_handshake_waiters = _wrapped_update_waiters
        else:
            _reorder_and_budget()

        try:
            result = original_fn(self, dst, *args, **kwargs)
        finally:
            self.req_to_metadata_buffer_idx_allocator = orig_allocator
            if orig_update_waiters is not None:
                self._update_handshake_waiters = orig_update_waiters

        preallocated_reqs = result[0] if isinstance(result, tuple) and result else ()
        for dr in preallocated_reqs:
            req = getattr(dr, "req", dr)
            rid = getattr(req, "rid", None)
            sid = getattr(req, "session_id", None)
            origin_ids = getattr(req, "origin_input_ids", None)
            prompt_len = len(origin_ids) if origin_ids is not None else 0
            prev_len = state.seen_sessions.get(sid) if sid is not None else None
            if rid is not None:
                actual_uncached = _actual_uncached_tokens(dr)
                missed_hbm = (
                    actual_uncached > cold_threshold
                    if actual_uncached is not None
                    else None
                )
                if rid in dram_warm_rids_this_pass:
                    # Keep DRAM-warm hits in dram_warm_rids (never cold_rids)
                    # unless they unexpectedly hit Decode HBM.
                    if missed_hbm is not False:
                        state.dram_warm_rids.add(rid)
                    else:
                        state.tier0_rids.add(rid)
                elif rid in heavy_cold_rids_this_pass:
                    if missed_hbm is not False:
                        state.cold_rids.add(rid)
                    else:
                        state.tier0_rids.add(rid)
                elif missed_hbm is True:
                    # Classified Tier 0 pre-prealloc, but actual L1 match missed
                    # Decode HBM (e.g. evicted between probe and match).
                    if (
                        use_three_tier
                        and prev_len is not None
                        and 0 <= (prompt_len - prev_len) <= cold_threshold
                    ):
                        state.dram_warm_rids.add(rid)
                    else:
                        state.cold_rids.add(rid)
                else:
                    state.tier0_rids.add(rid)
            if sid is not None:
                state.mark_session_seen(sid, prompt_len)
            state.dispatch_count += 1

        # Clean up tracking maps for requests no longer waiting in self.queue.
        queue_obj = getattr(self, "queue", None)
        if queue_obj is not None and hasattr(queue_obj, "items"):
            remaining_rids = {
                rid for dr in queue_obj.items() if (rid := _extract_rid(dr)) is not None
            }
            for stale_rid in set(state.arrival_seq) - remaining_rids:
                state.arrival_seq.pop(stale_rid, None)
                state.first_seen_dispatch.pop(stale_rid, None)
                state.probe_cache.pop(stale_rid, None)

        return result

    _cap_prealloc_inflight.__name__ = "cap_prealloc_inflight"
    return _cap_prealloc_inflight


def make_stagger_decode_prealloc_hook() -> Callable[..., Any]:
    """Build an AROUND hook for ``SchedulerDisaggregationDecodeMixin.process_decode_queue``.

    Keeps the ``move_transferred`` fast-path ahead of
    ``_preallocate_new_requests`` (``move_preallocated``) so ready KV transfers
    enter ``waiting_queue`` and free transfer slots first. When
    ``polling_interval > 1`` and ``running_batch`` is active, defers
    ``_preallocate_new_requests`` by one non-polling step (step ``4k + 1``) so
    ``move_transferred`` (``4k + 0``), ``move_preallocated`` (``4k + 1``),
    ``victim_admit``/``victim_finish`` (``4k + 2``), and ``settle_offers``
    (``4k + 3``) never stack in the same decode iteration. Always returns
    ``False`` to ``event_loop_overlap_disagg_decode`` so ``kv_free_fence`` and
    ``run_batch`` launch ordering stay unchanged.
    """

    def _stagger_decode_prealloc(
        original_fn: Callable[..., Any],
        self: Any,
        defer_prealloc: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        from sglang.srt.runtime_context import get_disagg

        if (
            defer_prealloc
            or getattr(self, "enable_hisparse", False)
            or get_disagg().disaggregation_decode_host_receive_threshold != 1
        ):
            return original_fn(self, defer_prealloc=defer_prealloc, *args, **kwargs)

        pending_prealloc = bool(getattr(self, "_tpu_pending_prealloc", False))
        # Pass defer_prealloc=True so core runs move_transferred first and
        # returns True iff preallocation was due on this polling step. While
        # pending_prealloc is True, _tpu_pending_prealloc remains set during
        # original_fn so resolve_deferred_releases defers settle_offers off
        # this step.
        try:
            prealloc_due = bool(original_fn(self, defer_prealloc=True, *args, **kwargs))
        finally:
            if pending_prealloc:
                self._tpu_pending_prealloc = False

        if pending_prealloc:
            prealloc_q = getattr(self, "disagg_decode_prealloc_queue", None)
            retracted = getattr(prealloc_q, "retracted_queue", ())
            if len(retracted) == 0:
                self._preallocate_new_requests()
            return False

        if prealloc_due:
            polling_interval = int(getattr(self, "polling_interval", 1) or 1)
            running_b = getattr(self, "running_batch", None)
            decode_active = (
                running_b is not None
                and not getattr(running_b, "is_empty", lambda: True)()
            )
            if polling_interval > 1 and decode_active:
                self._tpu_pending_prealloc = True
            else:
                self._preallocate_new_requests()
        return False

    _stagger_decode_prealloc.__name__ = "stagger_decode_prealloc"
    return _stagger_decode_prealloc


def make_defer_decode_prealloc_hook() -> Callable[..., Any]:
    """Build an AROUND hook for ``SchedulerDisaggregationDecodeMixin.process_decode_queue``.

    Activates core's native ``defer_prealloc=True`` seam on single-stage
    overlap disaggregated Decode so ``move_transferred`` runs ahead of
    ``run_batch(batch)`` and ``_preallocate_new_requests()`` (handshake drain,
    Gloo ``all_reduce``, radix match/evict, prealloc, and prefix offer) runs
    immediately after ``run_batch(batch)`` while the TPU executes the launched
    forward asynchronously.

    Falls back unchanged to the caller's ``defer_prealloc`` flag whenever
    ``defer_prealloc`` is already ``True``, overlap is disabled
    (``event_loop_normal_disagg_decode`` ignores the return value),
    ``pp_size > 1`` (PP decode uses ``event_loop_pp_disagg_decode``),
    HiSparse is enabled, or ``disaggregation_decode_host_receive_threshold != 1``.
    """

    def _defer_decode_prealloc(
        original_fn: Callable[..., Any],
        self: Any,
        defer_prealloc: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        from sglang.srt.runtime_context import get_disagg, get_parallel

        if (
            defer_prealloc
            or not bool(getattr(self, "enable_overlap", False))
            or get_parallel().pp_size > 1
            or getattr(self, "enable_hisparse", False)
            or get_disagg().disaggregation_decode_host_receive_threshold != 1
        ):
            return original_fn(self, defer_prealloc=defer_prealloc, *args, **kwargs)

        return bool(original_fn(self, defer_prealloc=True, *args, **kwargs))

    _defer_decode_prealloc.__name__ = "defer_decode_prealloc"
    return _defer_decode_prealloc


def make_defer_prealloc_fence_hook() -> Callable[..., Any]:
    """Build an AROUND hook for ``SchedulerDisaggregationDecodeMixin._preallocate_new_requests``.

    In ``event_loop_overlap_disagg_decode``, deferred preallocation runs after
    ``self.run_batch(batch)`` and before
    ``self.kv_free_fence.on_forward_launched(batch_result)``. Entering
    ``KVFreeFence.launched_pending_batch()`` lets ``wait_for_seq`` /
    ``wait_for_in_flight`` synchronize and release pages tagged for that
    already-launched forward when eviction + allocation hits HBM pressure,
    while preserving full hold protection on the fast path.
    """

    def _defer_prealloc_fence(
        original_fn: Callable[..., Any],
        self: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        fence = getattr(self, "kv_free_fence", None)
        launched_ctx = (
            getattr(fence, "launched_pending_batch", None)
            if fence is not None
            else None
        )
        if callable(launched_ctx):
            with launched_ctx():
                return original_fn(self, *args, **kwargs)
        return original_fn(self, *args, **kwargs)

    _defer_prealloc_fence.__name__ = "defer_prealloc_fence"
    return _defer_prealloc_fence


def hook_specs(
    *,
    max_admit_per_step: int | None = None,
    max_running_sigma_seq: int | None = None,
    sigma_seq_backfill_skips: int | None = None,
    max_inflight_prealloc: int | None = None,
    prealloc_warm_first: bool | None = None,
    max_cold_inflight_prealloc: int | None = None,
    max_dram_warm_inflight_prealloc: int | None = None,
    max_prealloc_per_step: int | None = None,
    max_heavy_prealloc_per_step: int | None = None,
    max_prealloc_hbm_ratio: float | None = None,
    prealloc_max_full_usage: float | None = None,
    prealloc_tier0_bypass_slots: int | None = None,
    stagger_decode_prealloc: bool | None = None,
    defer_decode_prealloc: bool | None = None,
) -> list[tuple[str, Any, HookType]]:
    """Return enabled AROUND pacing hook specs."""
    admit_limit = (
        envs.SGLANG_TPU_DECODE_MAX_ADMIT_PER_STEP.get()
        if max_admit_per_step is None
        else int(max_admit_per_step)
    )
    sigma_seq_limit = (
        envs.SGLANG_TPU_DECODE_MAX_RUNNING_SIGMA_SEQ.get()
        if max_running_sigma_seq is None
        else int(max_running_sigma_seq)
    )
    backfill_skips = (
        envs.SGLANG_TPU_DECODE_SIGMA_SEQ_BACKFILL_SKIPS.get()
        if sigma_seq_backfill_skips is None
        else int(sigma_seq_backfill_skips)
    )
    prealloc_limit = (
        envs.SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC.get()
        if max_inflight_prealloc is None
        else int(max_inflight_prealloc)
    )
    warm_first = (
        envs.SGLANG_TPU_DECODE_PREALLOC_WARM_FIRST.get()
        if prealloc_warm_first is None
        else bool(prealloc_warm_first)
    )
    max_cold = (
        envs.SGLANG_TPU_DECODE_MAX_COLD_INFLIGHT_PREALLOC.get()
        if max_cold_inflight_prealloc is None
        else int(max_cold_inflight_prealloc)
    )
    max_dram_warm = (
        envs.SGLANG_TPU_DECODE_MAX_DRAM_WARM_INFLIGHT_PREALLOC.get()
        if max_dram_warm_inflight_prealloc is None
        else int(max_dram_warm_inflight_prealloc)
    )
    per_step_prealloc = (
        envs.SGLANG_TPU_DECODE_MAX_PREALLOC_PER_STEP.get()
        if max_prealloc_per_step is None
        else int(max_prealloc_per_step)
    )
    heavy_per_step_prealloc = (
        envs.SGLANG_TPU_DECODE_MAX_HEAVY_PREALLOC_PER_STEP.get()
        if max_heavy_prealloc_per_step is None
        else int(max_heavy_prealloc_per_step)
    )
    hbm_ratio = (
        envs.SGLANG_TPU_DECODE_MAX_PREALLOC_HBM_RATIO.get()
        if max_prealloc_hbm_ratio is None
        else float(max_prealloc_hbm_ratio)
    )
    full_usage_limit = (
        envs.SGLANG_TPU_DECODE_PREALLOC_MAX_FULL_USAGE.get()
        if prealloc_max_full_usage is None
        else float(prealloc_max_full_usage)
    )
    tier0_bypass = (
        envs.SGLANG_TPU_DECODE_PREALLOC_TIER0_BYPASS_SLOTS.get()
        if prealloc_tier0_bypass_slots is None
        else int(prealloc_tier0_bypass_slots)
    )
    stagger_prealloc = (
        envs.SGLANG_TPU_DECODE_STAGGER_PREALLOC.get()
        if stagger_decode_prealloc is None
        else bool(stagger_decode_prealloc)
    )
    defer_prealloc = (
        envs.SGLANG_TPU_DECODE_DEFER_PREALLOC.get()
        if defer_decode_prealloc is None
        else bool(defer_decode_prealloc)
    )
    if stagger_prealloc and defer_prealloc:
        raise ValueError(
            "SGLANG_TPU_DECODE_STAGGER_PREALLOC and "
            "SGLANG_TPU_DECODE_DEFER_PREALLOC are mutually exclusive; "
            "enable at most one."
        )
    specs: list[tuple[str, Any, HookType]] = []
    if stagger_prealloc:
        specs.append(
            (
                "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin.process_decode_queue",
                make_stagger_decode_prealloc_hook(),
                HookType.AROUND,
            )
        )
    elif defer_prealloc:
        specs.append(
            (
                "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin.process_decode_queue",
                make_defer_decode_prealloc_hook(),
                HookType.AROUND,
            )
        )
        specs.append(
            (
                "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin._preallocate_new_requests",
                make_defer_prealloc_fence_hook(),
                HookType.AROUND,
            )
        )
    if admit_limit > 0 or sigma_seq_limit > 0:
        specs.append(
            (
                "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch",
                make_prebuilt_admit_pacer(
                    admit_limit,
                    max_running_sigma_seq=sigma_seq_limit,
                    max_backfill_skips=backfill_skips,
                ),
                HookType.AROUND,
            )
        )
    if (
        prealloc_limit > 0
        or warm_first
        or max_cold > 0
        or max_dram_warm > 0
        or per_step_prealloc > 0
        or heavy_per_step_prealloc > 0
        or hbm_ratio > 0.0
        or full_usage_limit > 0.0
        or sigma_seq_limit > 0
        or tier0_bypass > 0
    ):
        specs.append(
            (
                "sglang.srt.disaggregation.decode.DecodePreallocQueue.move_preallocated",
                make_prealloc_inflight_cap(
                    prealloc_limit,
                    warm_first=warm_first,
                    max_cold_inflight=max_cold,
                    max_dram_warm_inflight=max_dram_warm,
                    max_prealloc_per_step=per_step_prealloc,
                    max_heavy_prealloc_per_step=heavy_per_step_prealloc,
                    max_prealloc_hbm_ratio=hbm_ratio,
                    max_full_usage=full_usage_limit,
                    max_running_sigma_seq=sigma_seq_limit,
                    tier0_bypass_slots=tier0_bypass,
                ),
                HookType.AROUND,
            )
        )
    return specs
