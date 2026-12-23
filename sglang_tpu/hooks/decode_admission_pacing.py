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
       ``SGLANG_TPU_DECODE_MAX_COLD_INFLIGHT_PREALLOC`` wraps
       ``DecodePreallocQueue.move_preallocated`` with a budgeted proxy around
       ``req_to_metadata_buffer_idx_allocator`` and (when warm-first or cold
       capping is enabled) deterministic TP-lockstep reordering after
       ``_update_handshake_waiters`` so warm follow-up turns and short prompts
       preallocate ahead of heavy cold starts while capping simultaneous heavy
       cold transfers.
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
        self.cold_rids: set[str] = set()
        self.arrival_seq: dict[str, int] = {}
        self.first_seen_dispatch: dict[str, int] = {}
        self.next_arrival = 0
        self.dispatch_count = 0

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
    origin_ids = getattr(req, "origin_input_ids", None)
    if not origin_ids:
        return 0
    from sglang.srt.mem_cache.radix_cache import RadixKey

    key = RadixKey(
        origin_ids,
        getattr(req, "extra_key", None),
        cache_salt=getattr(req, "cache_salt", None),
    )
    key, _ = key.maybe_to_bigram_view(bool(getattr(tree_core, "is_eagle", False)))
    aligned_len = (len(key) // page_size) * page_size
    if aligned_len <= 0:
        return 0
    # Cap via ``limit`` instead of ``page_aligned()`` slicing so probing dozens
    # of 100k-600k queued prompts on Decode MainThread stays O(1) zero-copy.
    key = RadixKey(
        key.token_ids,
        key.extra_key,
        is_bigram=key.is_bigram,
        limit=aligned_len + (1 if key.is_bigram else 0),
        cache_salt=key.cache_salt,
    )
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


def _is_aborted(req: Any) -> bool:
    reason = getattr(req, "finished_reason", None)
    if reason is None:
        return False
    from sglang.srt.managers.req_types import FINISH_ABORT

    return isinstance(reason, FINISH_ABORT)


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


def make_prealloc_inflight_cap(
    limit: int,
    *,
    warm_first: bool = False,
    max_cold_inflight: int = 0,
    max_prealloc_per_step: int = 0,
    max_prealloc_hbm_ratio: float = 0.0,
    cold_token_threshold: int = _DEFAULT_COLD_TOKEN_THRESHOLD,
    max_cold_aging_skips: int = _DEFAULT_MAX_COLD_AGING_SKIPS,
) -> Callable[..., Any]:
    """Build an AROUND hook capping/ordering DecodePreallocQueue.move_preallocated.

    Args:
        limit: Max combined requests in ``transfer_queue + waiting_queue``
            (``<= 0`` disables the total cap).
        warm_first: When True (or when ``max_cold_inflight > 0``), reorder
            ``self.queue`` after TP-synchronized ``_update_handshake_waiters``
            so warm follow-up turns (known ``session_id`` with incremental
            prompt growth ``<= cold_token_threshold``) and short prompts
            (``<= cold_token_threshold`` tokens) preallocate ahead of heavy
            cold starts, shortest prompt first within each tier.
        max_cold_inflight: Max simultaneous heavy cold requests held across
            ``transfer_queue + waiting_queue`` (``<= 0`` disables cold-only
            throttling).
        max_prealloc_per_step: Max requests preallocated within a single
            ``move_preallocated`` call (``<= 0`` disables per-step capping).
        max_prealloc_hbm_ratio: Max fraction of ``scheduler.max_total_num_tokens``
            that in-flight ``transfer_queue`` private KV allocations may occupy
            before new preallocations pause (``<= 0.0`` disables the cap).
            Never blocks when ``transfer_queue`` (``dst``) is empty.
        cold_token_threshold: Prompt token length (or uncached delta beyond
            the session's previous prompt length) above which a request is
            classified as a heavy cold request.
        max_cold_aging_skips: Deterministic dispatch-count age threshold after
            which a waiting heavy cold request is promoted ahead of warm
            requests whenever a cold slot is available.
    """
    max_inflight = int(limit)
    max_cold = int(max_cold_inflight)
    per_step_cap = max(0, int(max_prealloc_per_step))
    hbm_ratio_cap = max(0.0, float(max_prealloc_hbm_ratio))
    use_ordering = bool(warm_first) or max_cold > 0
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
            and hbm_ratio_cap <= 0.0
            and not use_ordering
        ):
            return original_fn(self, dst, *args, **kwargs)

        total_budget: int | None = None
        if max_inflight > 0:
            inflight = len(dst) + len(self.scheduler.waiting_queue)
            total_budget = max(0, max_inflight - inflight)
        if per_step_cap > 0:
            total_budget = (
                per_step_cap
                if total_budget is None
                else min(total_budget, per_step_cap)
            )
        hbm_cold_capped = False
        if hbm_ratio_cap > 0.0 and len(dst) > 0:
            max_total_tokens = int(
                getattr(self.scheduler, "max_total_num_tokens", 0) or 0
            )
            if max_total_tokens > 0:
                prealloc_tokens = _preallocated_hbm_tokens(self)
                soft_cap_tokens = int(hbm_ratio_cap * max_total_tokens)
                if prealloc_tokens >= soft_cap_tokens:
                    if not use_ordering:
                        total_budget = 0
                    else:
                        # Pause heavy cold admissions once preallocated private
                        # KV hits the soft ratio, while still letting warm
                        # follow-ups (which allocate only a few tail pages)
                        # sail through up to a hard HBM safety ceiling so they
                        # never stall behind giant cold transfers.
                        hbm_cold_capped = True
                        hard_ratio = min(
                            0.65, max(hbm_ratio_cap * 2.0, hbm_ratio_cap + 0.20)
                        )
                        if prealloc_tokens >= int(hard_ratio * max_total_tokens):
                            total_budget = 0

        orig_allocator = self.req_to_metadata_buffer_idx_allocator
        proxy_allocator = _BudgetedMetadataAllocator(orig_allocator, total_budget)
        self.req_to_metadata_buffer_idx_allocator = proxy_allocator

        if not use_ordering:
            try:
                return original_fn(self, dst, *args, **kwargs)
            finally:
                self.req_to_metadata_buffer_idx_allocator = orig_allocator

        state: _PreallocOrderState | None = getattr(self, "_tpu_prealloc_state", None)
        if state is None:
            state = _PreallocOrderState()
            self._tpu_prealloc_state = state

        # Prune cold rids that have left both transfer_queue (dst) and
        # waiting_queue so completed cold transfers queued behind running_batch
        # still hold their cold slots until admitted to Decode.
        live_rids = {rid for item in dst if (rid := _extract_rid(item)) is not None}
        waiting_q = getattr(self.scheduler, "waiting_queue", ())
        live_rids.update(
            rid for item in waiting_q if (rid := _extract_rid(item)) is not None
        )
        state.cold_rids.intersection_update(live_rids)

        heavy_cold_rids_this_pass: set[str] = set()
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

            pp_size = getattr(self, "pp_size", 1)
            rids_to_check = (
                (set(pp_good_rids) | set(pp_bad_rids))
                if pp_size > 1 and pp_good_rids is not None and pp_bad_rids is not None
                else None
            )

            cold_budget: int | None
            if hbm_cold_capped:
                cold_budget = 0
            elif max_cold > 0:
                cold_budget = max(0, max_cold - len(state.cold_rids))
            else:
                cold_budget = None

            tree_cache = getattr(self, "tree_cache", None)
            if tree_cache is None:
                tree_cache = getattr(self.scheduler, "tree_cache", None)

            cold_candidates: list[tuple[int, int, int, str]] = []
            item_info: dict[str, tuple[bool, int, int, bool]] = {}
            for dr in items:
                req = dr.req
                rid = req.rid
                if rid not in state.arrival_seq:
                    state.arrival_seq[rid] = state.next_arrival
                    state.next_arrival += 1
                    state.first_seen_dispatch[rid] = state.dispatch_count
                prompt_len = len(req.origin_input_ids)
                is_ready = (
                    bool(dr.waiting_for_input)
                    and not _is_aborted(req)
                    and (rids_to_check is None or rid in rids_to_check)
                )
                if not is_ready:
                    item_info[rid] = (False, prompt_len, state.arrival_seq[rid], False)
                    continue
                if prompt_len <= cold_threshold:
                    is_heavy_cold = False
                else:
                    hbm_prefix_len = _probe_hbm_prefix_len(tree_cache, req)
                    if hbm_prefix_len is not None:
                        # Authoritative check against live Decode HBM radix
                        # residency so evicted seen-sessions cannot masquerade
                        # as warm and bypass the cold cap.
                        is_heavy_cold = (prompt_len - hbm_prefix_len) > cold_threshold
                    else:
                        sid = getattr(req, "session_id", None)
                        prev_len = (
                            state.seen_sessions.get(sid) if sid is not None else None
                        )
                        is_heavy_cold = (
                            prev_len is None
                            or prompt_len < prev_len
                            or (prompt_len - prev_len) > cold_threshold
                        )
                if is_heavy_cold:
                    heavy_cold_rids_this_pass.add(rid)
                    age = state.dispatch_count - state.first_seen_dispatch[rid]
                    if age >= aging_skips and (cold_budget is None or cold_budget > 0):
                        cold_candidates.append(
                            (-age, prompt_len, state.arrival_seq[rid], rid)
                        )
                item_info[rid] = (
                    is_heavy_cold,
                    prompt_len,
                    state.arrival_seq[rid],
                    True,
                )

            promoted_cold_rids: set[str] = set()
            if cold_candidates:
                cold_candidates.sort()
                promote_limit = (
                    len(cold_candidates)
                    if cold_budget is None
                    else min(cold_budget, len(cold_candidates))
                )
                promoted_cold_rids = {c[3] for c in cold_candidates[:promote_limit]}

            def _sort_key(dr: Any) -> tuple[int, int, int]:
                rid = dr.req.rid
                is_heavy_cold, prompt_len, arr_seq, is_ready = item_info[rid]
                if not is_ready:
                    return (2, arr_seq, prompt_len)
                if rid in promoted_cold_rids:
                    tier = -1
                elif not is_heavy_cold:
                    tier = 0
                else:
                    tier = 1
                return (tier, prompt_len, arr_seq)

            ordered = sorted(items, key=_sort_key)
            if hasattr(queue_obj, "reorder"):
                queue_obj.reorder(ordered)

            if cold_budget is not None:
                warm_ready = sum(
                    1
                    for dr in ordered
                    if item_info[dr.req.rid][3] and not item_info[dr.req.rid][0]
                )
                # Ordered queue places promoted cold (<= cold_budget) and all
                # warm requests ahead of remaining heavy cold requests, so
                # warm_ready + cold_budget admits every ready warm request plus
                # at most cold_budget heavy cold requests.
                max_allowed = warm_ready + cold_budget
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
            if rid is not None:
                actual_uncached = _actual_uncached_tokens(dr)
                is_actual_cold = (
                    actual_uncached > cold_threshold
                    if actual_uncached is not None
                    else rid in heavy_cold_rids_this_pass
                )
                if is_actual_cold:
                    state.cold_rids.add(rid)
            sid = getattr(req, "session_id", None)
            if sid is not None:
                origin_ids = getattr(req, "origin_input_ids", None)
                state.mark_session_seen(
                    sid, len(origin_ids) if origin_ids is not None else 0
                )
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

        return result

    _cap_prealloc_inflight.__name__ = "cap_prealloc_inflight"
    return _cap_prealloc_inflight


def hook_specs(
    *,
    max_admit_per_step: int | None = None,
    max_inflight_prealloc: int | None = None,
    prealloc_warm_first: bool | None = None,
    max_cold_inflight_prealloc: int | None = None,
    max_prealloc_per_step: int | None = None,
    max_prealloc_hbm_ratio: float | None = None,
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
    per_step_prealloc = (
        envs.SGLANG_TPU_DECODE_MAX_PREALLOC_PER_STEP.get()
        if max_prealloc_per_step is None
        else int(max_prealloc_per_step)
    )
    hbm_ratio = (
        envs.SGLANG_TPU_DECODE_MAX_PREALLOC_HBM_RATIO.get()
        if max_prealloc_hbm_ratio is None
        else float(max_prealloc_hbm_ratio)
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
    if (
        prealloc_limit > 0
        or warm_first
        or max_cold > 0
        or per_step_prealloc > 0
        or hbm_ratio > 0.0
    ):
        specs.append(
            (
                "sglang.srt.disaggregation.decode.DecodePreallocQueue.move_preallocated",
                make_prealloc_inflight_cap(
                    prealloc_limit,
                    warm_first=warm_first,
                    max_cold_inflight=max_cold,
                    max_prealloc_per_step=per_step_prealloc,
                    max_prealloc_hbm_ratio=hbm_ratio,
                ),
                HookType.AROUND,
            )
        )
    return specs
