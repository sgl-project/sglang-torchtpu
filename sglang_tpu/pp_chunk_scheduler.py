# SPDX-License-Identifier: Apache-2.0
"""Prefill admission using a profiled TPU pipeline step budget."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Optional

import torch

from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import (
    WAITING_QUEUE_PREFIX_MATCH_MAX,
    AddReqResult,
    PrefillAdder,
    matched_prefix_len,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule
from sglang_tpu.envs import envs
from sglang_tpu.pp_attention_capacity import (
    attention_schedule_capacity,
)
from sglang_tpu.pp_chunks import (
    StepCostModel,
    chunk_block_size,
    chunk_granularity,
    is_step_target_ms,
    longest_prompt,
    pipeline_prefill_is_chunked,
    profile_points,
    stage_min_samples,
)

logger = logging.getLogger(__name__)

# Fraction of the slowest in-flight microbatch's modeled duration that new
# steps may fill inside a lockstep PP wave. Strictly below 1.0 so a transient
# heavy batch decays monotonically back to the base target once it exits rather
# than latching across pipeline cycles: 0.90 clears the quarter-step floor
# overshoot on short requests while keeping >= 90% wave utilization.
_WAVE_TARGET_DECAY = 0.90

# Maximum multiplier applied to the profiled prefix-free base step target when
# pending prefill work saturates the pipeline. The base target is calibrated at
# prefix=0, so deep-context continuations otherwise clamp to the quarter-step
# floor and pay up to 4x per-step linear/host overhead while stalling behind
# heavier cached turns in lockstep waves. Capping at 3.0x recovers >85% of
# linear amortization across 4k/8k/16k chunk sizes while keeping drain and
# head-of-line queuing latency bounded.
_CONGESTION_TARGET_MAX_MULTIPLIER = 3.0

# Pending prefill backlog (in multiples of one full pipeline fill,
# pp_size * full_step) at which the congestion target reaches
# _CONGESTION_TARGET_MAX_MULTIPLIER. Below 1.0 fill (lone prompts and light
# load) the base target stays at 1.0x to preserve low fill/drain latency.
_CONGESTION_RAMP_PIPELINES = 4.0


def prune_cached_prefix(cached_prefix: dict[str, int], waiting_queue) -> None:
    """Drop cached-prefix entries for requests that have left ``waiting_queue``."""
    waiting = {req.rid for req in waiting_queue}
    for rid in [rid for rid in cached_prefix if rid not in waiting]:
        del cached_prefix[rid]


def _pending_prefill_tokens(
    *,
    max_pending: int,
    cached_prefix: dict[str, int],
    waiting_queue,
    chunked_req: Optional[Req],
    mbs,
    last_mbs,
    tree_cache,
) -> int:
    """Count unscheduled and in-flight prefill tokens, stopping prefix matches
    once ``max_pending`` tokens have been accumulated.

    Args:
        max_pending: Saturation token ceiling where waiting-queue matching stops.
        cached_prefix: One-time cached prefix token counts per waiting ``rid``;
            entries for departed requests are pruned in place.
        waiting_queue: Scheduler waiting requests (identical on every rank).
        chunked_req: Active partial prefill request, or None.
        mbs: Scheduler microbatch ring slots.
        last_mbs: Last post-processed microbatch per ring slot.
        tree_cache: Prefix cache consulted once per newly waiting request.
    """
    requests = list(waiting_queue)
    if chunked_req is not None:
        requests.append(chunked_req)
    prune_cached_prefix(cached_prefix, waiting_queue)
    seen = set()
    pending = 0
    matches_left = WAITING_QUEUE_PREFIX_MATCH_MAX
    for req in requests:
        if req.rid in seen:
            continue
        seen.add(req.rid)
        # The policy's match counts host hits; a partial request's computed
        # chunks extend prefix_len past that match.
        cached = max(req.prefix_len, req.num_matched_prefix_tokens)
        if cached == 0 and req.rid in cached_prefix:
            cached = cached_prefix[req.rid]
        elif cached == 0 and matches_left > 0:
            # Matched once per waiting request; its cached prefix is not pending work,
            # and the match refreshes that prefix's recency ahead of admission.
            matches_left -= 1
            cached = matched_prefix_len(tree_cache, req)
            cached_prefix[req.rid] = cached
        pending += max(len(req.origin_input_ids) + len(req.output_ids) - cached, 0)
        if pending >= max_pending:
            # The budget saturates at max_pending; the rest need no match.
            break
    # A micro-batch slot holds its batch until the result is processed, when
    # the same batch is recorded as the slot's last batch.
    for batch, done in zip(mbs, last_mbs):
        if batch is not None and batch is not done:
            pending += _prefill_tokens(batch)
    return pending


def _step_limit_from_pending(
    *,
    cost: StepCostModel,
    spread: float,
    chunked_prefill_size: int,
    pp_size: int,
    pending: int,
) -> int:
    """Bucket cap for ``pending`` prefill tokens spread across ``pp_size`` stages."""
    top = cost.buckets[-1]
    # A full step holds at most the admission cap; a compile bucket above it only pads.
    full_step = min(top, chunked_prefill_size)
    if pending >= pp_size * full_step:
        return top
    granule = cost.granularity
    granules = math.ceil(pending / (pp_size * spread * granule))
    return min(top, max(granule, granules * granule))


def pending_step_limit(
    *,
    cost: StepCostModel,
    spread: float,
    chunked_prefill_size: int,
    cached_prefix: dict[str, int],
    waiting_queue,
    chunked_req: Optional[Req],
    mbs,
    last_mbs,
    tree_cache,
) -> int:
    """Spread outstanding prefill work over stages, rounded up to a bucket.

    Outstanding work is the unscheduled tokens of waiting and partial
    requests plus the chunks launched into the pipeline whose results have
    not come back. A lone prompt splits into ``spread`` chunks per stage; under
    load the chunks grow with the work already in flight. Every stage runs
    every chunk, so a costly chunk already in the pipeline lengthens the
    pipeline's fill and drain; under the lockstep wave the slowest forward of
    each wave also holds back the other stages.
    Below a full step per stage, the work is split over ``spread`` times as
    many steps; at or above it, every step takes the largest bucket.
    """
    pp_size, top = get_parallel().pp_size, cost.buckets[-1]
    full_step = min(top, chunked_prefill_size)
    pending = _pending_prefill_tokens(
        max_pending=pp_size * full_step,
        cached_prefix=cached_prefix,
        waiting_queue=waiting_queue,
        chunked_req=chunked_req,
        mbs=mbs,
        last_mbs=last_mbs,
        tree_cache=tree_cache,
    )
    return _step_limit_from_pending(
        cost=cost,
        spread=spread,
        chunked_prefill_size=chunked_prefill_size,
        pp_size=pp_size,
        pending=pending,
    )


def congestion_step_target_ms(
    *,
    cost: StepCostModel,
    pending: int,
    pp_size: int,
    chunked_prefill_size: int,
    max_multiplier: float = _CONGESTION_TARGET_MAX_MULTIPLIER,
    ramp_pipelines: float = _CONGESTION_RAMP_PIPELINES,
) -> float:
    """Step target in ms lifted smoothly with prefill backlog above one full
    pipeline of work.

    Preserves explicit fixed step targets (``cost.floor_counts_step=True``,
    installed by ``SGLANG_TPU_PP_CHUNK_TARGET_MS``) unchanged.

    Args:
        cost: Base profiled step cost model.
        pending: Unscheduled plus in-flight prefill tokens.
        pp_size: Number of pipeline stages.
        chunked_prefill_size: Scheduler's per-step prefill token admission cap.
        max_multiplier: Upper multiplier on ``cost.target_ms`` under saturation;
            values ``<= 1.0`` keep the base target.
        ramp_pipelines: Pending backlog (in multiples of ``pp_size * full_step``)
            where the linear ramp from 1.0x reaches ``max_multiplier``.
    """
    if cost.floor_counts_step or max_multiplier <= 1.0:
        return cost.target_ms
    full_step = min(cost.buckets[-1], chunked_prefill_size)
    pipeline_capacity = pp_size * full_step
    if pipeline_capacity <= 0 or pending <= pipeline_capacity:
        return cost.target_ms
    if ramp_pipelines <= 1.0:
        fraction = 1.0
    else:
        backlog_pipelines = pending / pipeline_capacity
        fraction = min((backlog_pipelines - 1.0) / (ramp_pipelines - 1.0), 1.0)
    return cost.target_ms * (1.0 + (max_multiplier - 1.0) * fraction)


def _prefill_tokens(batch: ScheduleBatch) -> int:
    """Prefill tokens of a launched batch. A decode batch keeps the token
    count of the prefill it was built from, and a mixed batch counts one
    token per decode row."""
    if not batch.forward_mode.is_extend():
        return 0
    return (batch.extend_num_tokens or 0) - len(batch.decoding_reqs or ())


def _batch_step_ms(cost: StepCostModel, batch: ScheduleBatch) -> float:
    """Modeled per-stage duration in ms of a launched extend/mixed microbatch.

    Returns 0.0 for decode, target-verify, or stub batches without row lengths
    so stale decode fields never inflate the wave target.

    Args:
        cost: Profiled per-stage step cost model shared across all ranks.
        batch: A microbatch residing in the scheduler's ``mbs`` ring.
    """
    if not batch.forward_mode.is_extend() or batch.forward_mode.is_target_verify():
        return 0.0
    prefix_lens = getattr(batch, "prefix_lens", None)
    extend_lens = getattr(batch, "extend_lens", None)
    if not prefix_lens or not extend_lens or len(prefix_lens) != len(extend_lens):
        return 0.0
    return cost.batch_step_ms(prefix_lens, extend_lens)


def _configured_wave_target_decay() -> float:
    """Return the effective ``wave_step_target_ms`` damping factor in ``[0, 1]``.

    Negative values (the default ``-1.0``) keep ``_WAVE_TARGET_DECAY`` (0.90)
    verbatim; non-negative values clamp to ``[0.0, 1.0]``, with ``0.0``
    disabling wave-shadow target inflation cleanly.
    """
    raw = float(envs.SGLANG_TPU_PP_WAVE_TARGET_DECAY.get())
    if math.isnan(raw) or raw < 0.0:
        return _WAVE_TARGET_DECAY
    return min(1.0, max(0.0, raw))


def wave_step_target_ms(
    *,
    cost: StepCostModel,
    mbs,
    last_mbs,
    decay: Optional[float] = None,
) -> float:
    """Effective step target in ms for the next microbatch, raised to pack
    into the lockstep shadow of any heavier microbatch still in flight.

    Derived purely from ``mbs`` and ``last_mbs`` (which are identical on every
    PP and TP rank before admission) with zero collectives and zero mutable
    wave state.

    Args:
        cost: Base profiled step cost model.
        mbs: Scheduler microbatch ring slots.
        last_mbs: Last post-processed microbatch per ring slot.
        decay: Optional damping factor in ``[0, 1]`` applied to the slowest
            in-flight microbatch duration; ``None`` reads
            ``SGLANG_TPU_PP_WAVE_TARGET_DECAY`` (defaulting to
            ``_WAVE_TARGET_DECAY = 0.90`` when negative). Values strictly
            below 1.0 guarantee monotonic decay back to ``cost.target_ms``
            after heavy batches exit; ``0.0`` disables wave-shadow inflation.
    """
    eff_decay = _configured_wave_target_decay() if decay is None else float(decay)
    if eff_decay <= 0.0:
        return cost.target_ms
    eff_decay = min(1.0, eff_decay)
    max_inflight_ms = 0.0
    for batch, done in zip(mbs, last_mbs):
        if batch is not None and batch is not done:
            max_inflight_ms = max(max_inflight_ms, _batch_step_ms(cost, batch))
    return max(cost.target_ms, eff_decay * max_inflight_ms)


def resolve_step_budget(
    *,
    cost: StepCostModel,
    spread: float,
    chunked_prefill_size: int,
    cached_prefix: dict[str, int],
    waiting_queue,
    chunked_req: Optional[Req],
    mbs,
    last_mbs,
    tree_cache,
) -> tuple[StepCostModel, int]:
    """Compute the per-step ``(cost_model, step_limit)`` combining pending
    spread, congestion target lift, and lockstep wave-shadow packing.

    Derived purely from queue and ring inputs that are identical on every PP
    and TP rank before admission, requiring zero collectives.

    Args:
        cost: Base profiled step cost model (never mutated).
        spread: Agreed pipeline spread factor for unsaturated pending work.
        chunked_prefill_size: Scheduler's per-step prefill token admission cap.
        cached_prefix: One-time cached prefix token counts per waiting ``rid``;
            pruned and updated in place.
        waiting_queue: Scheduler waiting requests.
        chunked_req: Active partial prefill request, or None.
        mbs: Scheduler microbatch ring slots.
        last_mbs: Last post-processed microbatch per ring slot.
        tree_cache: Prefix cache used for one-time waiting request matching.
    """
    pp_size = get_parallel().pp_size
    top = cost.buckets[-1]
    full_step = min(top, chunked_prefill_size)
    wave_target_ms = wave_step_target_ms(
        cost=cost,
        mbs=mbs,
        last_mbs=last_mbs,
        decay=_configured_wave_target_decay(),
    )

    if cost.floor_counts_step:
        max_pending = pp_size * full_step
        max_congestion_ms = cost.target_ms
    else:
        max_pending = math.ceil(pp_size * full_step * _CONGESTION_RAMP_PIPELINES)
        max_congestion_ms = cost.target_ms * _CONGESTION_TARGET_MAX_MULTIPLIER

    # Skip waiting-queue prefix matching when an in-flight heavy microbatch
    # already sets a wave target at or above the congestion ceiling.
    if wave_target_ms >= max_congestion_ms and wave_target_ms > cost.target_ms:
        prune_cached_prefix(cached_prefix, waiting_queue)
        step_limit = top
        effective_target_ms = wave_target_ms
    else:
        pending = _pending_prefill_tokens(
            max_pending=max_pending,
            cached_prefix=cached_prefix,
            waiting_queue=waiting_queue,
            chunked_req=chunked_req,
            mbs=mbs,
            last_mbs=last_mbs,
            tree_cache=tree_cache,
        )
        congestion_target_ms = congestion_step_target_ms(
            cost=cost,
            pending=pending,
            pp_size=pp_size,
            chunked_prefill_size=chunked_prefill_size,
        )
        effective_target_ms = max(cost.target_ms, congestion_target_ms, wave_target_ms)
        if wave_target_ms > cost.target_ms:
            # Unlock the full compiled bucket range to pack into the lockstep
            # shadow of the heavier microbatch already in flight.
            step_limit = top
        else:
            step_limit = _step_limit_from_pending(
                cost=cost,
                spread=spread,
                chunked_prefill_size=chunked_prefill_size,
                pp_size=pp_size,
                pending=pending,
            )

    if effective_target_ms > cost.target_ms:
        # Make the quarter-step floor count tokens already admitted so extra
        # waiting requests pack cleanly up to the lifted target without
        # overshooting it by an additional quarter-step.
        step_cost = replace(
            cost,
            target_ms=effective_target_ms,
            floor_counts_step=True,
        )
    else:
        step_cost = cost
    return step_cost, step_limit


class TpuPipelinePrefillAdder(PrefillAdder):
    """Apply time and attention limits alongside the allocator's KV budgets."""

    # Class-level defaults keep __new__-constructed unit-test doubles valid.
    chunk_share_min_tokens: Optional[int] = None
    max_batch_host_hit_tokens: Optional[int] = None
    step_host_hit_tokens: int = 0
    _chunked_req_shared: bool = False
    _shared_waiting_admitted: int = 0

    def __init__(
        self, *args: Any, cost: StepCostModel, step_limit: int, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self.cost = cost
        self.step_limit = step_limit
        self.step_tokens = 0
        self.step_pairs = 0.0
        self.step_squares = 0.0
        self.step_schedule = 0
        self.step_host_hit_tokens = 0
        self._chunked_req_shared = False
        self._shared_waiting_admitted = 0
        mixed = kwargs.get("num_mixed_decode_tokens", args[7] if len(args) > 7 else 0)
        if self.running_batch is not None and mixed:
            # Mixed decode tokens have already been reserved in rem_input_tokens.
            for req in self.running_batch.reqs[:mixed]:
                self._account(1, len(req.origin_input_ids) + len(req.output_ids) - 1)

    def _account(self, tokens: int, prefix: int) -> None:
        self.step_tokens += tokens
        self.step_pairs += tokens * prefix
        self.step_squares += tokens * tokens
        self.step_schedule += self.cost.pairs(tokens, prefix)

    def _min_share_keep(self, share_limit: int) -> int:
        """Minimum page-aligned tokens kept by the continuing chunk when sharing."""
        min_tokens = self.chunk_share_min_tokens
        if min_tokens is None:
            min_tokens = get_schedule().prefill_chunk_share_min_tokens
        if min_tokens > 0:
            return min(self.ceil_paged_tokens(min_tokens), share_limit)
        return min(self.cost.granularity, share_limit)

    def _step_ms_with(self, tokens: int, prefix: int) -> float:
        """Modeled step time in ms if ``tokens`` behind ``prefix`` join this step."""
        total_tokens = self.step_tokens + tokens
        if total_tokens <= 0:
            return 0.0
        padded = next(
            (b for b in self.cost.buckets if b >= total_tokens),
            self.cost.buckets[-1],
        )
        return self.cost.step_ms(
            padded,
            self.step_pairs + tokens * prefix,
            self.step_squares + tokens * tokens,
        )

    def _compute_cap_and_budget(
        self,
        req: Req,
        *,
        include_pending_host_load: bool,
        allow_first_sharer: bool,
    ) -> tuple[int, int, int, int]:
        """Compute ``(cap, budget, prefix, remaining)`` for ``req`` on this step.

        Args:
            req: Candidate prefill or continuation request.
            include_pending_host_load: Whether unmaterialized host prefix hits
                should be folded into ``prefix`` ahead of admission.
            allow_first_sharer: When True (chunk sharing is active and zero
                waiting requests have joined yet), guarantee progress for the
                first waiting request that fits ``rem_chunk_tokens`` and the
                attention ``schedule`` capacity.
        """
        original = self.rem_chunk_tokens
        prefix = req.prefix_len
        if include_pending_host_load and req.needs_host_load_back():
            prefix += req.host_hit_length
        remaining = len(req.full_untruncated_fill_ids) - prefix
        cap = self.cost.chunk(
            prefix,
            remaining,
            self.step_tokens,
            self.step_pairs,
            self.step_squares,
            self.step_limit,
            self.step_schedule,
        )
        # A cap under one page admits nothing once page-aligned below.
        if (
            cap < min(remaining, self.page_size)
            and not self.can_run_list
            and original > 0
        ):
            granule = min(remaining, self.cost.granularity)
            if (
                self.cost.schedule is None
                or self.step_schedule + self.cost.pairs(granule, prefix)
                <= self.cost.schedule[0]
            ):
                cap = granule
            elif self.step_schedule == 0:
                raise ValueError(
                    "The minimum pipeline chunk exceeds the attention schedule capacity; "
                    "reduce --chunked-prefill-size or --context-length."
                )
            # Otherwise mixed decode rows hold the capacity; the request waits a step.
        if (
            allow_first_sharer
            and cap < remaining
            and self.ceil_paged_tokens(remaining) <= original
            and (
                self.cost.schedule is None
                or self.step_schedule + self.cost.pairs(remaining, prefix)
                <= self.cost.schedule[0]
            )
        ):
            cap = remaining
        # Admission reserves whole KV pages; the cost model counts query tokens.
        if cap >= remaining:
            budget = self.ceil_paged_tokens(cap)
        else:
            budget = cap // self.page_size * self.page_size
        budget = min(budget, max(original, 0) // self.page_size * self.page_size)
        cap = min(cap, budget)
        return cap, budget, prefix, remaining

    @contextmanager
    def _request_budget(
        self,
        req: Req,
        *,
        include_pending_host_load: bool = True,
        allow_first_sharer: bool = False,
    ) -> Iterator[int]:
        original = self.rem_chunk_tokens
        cap, budget, _, _ = self._compute_cap_and_budget(
            req,
            include_pending_host_load=include_pending_host_load,
            allow_first_sharer=allow_first_sharer,
        )
        self.rem_chunk_tokens = budget
        before = len(self.can_run_list)
        try:
            yield cap
        finally:
            used_budget = budget - self.rem_chunk_tokens
            self.rem_chunk_tokens = original - used_budget
            if len(self.can_run_list) > before:
                self._account(req.extend_len, req.prefix_len)

    def add_chunked_req(self, req: Req) -> Optional[Req]:
        original = self.rem_chunk_tokens
        unshared_cap, unshared_budget, prefix, remaining = self._compute_cap_and_budget(
            req,
            include_pending_host_load=False,
            allow_first_sharer=False,
        )
        if unshared_cap <= 0:
            return req

        share_limit = getattr(self, "chunked_req_limit", None)
        if share_limit is not None:
            # PrefillChunkSharer sizes chunked_req_limit against the static
            # chunk budget (original). Scale its reservation against this
            # step's dynamic unshared_budget so short waiting requests can join
            # even when unshared_budget < original, without splitting a tail
            # that already finishes within unshared_budget.
            reserved = max(original - share_limit, 0)
            min_keep = self._min_share_keep(share_limit)
            if unshared_budget < remaining:
                shared_budget = max(
                    min_keep,
                    (unshared_budget - reserved) // self.page_size * self.page_size,
                )
                budget = min(shared_budget, share_limit, unshared_budget)
            else:
                budget = min(unshared_budget, share_limit)
            unshared_take = min(remaining, unshared_budget)
            unshared_ms = self._step_ms_with(unshared_take, prefix)
        else:
            budget = unshared_budget
            unshared_take = 0
            unshared_ms = 0.0

        self.rem_chunk_tokens = budget
        before = len(self.can_run_list)
        try:
            result = super().add_chunked_req(req)
        finally:
            used_budget = budget - self.rem_chunk_tokens
            self.rem_chunk_tokens = original - used_budget
            if len(self.can_run_list) > before:
                self._account(req.extend_len, req.prefix_len)

        if len(self.can_run_list) > before and share_limit is not None:
            if result is not None:
                self._chunked_req_shared = True
            if req.extend_len < unshared_take and unshared_ms > self.cost.target_ms:
                # Hand the step time yielded by trimming chunked_req to the
                # waiting sharers on this pass without mutating the shared model.
                self.cost = replace(self.cost, target_ms=unshared_ms)
        return result

    def _max_batch_host_hit_tokens(self) -> int:
        """Per-microbatch cap on cumulative host-load-back tokens (0 = off)."""
        limit = self.max_batch_host_hit_tokens
        if limit is None:
            limit = envs.SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS.get()
        return max(0, int(limit or 0))

    @staticmethod
    def _pending_host_hit_tokens(req: Req) -> int:
        """Host prefix tokens that admitting ``req`` will H2D load-back."""
        needs_fn = getattr(req, "needs_host_load_back", None)
        if needs_fn is not None and needs_fn():
            return max(0, int(getattr(req, "host_hit_length", 0) or 0))
        return 0

    def _exceeds_batch_host_hit_budget(self, req: Req) -> bool:
        """Return True when packing ``req`` into a microbatch that already has
        pending host-load-back work would exceed the per-step host-load-back
        token cap.

        Gating on ``self.step_host_hit_tokens <= 0`` (rather than
        ``not self.can_run_list``) ensures solo requests and the first host-hit
        waiting request sharing a pass with a ``host_hit=0`` continuing
        ``chunked_req`` (trimmed by ``PrefillChunkSharer``) always make forward
        progress instead of deferring every step into a solo-crawl.
        """
        limit = self._max_batch_host_hit_tokens()
        if limit <= 0 or self.step_host_hit_tokens <= 0:
            return False
        cand_host_hit = self._pending_host_hit_tokens(req)
        return cand_host_hit > 0 and (self.step_host_hit_tokens + cand_host_hit) > limit

    def should_defer(self, req: Req) -> bool:
        if self._exceeds_batch_host_hit_budget(req):
            return True
        return super().should_defer(req)

    def add_one_req(
        self,
        req: Req,
        has_chunked_req: bool,
        truncation_align_size: Optional[int],
        chunk_tokens_cap: Optional[int] = None,
    ) -> AddReqResult:
        if self._exceeds_batch_host_hit_budget(req):
            return AddReqResult.OTHER
        before = len(self.can_run_list)
        cand_host_hit = self._pending_host_hit_tokens(req)
        allow_first_sharer = (
            has_chunked_req
            and self._chunked_req_shared
            and self._shared_waiting_admitted == 0
        )
        with self._request_budget(req, allow_first_sharer=allow_first_sharer) as cap:
            if cap <= 0:
                return AddReqResult.OTHER
            remaining = len(req.full_untruncated_fill_ids) - req.prefix_len
            if req.needs_host_load_back():
                remaining -= req.host_hit_length
            if has_chunked_req and cap < remaining:
                return AddReqResult.OTHER
            result = super().add_one_req(
                req=req,
                has_chunked_req=has_chunked_req,
                truncation_align_size=truncation_align_size,
                chunk_tokens_cap=chunk_tokens_cap,
            )
        if len(self.can_run_list) > before:
            loaded_host_hit = max(
                cand_host_hit,
                int(getattr(req, "host_loaded_length", 0) or 0),
            )
            self.step_host_hit_tokens += loaded_host_hit
            if self._chunked_req_shared:
                self._shared_waiting_admitted += 1
        if self.new_chunked_req is not None:
            return AddReqResult.OTHER
        return self.budget_state() if len(self.can_run_list) > before else result


def _target_views(*, world_group: Any) -> list[tuple[float | None, str | None]]:
    """Every rank's fixed chunk step target and its parse error, gathered before
    profiling so that a bad or rank-local value fails every rank instead of
    stranding peers."""
    field = envs.SGLANG_TPU_PP_CHUNK_TARGET_MS
    raw = os.getenv(field.name)
    target_ms, error = None, None
    # Parsed here, not with get(), which warns and falls back to the default.
    # An empty value and "None" (the env API's explicit unset) mean unset.
    try:
        unset = raw is None or not raw.strip() or raw == str(None)
        target_ms = None if unset else field.parse(raw)
    except ValueError as exc:
        error = str(exc)
    if target_ms is not None and not is_step_target_ms(target_ms):
        error = f"{target_ms} is not a positive number of ms"
    views = [None] * world_group.world_size
    torch.distributed.all_gather_object(
        views, (target_ms, error), group=world_group.cpu_group
    )
    return views


def _check_target_views(views: list[tuple[float | None, str | None]]) -> float | None:
    """The agreed step target from every rank's (target, parse error) view."""
    errors = sorted({error for _, error in views if error is not None})
    if errors:
        raise ValueError(f"SGLANG_TPU_PP_CHUNK_TARGET_MS: {'; '.join(errors)}")
    if len({ms for ms, _ in views}) > 1:
        raise ValueError(
            "SGLANG_TPU_PP_CHUNK_TARGET_MS differs across ranks: "
            f"{sorted({str(ms) for ms, _ in views})}"
        )
    return views[0][0]


def _strict_float_env(field: Any) -> float | str:
    """The env's float, or its raw text when that does not parse, which get()
    would replace with the default after a warning. Unset, empty and "None"
    give the default."""
    raw = os.getenv(field.name)
    if raw is None or not raw.strip() or raw == str(None):
        return field._resolve_default()
    try:
        return field.parse(raw)
    except ValueError:
        return raw


def _check_chunk_env(
    values: list[tuple[bool, float | str, float | str]],
    target_views: list[tuple[float | None, str | None]],
) -> tuple[float | None, float, float | None] | None:
    """(slack, spread, step target) agreed by every rank, or None with dynamic
    chunks off, which leaves the target unchecked since nothing reads it. A
    slack or spread a rank could not parse arrives as its raw text."""
    if len({dynamic for dynamic, _, _ in values}) > 1:
        raise ValueError(
            "SGLANG_TPU_PP_DYNAMIC_CHUNKS must be the same on every rank; ranks "
            "that size steps differently deadlock the pipeline."
        )
    if not values[0][0]:
        return None
    target_ms = _check_target_views(target_views)
    # A fixed step target ignores the slack, so only an unset target checks it.
    uses_slack = target_ms is None
    for _, slack, spread in values:
        if uses_slack and isinstance(slack, str):
            raise ValueError(f'SGLANG_TPU_PP_CHUNK_SLACK="{slack}" is not a number.')
        if isinstance(spread, str):
            raise ValueError(f'SGLANG_TPU_PP_CHUNK_SPREAD="{spread}" is not a number.')
        if uses_slack and not 0 <= slack < math.inf:
            raise ValueError(
                "SGLANG_TPU_PP_CHUNK_SLACK must be finite and nonnegative."
            )
        if not 1 <= spread < math.inf:
            raise ValueError(
                "SGLANG_TPU_PP_CHUNK_SPREAD must be finite and at least 1."
            )
    checked = {(slack if uses_slack else None, spread) for _, slack, spread in values}
    if len(checked) > 1:
        names = (
            "SGLANG_TPU_PP_CHUNK_SLACK and SGLANG_TPU_PP_CHUNK_SPREAD"
            if uses_slack
            else "SGLANG_TPU_PP_CHUNK_SPREAD"
        )
        raise ValueError(
            f"{names} must be the same on every rank; ranks that size steps "
            "differently deadlock the pipeline."
        )
    # The slack is None with a target, which ignores it.
    return (values[0][1] if uses_slack else None, values[0][2], target_ms)


def _agreed_chunk_env(
    world_group: Any, target_views: list[tuple[float | None, str | None]]
) -> tuple[float | None, float, float | None] | None:
    # Gathered before profiling and checked on the gathered values, so a rank
    # with a different env fails with its peers instead of leaving them waiting.
    values = [None] * world_group.world_size
    torch.distributed.all_gather_object(
        values,
        (
            envs.SGLANG_TPU_PP_DYNAMIC_CHUNKS.get(),
            _strict_float_env(envs.SGLANG_TPU_PP_CHUNK_SLACK),
            _strict_float_env(envs.SGLANG_TPU_PP_CHUNK_SPREAD),
        ),
        group=world_group.cpu_group,
    )
    return _check_chunk_env(values, target_views)


def profile_cost_model(
    *, runner, page_size: int, chunked_prefill_size: int, world_group
) -> Optional[tuple[StepCostModel, float]]:
    """Profile every stage after compilation and share the slowest cost curve.

    Returns it with the spread every rank agreed on, or None when the pipeline
    does not size its prefill chunks dynamically."""
    if not pipeline_prefill_is_chunked():
        return None
    # Both gathers run on every rank. The target is checked only with dynamic
    # chunks on, and before the slack, which a fixed target ignores.
    target_views = _target_views(world_group=world_group)
    agreed = _agreed_chunk_env(world_group, target_views)
    if agreed is None:
        return None
    if not get_exec().graph.enable_torch_compile:
        raise ValueError("TPU pipeline dynamic chunks require --enable-torch-compile.")
    slack, spread, target_ms = agreed
    policy = runner.compile_policy
    granularity = chunk_granularity(
        chunk_block_size(page_size), chunked_prefill_size, True
    )
    buckets = policy.t_bucketer.buckets
    if buckets[-1] > runner.model_config.context_len:
        raise ValueError(
            "TPU pipeline dynamic chunks require --chunked-prefill-size "
            "not to exceed --context-length."
        )
    schedule = attention_schedule_capacity(runner, policy)
    from sglang_tpu.pp_chunks import chunk_pairs

    if schedule is not None and chunk_pairs(schedule, buckets[-1], 0) > schedule[0]:
        raise ValueError(
            "A full pipeline chunk exceeds the attention schedule capacity."
        )
    from sglang_tpu.pp_profile import profile_cache

    samples: list[tuple[int, int, float]] = []
    with profile_cache(policy, buckets[-1]):
        for tokens, prefix in profile_points(
            buckets, buckets[-1], runner.model_config.context_len, schedule
        ):
            kwargs = dict(
                num_tokens=tokens, bs=1, mode=ForwardMode.EXTEND, profile_prefix=prefix
            )
            policy._run_one(**kwargs)
            elapsed = min(policy._run_one(**kwargs) for _ in range(2))
            samples.append((tokens, prefix, elapsed))
    # Every rank fits one model from every rank's samples (the fastest device of
    # each stage, then the slowest stage), so the devices of a multi-device stage
    # admit the same chunks.
    # TODO(yinlin09): all schedulers of a stage must pick identical chunks each step;
    # let the stage leader decide and broadcast, or check agreement in the stage.
    reports = [None] * world_group.world_size
    torch.distributed.all_gather_object(
        reports,
        (get_parallel().pp_rank, samples, schedule),
        group=world_group.cpu_group,
    )
    schedules = [report[2] for report in reports if report[2] is not None]
    stage_samples = stage_min_samples([(stage, timed) for stage, timed, _ in reports])
    cost = StepCostModel.fit(
        stage_samples,
        slack=slack,
        granularity=granularity,
        schedule=min(schedules) if schedules else None,
        target_ms=target_ms,
    )
    context_len = runner.model_config.context_len
    if cost.schedule is not None:
        # The smallest chunk behind the longest prefix must fit, so that no
        # prompt within the context length is refused inside the scheduler.
        longest = longest_prompt(cost.schedule, granularity, context_len)
        if longest < context_len:
            raise ValueError(
                f"The batched attention kernel can schedule the last "
                f"{granularity}-token chunk of prompts up to {longest} tokens; "
                f"lower --context-length from {context_len} to {longest}."
            )
    if target_ms is not None and cost.target_ms > target_ms:
        logger.warning(
            "SGLANG_TPU_PP_CHUNK_TARGET_MS=%s is below the modeled prefix-free "
            "top-bucket step (slowest ladder entry plus largest attention slope "
            "over the stages); the step target is %.1f ms.",
            target_ms,
            cost.target_ms,
        )
    if get_parallel().pp_rank == 0 and get_parallel().tp_rank == 0:
        # Every rank installs the same model.
        logger.info(
            "TPU pipeline chunks: %s; spread %s; stage samples %s",
            cost.describe(),
            spread,
            stage_samples,
        )
        logger.debug(
            "TPU pipeline chunks: (stage, samples, schedule) per rank %s", reports
        )
    return cost, spread
