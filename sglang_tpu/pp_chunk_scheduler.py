# SPDX-License-Identifier: Apache-2.0
"""Prefill admission using a profiled TPU pipeline step budget."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Optional

import torch

from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import (
    WAITING_QUEUE_PREFIX_MATCH_MAX,
    AddReqResult,
    PrefillAdder,
    matched_prefix_len,
)
from sglang.srt.managers.scheduler_components.prefill_chunk_sharer import (
    PrefillChunkSharer,
)
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang_tpu.envs import envs
from sglang_tpu.pp_attention_capacity import (
    attention_schedule_capacity,
)
from sglang_tpu.pp_chunks import (
    StepCostModel,
    chunk_granularity,
    is_step_target_ms,
    longest_prompt,
    pipeline_prefill_is_chunked,
    profile_points,
    stage_min_samples,
)

logger = logging.getLogger(__name__)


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
    # A full step holds at most the admission cap; a compile bucket above it only pads.
    full_step = min(top, chunked_prefill_size)
    requests = list(waiting_queue)
    if chunked_req is not None:
        requests.append(chunked_req)
    waiting = {req.rid for req in waiting_queue}
    for rid in [rid for rid in cached_prefix if rid not in waiting]:
        del cached_prefix[rid]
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
        if pending >= pp_size * full_step:
            # The limit saturates at a full step; the rest need no match.
            break
    # A micro-batch slot holds its batch until the result is processed, when
    # the same batch is recorded as the slot's last batch.
    for batch, done in zip(mbs, last_mbs):
        if batch is not None and batch is not done:
            pending += _prefill_tokens(batch)
    if pending >= pp_size * full_step:
        return top
    granule = cost.granularity
    granules = math.ceil(pending / (pp_size * spread * granule))
    return min(top, max(granule, granules * granule))


def _prefill_tokens(batch: ScheduleBatch) -> int:
    """Prefill tokens of a launched batch. A decode batch keeps the token
    count of the prefill it was built from, and a mixed batch counts one
    token per decode row."""
    if not batch.forward_mode.is_extend():
        return 0
    return (batch.extend_num_tokens or 0) - len(batch.decoding_reqs or ())


class PipelineChunkSharer(PrefillChunkSharer):
    """Chunk sharing for a pipeline prefill, whose step is bound by its cost
    and not by its tokens.

    A prompt prefilled in chunks takes the whole step: behind a prefix of
    several hundred thousand tokens one or two granules cost the step target
    (the attention over the prefix), so the token room the token sharer
    reserves admits no one and every other request waits for the whole prompt
    (seen: 96% of the steps of a full queue carried one sequence, while the
    requests that missed at most 8192 tokens needed 4% of the pipeline's
    time). Here the chunk is cut, down to ``min_tokens`` in whole granules, to
    what leaves the step target for the waiting requests that fit whole beside
    it, and those are the requests that join. The step stays within the
    target the chunk alone is sized for, and the prompt advances every step.

    It reads what every stage holds alike: the queue, the matches, the agreed
    cost model and the step limit of the pass."""

    def __init__(
        self, base: PrefillChunkSharer, *, cost: StepCostModel, step_limit
    ) -> None:
        super().__init__(
            min_tokens=base._min_tokens,
            tree_cache=base._tree_cache,
            prefill_work=base._prefill_work,
            scan_limit=base._scan_limit,
        )
        self._cost = cost
        # () -> the step limit of this pass.
        self._step_limit = step_limit
        # rids that fit beside the continuing chunk of this pass.
        self._joining: set = set()

    def chunk_limit(
        self,
        *,
        chunked_req: Req,
        waiting_queue,
        budget: int,
        page_size: int,
        prefix_matched: bool,
    ) -> Optional[int]:
        self._joining = set()
        cost, limit = self._cost, self._step_limit()
        candidates = list(waiting_queue)[: self._scan_limit]
        if not prefix_matched:
            # As the token sharer: fit is judged by uncached length, head last.
            for req in reversed(candidates):
                match_kv_cache(req, self._tree_cache)
        prefix = chunked_req.prefix_len
        remaining = len(chunked_req.full_untruncated_fill_ids) - prefix
        alone = min(cost.chunk(prefix, remaining, 0, 0.0, 0.0, limit, 0), budget)
        granule = cost.granularity
        keep = -(-self._min_tokens // granule) * granule
        if alone <= keep:
            # The chunk is the least the prompt keeps of a pass already.
            return None
        waiters = []
        for req in candidates:
            work = self._prefill_work(req)
            # Not a request with as much left as the chunked prompt: it
            # keeps its queue place, as with the token sharer.
            if work < remaining:
                cached = len(req.origin_input_ids) + len(req.output_ids) - work
                waiters.append((req.rid, work, cached))
        fits = dict(budget=budget, page_size=page_size, limit=limit)
        joined = self._joined(keep, prefix, waiters, **fits)
        if not joined:
            return None
        waiters = [waiter for waiter in waiters if waiter[0] in joined]
        # The largest chunk beside which the same requests fit.
        for chunk in sorted({alone, *range(keep, alone, granule)}, reverse=True):
            if chunk == keep or self._joined(chunk, prefix, waiters, **fits) == joined:
                break
        self._joining = joined
        return chunk

    def _joined(
        self, chunk: int, prefix: int, waiters, *, budget: int, page_size: int, limit
    ) -> set:
        """rids of ``waiters`` (rid, uncached tokens, cached prefix) that fit
        whole, in queue order, in a step that begins with ``chunk`` tokens of
        the prompt behind ``prefix``: the adder's own sums and its own test."""
        cost = self._cost
        tokens, pairs, squares = chunk, float(chunk * prefix), float(chunk * chunk)
        schedule = cost.pairs(chunk, prefix)
        # Admission reserves whole pages of the pass's token budget.
        room = budget - chunk
        joined = set()
        for rid, work, cached in waiters:
            charge = -(-work // page_size) * page_size
            if charge > room or (
                cost.chunk(cached, work, tokens, pairs, squares, limit, schedule)
                < work
            ):
                continue
            joined.add(rid)
            room -= charge
            tokens += work
            pairs += work * cached
            squares += work * work
            schedule += cost.pairs(work, cached)
        return joined

    def can_join(self, *, req: Req, rem_chunk_tokens: Optional[int]) -> bool:
        """Only the requests the pass's chunk was cut for: the adder ends the
        pass at a request that does not fit its step, so one that would not
        is passed over here and keeps its queue place."""
        return req.rid in self._joining


class TpuPipelinePrefillAdder(PrefillAdder):
    """Apply time and attention limits alongside the allocator's KV budgets."""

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

    @contextmanager
    def _request_budget(
        self, req: Req, *, include_pending_host_load: bool = True
    ) -> Iterator[int]:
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
        # Admission reserves whole KV pages; the cost model counts query tokens.
        budget = (
            self.ceil_paged_tokens(cap)
            if cap >= remaining
            else cap // self.page_size * self.page_size
        )
        budget = min(budget, max(original, 0) // self.page_size * self.page_size)
        cap = min(cap, budget)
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
        with self._request_budget(req, include_pending_host_load=False) as cap:
            if cap <= 0:
                return req
            return super().add_chunked_req(req)

    def add_one_req(
        self,
        req: Req,
        has_chunked_req: bool,
        truncation_align_size: Optional[int],
        chunk_tokens_cap: Optional[int] = None,
    ) -> AddReqResult:
        before = len(self.can_run_list)
        with self._request_budget(req) as cap:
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
    granularity = chunk_granularity(page_size, chunked_prefill_size, True)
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
