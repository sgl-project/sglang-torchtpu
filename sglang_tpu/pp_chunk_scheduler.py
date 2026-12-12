# SPDX-License-Identifier: Apache-2.0
"""Prefill admission using a profiled TPU pipeline step budget."""

from __future__ import annotations

import functools
import logging
import math
import os
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterable, Optional

import torch

from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import (
    WAITING_QUEUE_PREFIX_MATCH_MAX,
    AddReqResult,
    PrefillAdder,
    matched_prefix_len,
)
from sglang.srt.managers.scheduler_components.backend_extension import (
    SchedulerExtension,
)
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

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)


def pending_step_limit(scheduler: Scheduler) -> int:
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
    cost = scheduler._tpu_pp_chunk_cost
    pp_size, top = get_parallel().pp_size, cost.buckets[-1]
    # A full step holds at most the admission cap; a compile bucket above it only pads.
    full_step = min(top, scheduler.chunked_prefill_size)
    requests = list(scheduler.waiting_queue)
    if scheduler.chunked_req is not None:
        requests.append(scheduler.chunked_req)
    cached_prefix = scheduler._tpu_pp_cached_prefix
    waiting = {req.rid for req in scheduler.waiting_queue}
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
            cached = matched_prefix_len(scheduler.tree_cache, req)
            cached_prefix[req.rid] = cached
        pending += max(len(req.origin_input_ids) + len(req.output_ids) - cached, 0)
        if pending >= pp_size * full_step:
            # The limit saturates at a full step; the rest need no match.
            break
    # A micro-batch slot holds its batch until the result is processed, when
    # the same batch is recorded as the slot's last batch.
    for batch, done in zip(scheduler.mbs, scheduler.last_mbs):
        if batch is not None and batch is not done:
            pending += _prefill_tokens(batch)
    if pending >= pp_size * full_step:
        return top
    granule = cost.granularity
    granules = math.ceil(pending / (pp_size * scheduler._tpu_pp_chunk_spread * granule))
    return min(top, max(granule, granules * granule))


def inflight_max_step_ms(scheduler: Scheduler) -> float:
    """The slowest modeled prefill step among the micro-batches launched into
    the pipeline whose results have not come back (the in-flight set of
    ``pending_step_limit``); 0 with none in flight."""
    cost = scheduler._tpu_pp_chunk_cost
    worst = 0.0
    for batch, done in zip(scheduler.mbs, scheduler.last_mbs):
        if batch is None or batch is done or not batch.forward_mode.is_extend():
            continue
        worst = max(worst, modeled_ms(cost, step_shape(batch)))
    return worst


# Step shape: (tokens, sum of tokens x prefix, sum of tokens squared), the
# inputs of StepCostModel.step_ms.
StepShape = tuple[int, float, float]
IDLE_STEP: StepShape = (0, 0.0, 0.0)
# The modes a prefill admission batch carries (prepare_for_extend, mix_with_running).
_PREFILL_MODES = (ForwardMode.EXTEND, ForwardMode.MIXED, ForwardMode.DLLM_EXTEND)


def step_shape(batch: ScheduleBatch) -> StepShape:
    """The shape of a batch's forward from its own lengths. A mixed batch
    carries each decode row as one token at prefix seq_len - 1, as the adder
    reserves it."""
    pairs = sum(e * p for e, p in zip(batch.extend_lens, batch.prefix_lens))
    squares = sum(e * e for e in batch.extend_lens)
    return sum(batch.extend_lens), float(pairs), float(squares)


def launch_shape(batch: Optional[ScheduleBatch]) -> StepShape:
    """The shape a launch adds to the lap: a prefill batch's step, or idle for
    a pass that launches nothing or another kind of batch."""
    if batch is None or batch.forward_mode not in _PREFILL_MODES:
        return IDLE_STEP
    return step_shape(batch)


def modeled_ms(cost: StepCostModel, shape: StepShape) -> float:
    """Modeled ms of a step shape at its compile bucket; 0 for an empty step."""
    tokens, pairs, squares = shape
    if tokens <= 0:
        return 0.0
    bucket = next((b for b in cost.buckets if b >= tokens), cost.buckets[-1])
    return cost.step_ms(bucket, pairs, squares)


class TpuPipelineLapExtension(SchedulerExtension):
    """The TPU scheduler extension: keeps the shapes of the pipeline's last
    pp_loop_size - 1 launches, the lap of TpuPipelinePrefillAdder.

    Every stage writes the same batch into the same slot at the same pass, so
    every stage holds the same record."""

    launch_record: deque[StepShape] = deque(maxlen=0)

    def on_pp_slots_reset(self, *, loop_size: int) -> None:
        size = loop_size - 1
        self.launch_record = deque([IDLE_STEP] * size, maxlen=size)

    def on_pp_launch(self, *, mb_id: int, batch: Optional[ScheduleBatch]) -> None:
        self.launch_record.append(launch_shape(batch))


@functools.cache
def _warn_no_launch_record(extension_name: str) -> None:
    logger.warning(
        "The TPU pipeline lap fill is off: the scheduler extension %s keeps no "
        "launch record (TpuPipelineLapExtension).",
        extension_name,
    )


def planner_kwargs(scheduler: Scheduler) -> dict[str, Any]:
    """The TPU pipeline adder's planner inputs for this pass: the cost model,
    the step limit, the slowest step in flight and the lap of earlier launches."""
    extension = scheduler.scheduler_extension
    if isinstance(extension, TpuPipelineLapExtension):
        record = extension.launch_record
    else:
        _warn_no_launch_record(type(extension).__name__)
        record = ()
    lap_tokens, lap_ms = lap_totals(record, scheduler._tpu_pp_chunk_cost)
    return {
        "cost": scheduler._tpu_pp_chunk_cost,
        "step_limit": pending_step_limit(scheduler),
        "inflight_ms": inflight_max_step_ms(scheduler),
        "lap_tokens": lap_tokens,
        "lap_ms": lap_ms,
    }


def lap_totals(record: Iterable[StepShape], cost: StepCostModel) -> tuple[int, float]:
    """Tokens and slowest modeled step time of the recorded launches."""
    tokens, worst = 0, 0.0
    for shape in record:
        tokens += shape[0]
        worst = max(worst, modeled_ms(cost, shape))
    return tokens, worst


def _prefill_tokens(batch: ScheduleBatch) -> int:
    """Prefill tokens of a launched batch. A decode batch keeps the token
    count of the prefill it was built from, and a mixed batch counts one
    token per decode row."""
    if not batch.forward_mode.is_extend():
        return 0
    return (batch.extend_num_tokens or 0) - len(batch.decoding_reqs or ())


class TpuPipelinePrefillAdder(PrefillAdder):
    """Apply time and attention limits alongside the allocator's KV budgets."""

    # The slowest modeled step in flight; a chunk may grow up to it (StepCostModel.fill).
    inflight_ms: float = 0.0
    # Tokens the fill added to this step's chunks.
    filled: int = 0
    # Prefill tokens and slowest modeled time of the lap's other launches (StepCostModel.lap_fill).
    lap_tokens: int = 0
    lap_ms: float = 0.0

    def __init__(
        self,
        *args: Any,
        cost: StepCostModel,
        step_limit: int,
        inflight_ms: float = 0.0,
        lap_tokens: int = 0,
        lap_ms: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.cost = cost
        self.step_limit = step_limit
        self.inflight_ms = inflight_ms
        self.lap_tokens = lap_tokens
        self.lap_ms = lap_ms
        self.filled = 0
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
        self,
        req: Req,
        *,
        include_pending_host_load: bool = True,
        continuation_limit: Optional[int] = None,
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
        planned = cap
        cap = self.cost.fill(
            prefix,
            remaining,
            self.step_tokens,
            self.step_pairs,
            self.step_squares,
            cap,
            self.inflight_ms,
            self.step_limit,
            self.step_schedule,
        )
        cap = self.cost.lap_fill(
            prefix,
            remaining,
            self.step_tokens,
            self.step_pairs,
            self.step_squares,
            cap,
            self.inflight_ms,
            self.lap_tokens,
            self.lap_ms,
            self._lap_step_limit(original, continuation_limit),
            self.step_schedule,
        )
        grown = cap - planned
        if (
            grown
            and cap < min(remaining, self.cost.granularity)
            and not self.can_run_list
        ):
            # The fills never replace the minimum-progress granule below with less.
            cap, grown = planned, 0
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
                self.filled += max(min(grown, req.extend_len - planned), 0)

    def _lap_step_limit(self, budget: int, continuation_limit: Optional[int]) -> int:
        """The step limit for lap growth: also within this request's page-aligned
        chunk budget, a continuation's cap for waiting requests and the KV
        headroom. Admission clamps the chunk to these afterwards, and a clamped
        lap growth can be slower per token than the fill's choice. Budgets that
        size a chunk only in their own admission checks (per-request
        reservations, window pools, shard alignment) still clamp after this.
        Every stage grows the same chunk only because admission sees equal pools
        and identical allocations on every stage, the invariant it already
        relies on to admit the same requests."""
        room = max(budget, 0) // self.page_size * self.page_size
        if continuation_limit is not None:
            room = min(room, continuation_limit)
        room = self.memory_budget.available_chunk_tokens(room) or 0
        return min(self.step_limit, self.step_tokens + room)

    def log_step(self, batch: ScheduleBatch) -> None:
        """One line per launched prefill step on the first rank, priced from the
        batch as the lap records it: INFO when a fill grew a chunk, DEBUG
        otherwise. A grown step is at or below the in-flight maximum, or past it
        only where that raised (lap tokens + tokens) / max(lap max, modeled)
        when decided; a later admission in the step can still add to it."""
        if get_parallel().pp_rank != 0 or get_parallel().tp_rank != 0:
            return
        shape = launch_shape(batch)
        tokens, modeled = shape[0], modeled_ms(self.cost, shape)
        if tokens <= 0:
            return
        logger.log(
            logging.INFO if self.filled else logging.DEBUG,
            "TPU pipeline step: %d tokens, modeled %.2f ms, target %.2f ms, "
            "in-flight max %.2f ms, filled %d tokens, lap %d tokens, lap max %.2f ms",
            tokens,
            modeled,
            self.cost.target_ms,
            self.inflight_ms,
            self.filled,
            self.lap_tokens,
            self.lap_ms,
        )

    def add_chunked_req(self, req: Req) -> Optional[Req]:
        with self._request_budget(
            req,
            include_pending_host_load=False,
            continuation_limit=self.chunked_req_limit,
        ) as cap:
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


def profile_and_install_cost_model(scheduler: Scheduler) -> None:
    """Profile every stage after compilation and share the slowest cost curve."""
    runner = scheduler.tp_worker.model_runner
    if not pipeline_prefill_is_chunked():
        return
    # Both gathers run on every rank. The target is checked only with dynamic
    # chunks on, and before the slack, which a fixed target ignores.
    target_views = _target_views(world_group=scheduler.world_group)
    agreed = _agreed_chunk_env(scheduler.world_group, target_views)
    if agreed is None:
        return
    if not get_exec().graph.enable_torch_compile:
        raise ValueError("TPU pipeline dynamic chunks require --enable-torch-compile.")
    slack, spread, target_ms = agreed
    policy = runner.compile_policy
    granularity = chunk_granularity(
        scheduler.page_size, scheduler.chunked_prefill_size, True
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
    reports = [None] * scheduler.world_group.world_size
    torch.distributed.all_gather_object(
        reports,
        (get_parallel().pp_rank, samples, schedule),
        group=scheduler.world_group.cpu_group,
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
    scheduler._tpu_pp_chunk_cost = cost
    scheduler._tpu_pp_chunk_spread = spread
    # Cached prefix tokens of each waiting request, matched once.
    scheduler._tpu_pp_cached_prefix = {}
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
