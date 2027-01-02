# SPDX-License-Identifier: Apache-2.0
"""Passive TP0-only single-host prefill CPU stage timing profiler.

Why: Quantify exclusive host-CPU time across every sub-stage inside
     ``Scheduler.get_next_batch_to_run`` (``_process_hicache_events``,
     ``SchedulePolicy.calc_priority``, ``SchedulePolicy.continuing_chunk_limit``,
     ``UnifiedRadixCache.load_back``, ``ready_to_load_host_cache``,
     ``ScheduleBatch.prepare_for_extend``, post-build lookahead, parked-decode
     checks, and defer-tick lookahead) so pre-prefill GAP 1 bubbles are
     attributed directly to their exact Python/tree_core callers without
     perturbing scheduling or hook registration order.
How: Registered last in ``sglang_tpu/hooks/__init__.py`` only when
     ``SGLANG_TPU_SINGLEHOST_PREFILL_TIMING_LOG=1``. Uses ``HookType.AFTER`` on
     ``Scheduler._should_defer_prefill`` and ``BEFORE``/``AFTER`` on
     ``Scheduler._process_hicache_events`` so no existing functional ``AROUND``
     hook is ever moved across a ``BEFORE``/``AFTER`` hook. Checks published
     ``RuntimeContext`` TP0/PP0 ranks, buckets prefills by
     ``batch.prefill_stats.log_host_hit_tokens``, keeps phase-local exclusive
     sub-stage timers, and resets interval sample lists after each periodic log
     for O(1) bounded memory.
Upstream PR or issue: none (TPU-only diagnostic profiler hook).
Remove when: upstream scheduler provides structured per-substage prefill CPU
     breakdown telemetry.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from sglang.srt.plugins.hook_registry import HookType

logger = logging.getLogger(__name__)

_LOG_EVERY_PREFILLS = 100
_LOG_INTERVAL_S = 30.0
_MAX_INTERVAL_SAMPLES = 2048


@dataclass
class _StepTimers:
    """Mutable per-step TP0 timing accumulator."""

    hicache_events_start_ns: int = 0
    hicache_events_ns: int = 0
    prefill_build_ns: int = 0
    prefill_raw_ns: int = 0
    in_prefill_raw: int = 0
    calc_priority_ns: int = 0
    chunk_sharer_ns: int = 0
    raw_load_back_ns: int = 0
    raw_ready_load_ns: int = 0
    prepare_extend_ns: int = 0
    lookahead_scan_ns: int = 0
    lookahead_scan_calls: int = 0
    was_chunked: bool = False
    waiting_q_len: int = 0
    defer_returned_true: bool = False


@dataclass
class _BucketAgg:
    """Bounded-memory interval + cumulative summary accumulator."""

    # Interval accumulators (reset after each summary log)
    count: int = 0
    chunked_count: int = 0
    sync_wait_count: int = 0
    q_len_sum: int = 0
    total_ms: list[float] = field(default_factory=list)
    hicache_ev_ms: float = 0.0
    prefill_build_ms: float = 0.0
    prefill_raw_ms: float = 0.0
    calc_prio_ms: float = 0.0
    chunk_sharer_ms: float = 0.0
    raw_load_back_ms: float = 0.0
    raw_ready_load_ms: float = 0.0
    prep_ext_ms: float = 0.0
    post_build_la_ms: float = 0.0
    run_batch_ms: float = 0.0
    run_batch_count: int = 0
    # Cumulative scalar totals (O(1) memory)
    cum_count: int = 0
    cum_total_ms: float = 0.0

    def add(
        self, step: _StepTimers, total_get_next_ns: int, *, has_sync_wait: bool = False
    ) -> None:
        tot_ms = total_get_next_ns / 1e6
        self.count += 1
        self.cum_count += 1
        self.cum_total_ms += tot_ms
        if step.was_chunked:
            self.chunked_count += 1
        if has_sync_wait:
            self.sync_wait_count += 1
        self.q_len_sum += step.waiting_q_len
        if len(self.total_ms) < _MAX_INTERVAL_SAMPLES:
            self.total_ms.append(tot_ms)
        self.hicache_ev_ms += step.hicache_events_ns / 1e6
        self.prefill_build_ms += step.prefill_build_ns / 1e6
        self.prefill_raw_ms += step.prefill_raw_ns / 1e6
        self.calc_prio_ms += step.calc_priority_ns / 1e6
        self.chunk_sharer_ms += step.chunk_sharer_ns / 1e6
        self.raw_load_back_ms += step.raw_load_back_ns / 1e6
        self.raw_ready_load_ms += step.raw_ready_load_ns / 1e6
        self.prep_ext_ms += step.prepare_extend_ns / 1e6
        self.post_build_la_ms += step.lookahead_scan_ns / 1e6

    def reset_interval(self) -> None:
        self.count = 0
        self.chunked_count = 0
        self.sync_wait_count = 0
        self.q_len_sum = 0
        self.total_ms.clear()
        self.hicache_ev_ms = 0.0
        self.prefill_build_ms = 0.0
        self.prefill_raw_ms = 0.0
        self.calc_prio_ms = 0.0
        self.chunk_sharer_ms = 0.0
        self.raw_load_back_ms = 0.0
        self.raw_ready_load_ms = 0.0
        self.prep_ext_ms = 0.0
        self.post_build_la_ms = 0.0
        self.run_batch_ms = 0.0
        self.run_batch_count = 0

    def format_line(self, tag: str) -> str:
        if self.count == 0:
            return f"singlehost_prefill_timing[{tag}]: n=0(cum={self.cum_count})"
        n = self.count
        s = sorted(self.total_ms)
        sn = len(s)
        p50 = s[(sn - 1) // 2] if sn else 0.0
        p90 = s[int(0.9 * (sn - 1))] if sn else 0.0
        mean_tot = sum(s) / sn if sn else 0.0
        cum_mean = self.cum_total_ms / self.cum_count if self.cum_count else 0.0
        other_raw = max(
            0.0,
            (
                self.prefill_raw_ms
                - self.calc_prio_ms
                - self.chunk_sharer_ms
                - self.raw_load_back_ms
                - self.raw_ready_load_ms
                - self.prep_ext_ms
            )
            / n,
        )
        run_mean = (
            self.run_batch_ms / self.run_batch_count if self.run_batch_count else 0.0
        )
        return (
            f"singlehost_prefill_timing[{tag}]: "
            f"n={n}(cum={self.cum_count} chunked={self.chunked_count} sync_wait={self.sync_wait_count}) "
            f"q_mean={self.q_len_sum / n:.1f} "
            f"get_next_ms(mean={mean_tot:.2f} p50={p50:.2f} p90={p90:.2f} cum_mean={cum_mean:.2f}) "
            f"hicache_ev={self.hicache_ev_ms / n:.2f} "
            f"pre_build={self.prefill_build_ms / n:.2f} "
            f"pre_raw={self.prefill_raw_ms / n:.2f}("
            f"prio={self.calc_prio_ms / n:.2f} "
            f"sharer={self.chunk_sharer_ms / n:.2f} "
            f"lb={self.raw_load_back_ms / n:.2f} "
            f"rdy={self.raw_ready_load_ms / n:.2f} "
            f"prep={self.prep_ext_ms / n:.2f} "
            f"oth={other_raw:.2f}) "
            f"la_scan={self.post_build_la_ms / n:.2f} "
            f"run_batch={run_mean:.2f}"
        )


@dataclass
class _ProfilerState:
    host0: _BucketAgg = field(default_factory=_BucketAgg)
    host_pos: _BucketAgg = field(default_factory=_BucketAgg)
    parked_decode: _BucketAgg = field(default_factory=_BucketAgg)
    defer_la_calls: int = 0
    defer_la_ms: float = 0.0
    defer_la_max_ms: float = 0.0
    prefills_since_log: int = 0
    last_log_t: float = field(default_factory=time.monotonic)
    last_extend_bucket: _BucketAgg | None = None

    def should_log(self, force: bool = False) -> bool:
        if self.host0.count == 0 and self.host_pos.count == 0:
            return False
        if force:
            return True
        return (
            self.prefills_since_log >= _LOG_EVERY_PREFILLS
            or (time.monotonic() - self.last_log_t) >= _LOG_INTERVAL_S
        )

    def maybe_log(self, force: bool = False) -> None:
        if not self.should_log(force=force):
            return
        self.prefills_since_log = 0
        self.last_log_t = time.monotonic()
        if self.host0.count > 0:
            logger.info("%s", self.host0.format_line("host==0"))
            self.host0.reset_interval()
        if self.host_pos.count > 0:
            logger.info("%s", self.host_pos.format_line("host>0"))
            self.host_pos.reset_interval()
        if self.parked_decode.count > 0:
            logger.info("%s", self.parked_decode.format_line("parked_decode"))
            self.parked_decode.reset_interval()
        if self.defer_la_calls > 0:
            logger.info(
                "singlehost_prefill_timing[defer_tick_la]: calls=%d mean=%.2fms max=%.2fms total=%.1fms",
                self.defer_la_calls,
                self.defer_la_ms / self.defer_la_calls,
                self.defer_la_max_ms,
                self.defer_la_ms,
            )
            self.defer_la_calls = 0
            self.defer_la_ms = 0.0
            self.defer_la_max_ms = 0.0


_ACTIVE_STEP: _StepTimers | None = None


def _is_tp0_scheduler(scheduler: Any) -> bool:
    """Return True strictly on TP0/PP0 using published RuntimeContext ranks."""
    try:
        from sglang.srt.runtime_context import get_parallel

        par = get_parallel()
        tp_rank = getattr(par, "tp_rank", None)
        pp_rank = getattr(par, "pp_rank", None)
        if tp_rank is not None or pp_rank is not None:
            return int(tp_rank or 0) == 0 and int(pp_rank or 0) == 0
    except Exception:  # noqa: BLE001 - uninitialized runtime context in unit tests
        pass
    tp_attr = getattr(scheduler, "tp_rank", None)
    pp_attr = getattr(scheduler, "pp_rank", None)
    if tp_attr is None and pp_attr is None:
        return False
    return int(tp_attr or 0) == 0 and int(pp_attr or 0) == 0


def _get_prof_state(scheduler: Any) -> _ProfilerState:
    st = getattr(scheduler, "_tpu_singlehost_prefill_prof_state", None)
    if not isinstance(st, _ProfilerState):
        st = _ProfilerState()
        scheduler._tpu_singlehost_prefill_prof_state = st
    return st


def _wrap_get_next_batch(
    original_fn: Callable[..., Any], self: Any, *args: Any, **kwargs: Any
) -> Any:
    global _ACTIVE_STEP
    if not _is_tp0_scheduler(self):
        return original_fn(self, *args, **kwargs)
    prof_state = _get_prof_state(self)
    # Flush if a previous extend never invoked run_batch (e.g. unit test).
    if prof_state.last_extend_bucket is not None:
        prof_state.last_extend_bucket = None
        prof_state.maybe_log()
    step = _StepTimers(
        was_chunked=getattr(self, "chunked_req", None) is not None,
        waiting_q_len=len(getattr(self, "waiting_queue", None) or ()),
    )
    prev_step = _ACTIVE_STEP
    _ACTIVE_STEP = step
    t0 = time.perf_counter_ns()
    try:
        plan = original_fn(self, *args, **kwargs)
    finally:
        dt_ns = time.perf_counter_ns() - t0
        _ACTIVE_STEP = prev_step

    batch = getattr(plan, "batch_to_run", None)
    fm = getattr(batch, "forward_mode", None)
    is_extend = bool(
        fm is not None and callable(getattr(fm, "is_extend", None)) and fm.is_extend()
    )
    if is_extend:
        prefill_stats = getattr(batch, "prefill_stats", None)
        log_host_tok = (
            int(getattr(prefill_stats, "log_host_hit_tokens", 0) or 0)
            if prefill_stats is not None
            else 0
        )
        consumer_idx = getattr(batch, "hicache_consumer_index", None)
        has_sync_wait = consumer_idx is not None and int(consumer_idx) >= 0
        has_host = log_host_tok > 0 or (prefill_stats is None and has_sync_wait)
        bucket = prof_state.host_pos if has_host else prof_state.host0
        bucket.add(step, dt_ns, has_sync_wait=has_sync_wait)
        prof_state.last_extend_bucket = bucket
        prof_state.prefills_since_log += 1
    else:
        prof_state.last_extend_bucket = None
        p90_state = getattr(self, "_tpu_singlehost_p90_state", None)
        if getattr(p90_state, "parked_prefill_this_step", False):
            prof_state.parked_decode.add(step, dt_ns)
        if step.defer_returned_true and step.lookahead_scan_calls > 0:
            ms = step.lookahead_scan_ns / 1e6
            prof_state.defer_la_calls += step.lookahead_scan_calls
            prof_state.defer_la_ms += ms
            if ms > prof_state.defer_la_max_ms:
                prof_state.defer_la_max_ms = ms
    return plan


def _wrap_run_batch(
    original_fn: Callable[..., Any], self: Any, batch: Any, *args: Any, **kwargs: Any
) -> Any:
    if not _is_tp0_scheduler(self):
        return original_fn(self, batch, *args, **kwargs)
    prof_state = getattr(self, "_tpu_singlehost_prefill_prof_state", None)
    bucket = (
        prof_state.last_extend_bucket
        if isinstance(prof_state, _ProfilerState)
        else None
    )
    if bucket is None:
        return original_fn(self, batch, *args, **kwargs)
    t0 = time.perf_counter_ns()
    try:
        return original_fn(self, batch, *args, **kwargs)
    finally:
        bucket.run_batch_ms += (time.perf_counter_ns() - t0) / 1e6
        bucket.run_batch_count += 1
        prof_state.last_extend_bucket = None
        prof_state.maybe_log()


def _before_hicache_events(self: Any, *args: Any, **kwargs: Any) -> None:
    del self, args, kwargs
    step = _ACTIVE_STEP
    if step is not None:
        step.hicache_events_start_ns = time.perf_counter_ns()


def _after_hicache_events(result: Any, self: Any, *args: Any, **kwargs: Any) -> None:
    del result, self, args, kwargs
    step = _ACTIVE_STEP
    if step is not None and step.hicache_events_start_ns > 0:
        step.hicache_events_ns += time.perf_counter_ns() - step.hicache_events_start_ns
        step.hicache_events_start_ns = 0


def _observe_should_defer(result: Any, self: Any, *args: Any, **kwargs: Any) -> None:
    del self, args, kwargs
    step = _ACTIVE_STEP
    if step is not None and result:
        step.defer_returned_true = True


def _wrap_prefill_raw(
    original_fn: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    step = _ACTIVE_STEP
    if step is None:
        return original_fn(*args, **kwargs)
    step.in_prefill_raw += 1
    t0 = time.perf_counter_ns()
    try:
        return original_fn(*args, **kwargs)
    finally:
        step.prefill_raw_ns += time.perf_counter_ns() - t0
        step.in_prefill_raw -= 1


def _make_substage_wrapper(
    attr_name: str,
    count_attr: str | None = None,
    *,
    only_in_prefill_raw: bool = False,
) -> Callable[..., Any]:
    def _wrapper(original_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        step = _ACTIVE_STEP
        if step is None or (only_in_prefill_raw and step.in_prefill_raw <= 0):
            return original_fn(*args, **kwargs)
        t0 = time.perf_counter_ns()
        try:
            return original_fn(*args, **kwargs)
        finally:
            setattr(
                step,
                attr_name,
                getattr(step, attr_name) + (time.perf_counter_ns() - t0),
            )
            if count_attr is not None:
                setattr(step, count_attr, getattr(step, count_attr) + 1)

    _wrapper.__name__ = f"singlehost_prefill_prof_{attr_name}"
    return _wrapper


def hook_specs() -> list[tuple[str, Callable[..., Any], HookType]]:
    """Return HookRegistry specs for the passive TP0 prefill timing profiler."""
    return [
        (
            "sglang.srt.managers.scheduler.Scheduler.get_next_batch_to_run",
            _wrap_get_next_batch,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.run_batch",
            _wrap_run_batch,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._process_hicache_events",
            _before_hicache_events,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._process_hicache_events",
            _after_hicache_events,
            HookType.AFTER,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._should_defer_prefill",
            _observe_should_defer,
            HookType.AFTER,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.get_new_batch_prefill",
            _make_substage_wrapper("prefill_build_ns"),
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._get_new_batch_prefill_raw",
            _wrap_prefill_raw,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.schedule_policy.SchedulePolicy.calc_priority",
            _make_substage_wrapper("calc_priority_ns", only_in_prefill_raw=True),
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.schedule_policy.SchedulePolicy.continuing_chunk_limit",
            _make_substage_wrapper("chunk_sharer_ns", only_in_prefill_raw=True),
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.load_back",
            _make_substage_wrapper("raw_load_back_ns", only_in_prefill_raw=True),
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.ready_to_load_host_cache",
            _make_substage_wrapper("raw_ready_load_ns", only_in_prefill_raw=True),
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.schedule_batch.ScheduleBatch.prepare_for_extend",
            _make_substage_wrapper("prepare_extend_ns", only_in_prefill_raw=True),
            HookType.AROUND,
        ),
        (
            "sglang_tpu.hooks.hicache_lookahead_load_back._maybe_start_lookahead_load_back",
            _make_substage_wrapper("lookahead_scan_ns", "lookahead_scan_calls"),
            HookType.AROUND,
        ),
    ]
