# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from typing import TypeVar, cast

from sglang.srt.utils.nvtx_utils import (
    NVTX_SCHEDULER_ENABLED,
    profile_range,
    scheduler_nvtx_method,
)

SCHEDULER_STAGE_OTHER = "other"
SCHEDULER_STAGE_RECV_REQUESTS = "recv_requests"
SCHEDULER_STAGE_PROCESS_REQUESTS = "process_input_requests"
SCHEDULER_STAGE_GET_NEXT_BATCH = "get_next_batch_to_run"
SCHEDULER_STAGE_PROCESS_QUEUE = "process_queue"
SCHEDULER_STAGE_RUN_BATCH = "run_batch"
SCHEDULER_STAGE_PROCESS_BATCH_RESULT = "process_batch_result"
# Nested in process_batch_result: the wait for the step's device-to-host copy.
# It separates "the device was still busy" from host-side result processing.
SCHEDULER_STAGE_RESULT_WAIT = "result_wait"
# The delayed sampler launch of the overlap loop (launch_batch_sample_if_needed).
SCHEDULER_STAGE_LAUNCH_SAMPLE = "launch_batch_sample"
SCHEDULER_STAGE_SANITY_CHECK_CACHE = "sanity_check_cache"
SCHEDULER_STAGE_IDLE = "idle"

SCHEDULER_STAGE_CATEGORIES = (
    SCHEDULER_STAGE_OTHER,
    SCHEDULER_STAGE_RECV_REQUESTS,
    SCHEDULER_STAGE_PROCESS_REQUESTS,
    SCHEDULER_STAGE_GET_NEXT_BATCH,
    SCHEDULER_STAGE_PROCESS_QUEUE,
    SCHEDULER_STAGE_RUN_BATCH,
    SCHEDULER_STAGE_PROCESS_BATCH_RESULT,
    SCHEDULER_STAGE_RESULT_WAIT,
    SCHEDULER_STAGE_LAUNCH_SAMPLE,
    SCHEDULER_STAGE_SANITY_CHECK_CACHE,
    SCHEDULER_STAGE_IDLE,
)
_SCHEDULER_STAGE_CATEGORY_SET = frozenset(SCHEDULER_STAGE_CATEGORIES)

FORWARD_OVERLAP_FULL = "full"
FORWARD_OVERLAP_PARTIAL = "partial"
FORWARD_OVERLAP_NONE = "none"
FORWARD_OVERLAP_CATEGORIES = (
    FORWARD_OVERLAP_FULL,
    FORWARD_OVERLAP_PARTIAL,
    FORWARD_OVERLAP_NONE,
)


@dataclass(slots=True)
class SchedulerStageMetricsRecorder:
    """Accumulate mutually exclusive scheduler wall time by stage.

    Nested stages temporarily replace their parent, and uncategorized time is
    assigned to ``other``. Summing all categories therefore recovers elapsed
    scheduler-loop wall time. Active torch profilers receive matching
    ``scheduler.<stage>`` ranges without requiring Python stacks.

    Forward overlap is sampled at each exclusive span's endpoints: ``full`` when
    both observe active forward, ``partial`` when only one does, ``none`` otherwise
    (including unavailable timing). ``full`` can span a GPU gap, and ``none`` can
    span an entire forward; these labels do not measure overlapped/exposed seconds.
    """

    enabled: bool
    query_forward_active: Callable[[], bool] | None = None
    _current_stage: str = SCHEDULER_STAGE_OTHER
    _trace_stage: str | None = None
    _last_wall_ns: int | None = None
    _last_forward_active: bool = False
    _wall_ns: dict[tuple[str, str], int] = field(
        default_factory=lambda: defaultdict(int)
    )
    # Entries into the idle stage (one per on_idle call) since the last take.
    _idle_entries: int = 0

    def start(self, wall_ns: int) -> None:
        if not self.enabled:
            return
        self._current_stage = SCHEDULER_STAGE_OTHER
        self._last_wall_ns = wall_ns
        self._last_forward_active = (
            self.query_forward_active() if self.query_forward_active else False
        )
        self._wall_ns.clear()

    def enter(self, stage: str) -> str | None:
        if (
            not self.enabled
            or self._last_wall_ns is None
            or self._current_stage == stage
        ):
            return None
        self._sample(time.monotonic_ns())
        if stage == SCHEDULER_STAGE_IDLE:
            self._idle_entries += 1
        previous_stage = self._current_stage
        self._current_stage = stage
        return previous_stage

    def take_idle_entries(self) -> int:
        """Idle-stage entries since the previous call, i.e. scheduler iterations
        that reached on_idle; resets the count."""
        entries, self._idle_entries = self._idle_entries, 0
        return entries

    def exit(self, previous_stage: str | None) -> None:
        if previous_stage is None:
            return
        self._sample(time.monotonic_ns())
        self._current_stage = previous_stage

    @contextmanager
    def record(self, stage: str) -> Iterator[None]:
        if stage not in _SCHEDULER_STAGE_CATEGORY_SET:
            raise ValueError(f"Unknown scheduler stage: {stage}")
        previous_stage = self.enter(stage)
        previous_trace_stage = self._trace_stage
        trace_stage_changed = previous_trace_stage != stage
        if trace_stage_changed:
            self._trace_stage = stage
        try:
            if trace_stage_changed:
                with profile_range(
                    f"scheduler.{stage}", nvtx_enabled=NVTX_SCHEDULER_ENABLED
                ):
                    yield
            else:
                yield
        finally:
            if trace_stage_changed:
                self._trace_stage = previous_trace_stage
            self.exit(previous_stage)

    def drain(self, wall_ns: int) -> dict[tuple[str, str], int]:
        if not self.enabled or self._last_wall_ns is None:
            return {}
        self._sample(wall_ns)
        wall_ns_by_stage = dict(self._wall_ns)
        self._wall_ns.clear()
        return wall_ns_by_stage

    def _sample(self, wall_ns: int) -> None:
        assert self._last_wall_ns is not None
        forward_active = (
            self.query_forward_active() if self.query_forward_active else False
        )
        if self._last_forward_active and forward_active:
            overlap = FORWARD_OVERLAP_FULL
        elif self._last_forward_active or forward_active:
            overlap = FORWARD_OVERLAP_PARTIAL
        else:
            overlap = FORWARD_OVERLAP_NONE
        # CRIU restore without a time namespace can move the monotonic clock
        # backwards. Drop that span so drained totals stay non-negative.
        if wall_ns >= self._last_wall_ns:
            self._wall_ns[self._current_stage, overlap] += wall_ns - self._last_wall_ns
        self._last_wall_ns = wall_ns
        self._last_forward_active = forward_active


def format_stage_wall_ns_per_iteration(
    wall_ns_by_stage: dict[str, int], iterations: int, idle_iterations: int = 0
) -> str:
    """One log fragment for a window of scheduler iterations.

    ``busy`` is the summed wall time of every stage except ``idle``, divided by
    the iterations that did not reach ``on_idle``; each stage that saw time
    follows as its mean per busy iteration, in the fixed category order. The
    ``idle`` stage is reported apart, as total ms and the number of idle
    iterations, so an idle gap inside the window does not inflate the means.
    """
    busy_iterations = iterations - idle_iterations
    idle_ns = wall_ns_by_stage.get(SCHEDULER_STAGE_IDLE, 0)
    idle_part = (
        f" | idle {idle_ns / 1e6:.1f} ms ({idle_iterations} iters)"
        if idle_ns > 0 or idle_iterations > 0
        else ""
    )
    if busy_iterations <= 0:
        return f"scheduler ms/iter: n/a (0 busy iters){idle_part}"
    ms_per_iter = 1e-6 / busy_iterations
    busy_stages = [
        stage
        for stage in SCHEDULER_STAGE_CATEGORIES
        if stage != SCHEDULER_STAGE_IDLE and wall_ns_by_stage.get(stage, 0) > 0
    ]
    busy_ms = sum(wall_ns_by_stage[stage] for stage in busy_stages) * ms_per_iter
    parts = [
        f"{stage} {wall_ns_by_stage[stage] * ms_per_iter:.3f}" for stage in busy_stages
    ]
    return (
        f"scheduler ms/iter: busy {busy_ms:.3f} ({busy_iterations} iters) | "
        + " ".join(parts)
        + idle_part
    )


_F = TypeVar("_F", bound=Callable)


def scheduler_stage_method(stage: str) -> Callable[[_F], _F]:
    if stage not in _SCHEDULER_STAGE_CATEGORY_SET:
        raise ValueError(f"Unknown scheduler stage: {stage}")
    trace_name = f"scheduler.{stage}"

    def decorator(func: _F) -> _F:
        profiled_func = scheduler_nvtx_method(trace_name)(func)

        @wraps(func)
        def wrapper(self, *args, **kwargs):
            recorder = self.scheduler_stage_metrics
            if recorder is None:
                return profiled_func(self, *args, **kwargs)

            previous_stage = recorder.enter(stage)
            previous_trace_stage = recorder._trace_stage
            trace_stage_changed = previous_trace_stage != stage
            if trace_stage_changed:
                recorder._trace_stage = stage
            try:
                return profiled_func(self, *args, **kwargs)
            finally:
                if trace_stage_changed:
                    recorder._trace_stage = previous_trace_stage
                recorder.exit(previous_stage)

        return cast(_F, wrapper)

    return decorator
