# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the disaggregated Decode admission/prealloc pacing hooks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang.srt.plugins.hook_registry import HookType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.hooks.decode_admission_pacing import (
    _BudgetedMetadataAllocator,
    hook_specs,
    make_prealloc_inflight_cap,
    make_prebuilt_admit_pacer,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeAllocator:
    def __init__(self, avail: int) -> None:
        self._avail = avail
        self.allocated: list[int] = []
        self.freed: list[int] = []

    def available_size(self) -> int:
        return self._avail

    def alloc(self) -> int | None:
        if self._avail <= 0:
            return None
        self._avail -= 1
        idx = len(self.allocated)
        self.allocated.append(idx)
        return idx

    def free(self, idx: int) -> None:
        self.freed.append(idx)


def test_hook_specs_disabled_by_default():
    assert hook_specs(max_admit_per_step=0, max_inflight_prealloc=0) == []


def test_hook_specs_registers_only_enabled_knobs():
    admit_only = hook_specs(max_admit_per_step=2, max_inflight_prealloc=0)
    assert len(admit_only) == 1
    assert admit_only[0][0].endswith("._get_new_prebuilt_batch")
    assert admit_only[0][2] is HookType.AROUND

    both = hook_specs(max_admit_per_step=1, max_inflight_prealloc=16)
    assert len(both) == 2
    assert {t.rsplit(".", 1)[-1] for t, _, _ in both} == {
        "_get_new_prebuilt_batch",
        "move_preallocated",
    }


def test_prebuilt_admit_pacer_clamps_and_restores_max_running():
    observed_max = []

    def orig(sched, running_batch, *, health_check_only=False):
        observed_max.append(sched.max_running_requests)
        return "batch"

    sched = SimpleNamespace(max_running_requests=12)
    running = SimpleNamespace(
        reqs=[SimpleNamespace(rid="r1"), SimpleNamespace(rid="r2")],
        batch_size=lambda: 2,
    )
    wrapper = make_prebuilt_admit_pacer(1)

    assert wrapper(orig, sched, running) == "batch"
    assert observed_max == [3]
    assert sched.max_running_requests == 12

    # Never exceeds original max_running_requests.
    running_full = SimpleNamespace(
        reqs=[SimpleNamespace(rid=f"r{i}") for i in range(12)],
        batch_size=lambda: 12,
    )
    assert wrapper(orig, sched, running_full) == "batch"
    assert observed_max == [3, 12]
    assert sched.max_running_requests == 12

    # Health check calls are never clamped.
    assert wrapper(orig, sched, running, health_check_only=True) == "batch"
    assert observed_max == [3, 12, 12]


def test_prebuilt_admit_pacer_restores_on_exception():
    def failing(sched, running_batch, *, health_check_only=False):
        assert sched.max_running_requests == 4
        raise RuntimeError("boom")

    sched = SimpleNamespace(max_running_requests=12)
    running = SimpleNamespace(
        reqs=[SimpleNamespace(rid="r1"), SimpleNamespace(rid="r2")],
        batch_size=lambda: 2,
    )
    wrapper = make_prebuilt_admit_pacer(2)

    with pytest.raises(RuntimeError, match="boom"):
        wrapper(failing, sched, running)
    assert sched.max_running_requests == 12


@pytest.mark.parametrize(
    ("dst_len", "waiting_len", "limit", "queued", "expected_allocs"),
    [
        (10, 4, 16, 5, 2),
        (14, 2, 16, 5, 0),
        (18, 0, 16, 5, 0),
        (0, 0, 4, 2, 2),
    ],
)
def test_prealloc_inflight_cap_budgets_and_restores_allocator(
    dst_len: int,
    waiting_len: int,
    limit: int,
    queued: int,
    expected_allocs: int,
):
    orig_alloc = _FakeAllocator(avail=100)
    queue = SimpleNamespace(
        scheduler=SimpleNamespace(waiting_queue=[None] * waiting_len),
        req_to_metadata_buffer_idx_allocator=orig_alloc,
    )
    dst = [None] * dst_len

    def orig_move(self, target_dst, pp_good_rids=None, pp_bad_rids=None):
        admitted = []
        for i in range(queued):
            if self.req_to_metadata_buffer_idx_allocator.available_size() <= 0:
                break
            idx = self.req_to_metadata_buffer_idx_allocator.alloc()
            admitted.append((i, idx))
        # Delegates non-overridden methods cleanly.
        self.req_to_metadata_buffer_idx_allocator.free(99)
        return admitted, []

    wrapper = make_prealloc_inflight_cap(limit)
    admitted, failed = wrapper(orig_move, queue, dst)

    assert len(admitted) == expected_allocs
    assert failed == []
    assert orig_alloc.freed == [99]
    assert queue.req_to_metadata_buffer_idx_allocator is orig_alloc


def test_budgeted_allocator_respects_underlying_shortfall():
    orig = _FakeAllocator(avail=1)
    proxy = _BudgetedMetadataAllocator(orig, budget=5)
    assert proxy.available_size() == 1
    assert proxy.alloc() == 0
    assert proxy.available_size() == 0
