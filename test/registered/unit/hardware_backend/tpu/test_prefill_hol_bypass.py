# SPDX-License-Identifier: Apache-2.0
"""Unit tests for deterministic P0 prefill waiting_queue HOL admission bypass."""

from __future__ import annotations

from array import array
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchResult
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import slot_of, tree_slots_of
from sglang_tpu.hooks import _collect_runtime_hooks
from sglang_tpu.hooks.prefill_hol_bypass import (
    _ATTR_BYPASSED_TOKENS,
    _ATTR_LAST_PROMOTED_RID,
    _ATTR_SKIP_COUNT,
    _HolBypassTelemetry,
    _match_req_prefix,
    _req_token_ids,
    apply_prefill_hol_bypass,
    calc_priority_with_hol_bypass,
)
from sglang_tpu.pp_chunk_scheduler import TpuPipelinePrefillAdder

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeReq:
    def __init__(
        self,
        rid: str,
        input_len: int,
        *,
        max_new_tokens: int = 1,
        priority: int = 0,
        device_hit: int = 0,
        host_hit: int = 0,
    ) -> None:
        self.rid = rid
        self.origin_input_ids = list(range(input_len))
        self.output_ids: list[int] = []
        self.sampling_params = SimpleNamespace(max_new_tokens=max_new_tokens)
        self.priority = priority
        self.extra_key = None
        self.cache_salt = None
        self.lora_id = None
        self.kv = SimpleNamespace(req_pool_idx=None)
        self._test_device_hit = device_hit
        self._test_host_hit = host_hit

    def _compute_max_prefix_len(self, total_len: int) -> int:
        return max(total_len - 1, 0)


class _FakeAllocator:
    pools_share_memory = False

    def __init__(self, available: int, *, page_size: int = 256) -> None:
        self._available = available
        self.page_size = page_size

    def available_size(self) -> int:
        return self._available

    def request_slot_reserve(
        self, *, has_req_pool_slot: bool, prefill_tokens: int
    ) -> int:
        return 0

    def create_prefill_budget(self, tree_cache, *, num_mixed_decode_tokens=0):
        return PrefillBudget(
            self, tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
        )


class _FakeTreeCache:
    disable = False

    def __init__(
        self,
        allocator: Any,
        *,
        evictable: int = 0,
        match_by_len: dict[int, tuple[int, int]] | None = None,
    ) -> None:
        self.token_to_kv_pool_allocator = allocator
        self._evictable = evictable
        self._match_by_len = match_by_len or {}
        self.locked_nodes: list[object] = []
        self.unlocked_tokens: list[object] = []
        self._pinned_tokens = 0

    def supports_mamba(self) -> bool:
        return False

    def window_reprefill_tail_tokens(self, req: Any) -> int:
        return 0

    def evictable_size(self) -> int:
        return max(0, self._evictable - self._pinned_tokens)

    def lock(self, node: Any) -> Any:
        self.locked_nodes.append(node)
        self._pinned_tokens += int(getattr(node, "pinned_tokens", 0))
        return node

    def unlock(self, token: Any) -> None:
        self.unlocked_tokens.append(token)
        self._pinned_tokens -= int(getattr(token, "pinned_tokens", 0))

    def match_prefix(self, params: Any) -> MatchResult:
        token_ids = params.key.token_ids
        dev_hit, host_hit = self._match_by_len.get(len(token_ids), (0, 0))
        node = SimpleNamespace(pinned_tokens=dev_hit) if dev_hit > 0 else None
        return MatchResult(
            device_prefix_len=dev_hit,
            last_device_node=node,
            last_host_node=node,
            best_match_node=node,
            host_hit_length=host_hit,
        )


class _StageAgreedAllocator:
    """Simulates a PP stage with a different local HBM count but a shared
    stage-agreed ``admits`` decision (mirroring ``ChainAllocator`` under
    ``STAGE_CAPACITY_AGREEMENT``)."""

    pools_share_memory = True

    def __init__(
        self,
        *,
        local_free_tokens: int,
        agreed_budget_tokens: int,
        page_size: int = 256,
    ) -> None:
        self.local_free_tokens = local_free_tokens
        self.agreed_budget_tokens = agreed_budget_tokens
        self.page_size = page_size

    def request_slot_reserve(
        self, *, has_req_pool_slot: bool, prefill_tokens: int
    ) -> int:
        return 0

    def available_size(self) -> int:
        raise AssertionError(
            "HOL bypass must never read rank-local available_size() on shared memory"
        )

    def window_pool_names(self) -> tuple[str, ...]:
        return ()

    def create_prefill_budget(self, tree_cache, *, num_mixed_decode_tokens=0):
        return _StageAgreedBudget(self, tree_cache)


class _StageAgreedBudget:
    has_state_slots = False
    page_size = 256

    def __init__(self, allocator: _StageAgreedAllocator, tree_cache: Any) -> None:
        self.allocator = allocator
        self.tree_cache = tree_cache
        self.page_size = allocator.page_size
        self.total_offset = 0

    def request_rows(self, req: Any) -> int:
        return 0

    def check_prefill(
        self, *, total_tokens: int, **kwargs: Any
    ) -> tuple[bool, int | None]:
        # Intentionally ignores allocator.local_free_tokens; uses only the
        # stage-agreed budget + stage-identical tree_cache.evictable_size().
        effective = (
            self.allocator.agreed_budget_tokens
            + self.tree_cache.evictable_size()
            - self.total_offset
        )
        return (total_tokens < effective, kwargs.get("chunk_limit"))


def _make_policy(
    tree_cache: Any, *, enable_priority_scheduling: bool = False
) -> SimpleNamespace:
    return SimpleNamespace(
        tree_cache=tree_cache,
        enable_priority_scheduling=enable_priority_scheduling,
        _bounded_active=False,
    )


# ---------------------------------------------------------------------------
# 1. Basic gating, head-fits no-op, and promotion behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("available", "max_skips", "head_ratio", "expected_first", "expected_skips"),
    [
        # Disabled when max_skips == 0.
        (100_000, 0, 0.25, "head_738k", 0),
        # Head fits -> no-op, zero skips charged.
        (900_000, 4, 0.25, "head_738k", 0),
        # Head blocked (738k > 100k), warm_4k fits and 4k <= 0.25 * 738k -> promoted.
        (100_000, 4, 0.25, "warm_4k", 1),
        # Ratio cap rejects warm_4k when ratio is ultra-tight (0.001 * 738k = 738 < 4k).
        (100_000, 4, 0.001, "head_738k", 0),
    ],
)
def test_hol_bypass_basic_decisions(
    available, max_skips, head_ratio, expected_first, expected_skips
):
    head = _FakeReq("head_738k", 738_000)
    warm = _FakeReq("warm_4k", 504_000)
    alloc = _FakeAllocator(available)
    cache = _FakeTreeCache(alloc, match_by_len={504_000: (500_000, 0)})
    policy = _make_policy(cache)
    stats = _HolBypassTelemetry()

    out = apply_prefill_hol_bypass(
        policy,
        [head, warm],
        max_skips=max_skips,
        head_ratio=head_ratio,
        scan_limit=16,
        chunk_limit=16_384,
        telemetry=stats,
    )
    assert out[0].rid == expected_first
    assert getattr(head, _ATTR_SKIP_COUNT, 0) == expected_skips
    assert len(cache.locked_nodes) == len(cache.unlocked_tokens)


# ---------------------------------------------------------------------------
# 2. Starvation protection (max_skips) and cumulative anti-thrashing cap
# ---------------------------------------------------------------------------


def test_hol_bypass_enforces_max_skips_and_cumulative_ratio_cap():
    head = _FakeReq("head_738k", 738_000)
    # Four small 4k warm requests + one heavy 400k host-hit request.
    heavy_host = _FakeReq("host_400k", 410_000)
    smalls = [_FakeReq(f"small_{i}", 4_000 + i) for i in range(5)]

    alloc = _FakeAllocator(500_000)
    cache = _FakeTreeCache(
        alloc,
        match_by_len={
            410_000: (0, 400_000),  # fits 500k budget, but 410k > 0.25 * 738k
        },
    )
    policy = _make_policy(cache)
    stats = _HolBypassTelemetry()
    queue = [head, heavy_host, *smalls]

    promoted: list[str] = []
    for _ in range(5):
        queue = apply_prefill_hol_bypass(
            policy,
            queue,
            max_skips=3,
            head_ratio=0.25,
            scan_limit=16,
            chunk_limit=16_384,
            telemetry=stats,
        )
        if queue[0] is head:
            break
        promoted.append(queue.pop(0).rid)

    # heavy_host was rejected by the 0.25 ratio cap; exactly max_skips=3 smalls bypassed.
    assert promoted == ["small_0", "small_1", "small_2"]
    assert getattr(head, _ATTR_SKIP_COUNT) == 3
    assert stats.skip_cap_hits == 1
    assert queue[0] is head


def test_hol_bypass_does_not_double_charge_unadmitted_promoted_candidate():
    head = _FakeReq("head_738k", 738_000)
    small = _FakeReq("small_4k", 4_000)
    other = _FakeReq("small_5k", 5_000)

    alloc = _FakeAllocator(100_000)
    cache = _FakeTreeCache(alloc)
    policy = _make_policy(cache)
    stats = _HolBypassTelemetry()

    # Tick 1: promotes small_4k ahead of head.
    out1 = apply_prefill_hol_bypass(
        policy,
        [head, small, other],
        max_skips=4,
        head_ratio=0.25,
        scan_limit=16,
        chunk_limit=16_384,
        telemetry=stats,
    )
    assert [r.rid for r in out1] == ["small_4k", "head_738k", "small_5k"]
    assert getattr(head, _ATTR_SKIP_COUNT) == 1
    assert getattr(head, _ATTR_LAST_PROMOTED_RID) == "small_4k"

    # Tick 2: suppose small_4k was NOT admitted on tick 1 and LPM re-placed
    # head first; hook must keep small_4k first WITHOUT double-charging head.
    out2 = apply_prefill_hol_bypass(
        policy,
        [head, small, other],
        max_skips=4,
        head_ratio=0.25,
        scan_limit=16,
        chunk_limit=16_384,
        telemetry=stats,
    )
    assert [r.rid for r in out2] == ["small_4k", "head_738k", "small_5k"]
    assert getattr(head, _ATTR_SKIP_COUNT) == 1
    assert stats.reused_pending_promotions == 1


# ---------------------------------------------------------------------------
# 3. Priority preservation and prefix-node lock/unlock safety
# ---------------------------------------------------------------------------


def test_hol_bypass_respects_priority_and_pins_resident_prefix():
    # Priority scheduling enabled: low-priority req must not bypass high-priority head.
    head = _FakeReq("head_hi", 738_000, priority=1)
    low = _FakeReq("small_lo", 4_000, priority=5)
    same = _FakeReq("small_hi", 5_000, priority=1)

    alloc = _FakeAllocator(50_000)
    # Candidate small_hi has a 40k resident device prefix in evictable cache;
    # pinning it reduces evictable from 45k -> 5k, leaving 50k + 5k = 55k > 5k.
    cache = _FakeTreeCache(alloc, evictable=45_000, match_by_len={5_000: (4_000, 0)})
    policy = _make_policy(cache, enable_priority_scheduling=True)

    out = apply_prefill_hol_bypass(
        policy,
        [head, low, same],
        max_skips=4,
        head_ratio=0.25,
        scan_limit=16,
        chunk_limit=16_384,
    )
    assert [r.rid for r in out] == ["small_hi", "head_hi", "small_lo"]
    assert len(cache.locked_nodes) == len(cache.unlocked_tokens) == 1
    assert cache._pinned_tokens == 0


# ---------------------------------------------------------------------------
# 4. Multi-stage PP determinism under differing local HBM free counts
# ---------------------------------------------------------------------------


def test_hol_bypass_identical_across_pp_stages_with_stage_agreed_budget(monkeypatch):
    """All 8 PP stages must choose the exact same queue order and skip counters
    even when each stage has different local HBM geometry/free pages."""
    from sglang.srt.mem_cache import capacity as cap_mod

    monkeypatch.setattr(
        cap_mod._SharedMemory,
        "create_prefill_budget",
        lambda self, allocator, tree_cache, num_mixed_decode_tokens: (
            allocator.create_prefill_budget(
                tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
            )
        ),
    )

    stage_results: list[tuple[list[str], int, int]] = []
    for pp_rank in range(8):
        head = _FakeReq("cold_738k", 738_000)
        mid = _FakeReq("cold_300k", 300_000)
        warm = _FakeReq("warm_8k", 508_000)
        # Deliberately vary local_free_tokens dramatically across PP0..PP7
        # while keeping the stage-agreed budget identical (120k tokens).
        alloc = _StageAgreedAllocator(
            local_free_tokens=10_000 + pp_rank * 200_000,
            agreed_budget_tokens=120_000,
        )
        cache = _FakeTreeCache(
            alloc, evictable=20_000, match_by_len={508_000: (500_000, 0)}
        )
        policy = _make_policy(cache)
        out = apply_prefill_hol_bypass(
            policy,
            [head, mid, warm],
            max_skips=4,
            head_ratio=0.25,
            scan_limit=16,
            chunk_limit=16_384,
        )
        stage_results.append(
            (
                [r.rid for r in out],
                getattr(head, _ATTR_SKIP_COUNT, 0),
                getattr(head, _ATTR_BYPASSED_TOKENS, 0),
            )
        )

    assert len({tuple(r[0]) for r in stage_results}) == 1
    assert stage_results[0][0] == ["warm_8k", "cold_738k", "cold_300k"]
    assert all(r[1] == 1 for r in stage_results)
    assert len({r[2] for r in stage_results}) == 1


# ---------------------------------------------------------------------------
# 5. Clean hook registration gating and composition with v12.12 host-hit cap
# ---------------------------------------------------------------------------


def test_hook_registration_gating_and_host_hit_cap_composition(monkeypatch):
    target = "sglang.srt.managers.schedule_policy.SchedulePolicy.calc_priority"

    monkeypatch.delenv("SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS", raising=False)
    hooks_off = _collect_runtime_hooks()
    assert not any(t == target for t, _, _ in hooks_off)

    monkeypatch.setenv("SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS", "4")
    hooks_on = _collect_runtime_hooks()
    assert sum(1 for t, _, _ in hooks_on if t == target) == 1

    # Promoted solo warm request with host hit never deadlocks behind
    # TpuPipelinePrefillAdder._exceeds_batch_host_hit_budget.
    adder = TpuPipelinePrefillAdder.__new__(TpuPipelinePrefillAdder)
    adder.can_run_list = []
    adder.step_host_hit_tokens = 0
    adder.max_batch_host_hit_tokens = 128_000
    promoted_req = SimpleNamespace(
        host_hit_length=150_000,
        needs_host_load_back=lambda: True,
    )
    assert adder._exceeds_batch_host_hit_budget(promoted_req) is False
    # Once promoted_req is admitted, a 2nd heavy host-hit request defers cleanly.
    adder.can_run_list = [promoted_req]
    adder.step_host_hit_tokens = 150_000
    second_req = SimpleNamespace(
        host_hit_length=100_000,
        needs_host_load_back=lambda: True,
    )
    assert adder._exceeds_batch_host_hit_budget(second_req) is True


@pytest.mark.parametrize(
    ("disagg_mode", "expect_bypass"),
    [
        ("prefill", True),
        ("decode", False),
    ],
)
def test_around_wrapper_only_active_on_prefill_workers(
    monkeypatch, disagg_mode, expect_bypass
):
    from sglang_tpu.hooks import prefill_hol_bypass as mod

    monkeypatch.setenv("SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS", "4")
    monkeypatch.setattr(mod, "_is_prefill_disagg", lambda: disagg_mode == "prefill")
    monkeypatch.setattr(mod, "_resolve_chunk_limit", lambda: 16_384)

    head = _FakeReq("head_738k", 738_000)
    warm = _FakeReq("warm_4k", 504_000)
    alloc = _FakeAllocator(100_000)
    cache = _FakeTreeCache(alloc, match_by_len={504_000: (500_000, 0)})
    policy = _make_policy(cache)

    out = calc_priority_with_hol_bypass(
        lambda _self, waiting, _rb=None: list(waiting),
        policy,
        [head, warm],
    )
    assert out[0].rid == ("warm_4k" if expect_bypass else "head_738k")


# ---------------------------------------------------------------------------
# 6. UnifiedRadixCache / RadixKey array('q') compatibility regression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("origin", "output", "expect_alias"),
    [
        (array("q", [1, 2, 3, 4]), array("q"), True),
        (array("q", [1, 2, 3]), array("q", [4]), False),
        ([1, 2, 3, 4], [], False),
        (array("q", [1, 2]), [3, 4], False),
        ([1, 2], array("q", [3, 4]), False),
    ],
)
def test_req_token_ids_preserves_int64_array_for_radix_key(
    origin, output, expect_alias
):
    req = SimpleNamespace(origin_input_ids=origin, output_ids=output)
    got = _req_token_ids(req)
    assert isinstance(got, array)
    assert got.typecode == "q"
    assert list(got) == [1, 2, 3, 4]
    assert (got is origin) is expect_alias
    # Directly verify RadixKey.match_at type assertion (radix_cache.py:191).
    tree_key = RadixKey(array("q", [1, 2, 3, 9]))
    assert tree_key.match_at(RadixKey(got), offset=0, page_size=1) == 3


def test_apply_prefill_hol_bypass_against_real_unified_tree_core():
    """Regression test for the live UnifiedRadixCache AssertionError
    (radix_cache.py:191: (<class 'array.array'>, <class 'list'>)): run
    apply_prefill_hol_bypass end-to-end against a real UnifiedTreeCore holding
    array('q') keys."""
    from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

    params = CacheInitParams(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        page_size=256,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
    )
    stub_cache = SimpleNamespace(enable_session_radix_cache=False)
    core = UnifiedTreeCore(
        params,
        {
            ComponentType.FULL: FullComponent(
                stub_cache, params, slot_of(params, ComponentType.FULL)
            )
        },
    )
    # Seed a 2,048-token resident prefix stored as array('q') inside UnifiedTreeCore.
    prefix_tokens = array("q", range(10_000, 12_048))
    step = core.begin_insert(
        InsertParams(
            key=RadixKey(prefix_tokens),
            value=torch.arange(2048, dtype=torch.int64),
        )
    )
    while step.result is None:
        step = core.resume_insert()
    core.end_insert()

    alloc = _FakeAllocator(available=1_024, page_size=256)

    class _RealUnifiedTreeWrapper:
        disable = False

        def __init__(self, tree_core, allocator):
            self._core = tree_core
            self.token_to_kv_pool_allocator = allocator

        def supports_mamba(self) -> bool:
            return False

        def window_reprefill_tail_tokens(self, req: Any) -> int:
            return 0

        def evictable_size(self) -> int:
            return self._core.evictable_size()

        def lock(self, node_id: Any) -> Any:
            return (node_id, self._core.inc_lock_ref(node_id).to_dec_params())

        def unlock(self, token: Any) -> None:
            if token is None:
                return
            node_id, dec_params = token
            self._core.dec_lock_ref(node_id, dec_params)

        def match_prefix(self, match_params: Any) -> MatchResult:
            # Exercises unified_tree_core.py:1157 -> radix_cache.py:191.
            assert isinstance(match_params.key.token_ids, array)
            assert match_params.key.token_ids.typecode == "q"
            return self._core.match_prefix(match_params)

    tree = _RealUnifiedTreeWrapper(core, alloc)
    assert tree.evictable_size() == 2048

    # Blocked cold head (4,096 uncached tokens > 1,024 available + 2,048 evictable).
    head = _FakeReq("cold_4k", 0)
    head.origin_input_ids = array("q", range(50_000, 54_096))
    head.output_ids = array("q")

    # Warm request sharing the 2,048-token resident prefix + 256 new tokens
    # (while its 2,048-token prefix is locked, evictable_size drops to 0, and
    # new_kv = 256 + 256 page overhead = 512 < 1,024 available -> fits!).
    warm = _FakeReq("warm_hit", 0)
    warm.origin_input_ids = array(
        "q", list(prefix_tokens) + list(range(90_000, 90_256))
    )
    warm.output_ids = array("q")

    # Also verify _match_req_prefix directly matches all 2,048 cached tokens.
    match = _match_req_prefix(tree, warm)
    assert match.device_prefix_len == 2048

    policy = _make_policy(tree)
    out = apply_prefill_hol_bypass(
        policy,
        [head, warm],
        max_skips=3,
        head_ratio=0.5,
        scan_limit=16,
        chunk_limit=8_192,
    )
    assert [r.rid for r in out] == ["warm_hit", "cold_4k"]
    assert getattr(head, _ATTR_SKIP_COUNT) == 1
    # All temporary locks taken during the check must be released afterward.
    assert tree.evictable_size() == 2048
