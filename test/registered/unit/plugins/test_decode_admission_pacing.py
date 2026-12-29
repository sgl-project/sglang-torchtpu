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


class _FakeReqList:
    def __init__(self, items=None) -> None:
        self._items = list(items or [])

    def items(self):
        return iter(self._items)

    def reorder(self, new_items) -> None:
        self._items = list(new_items)

    def remove_items(self, to_remove) -> None:
        remove_ids = {id(x) for x in to_remove}
        self._items = [x for x in self._items if id(x) not in remove_ids]

    def __iter__(self):
        return (dr.req for dr in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)


def _make_decode_req(
    rid: str,
    prompt_len: int,
    *,
    session_id: str | None = None,
    waiting_for_input: bool = True,
    finished_reason=None,
):
    req = SimpleNamespace(
        rid=rid,
        origin_input_ids=[0] * prompt_len,
        session_id=session_id,
        finished_reason=finished_reason,
    )
    return SimpleNamespace(req=req, waiting_for_input=waiting_for_input)


def _make_fake_prealloc_queue(items, *, avail: int = 100):
    orig_alloc = _FakeAllocator(avail=avail)
    queue = _FakeReqList(items)

    def _update_handshake_waiters(
        rids_to_check=None, pp_good_rids=None, pp_bad_rids=None
    ):
        return None

    return SimpleNamespace(
        pp_size=1,
        queue=queue,
        scheduler=SimpleNamespace(waiting_queue=[]),
        req_to_metadata_buffer_idx_allocator=orig_alloc,
        _update_handshake_waiters=_update_handshake_waiters,
    )


def _fake_move_preallocated(self, dst, pp_good_rids=None, pp_bad_rids=None):
    from sglang.srt.managers.req_types import FINISH_ABORT

    self._update_handshake_waiters(None, pp_good_rids, pp_bad_rids)
    items = list(self.queue.items())
    failed = []
    admitted = []
    removed = []
    for dr in items:
        if isinstance(dr.req.finished_reason, FINISH_ABORT):
            failed.append(dr)
            removed.append(dr)
    for dr in items:
        if dr in removed or not dr.waiting_for_input:
            continue
        if self.req_to_metadata_buffer_idx_allocator.available_size() <= 0:
            break
        self.req_to_metadata_buffer_idx_allocator.alloc()
        admitted.append(dr)
        dst._items.append(dr)
        removed.append(dr)
    self.queue.remove_items(removed)
    return admitted, failed


def test_hook_specs_registers_warm_first_and_cold_cap():
    warm_only = hook_specs(
        max_admit_per_step=0,
        max_inflight_prealloc=0,
        prealloc_warm_first=True,
        max_cold_inflight_prealloc=0,
    )
    assert len(warm_only) == 1
    assert warm_only[0][0].endswith(".move_preallocated")

    cold_only = hook_specs(
        max_admit_per_step=0,
        max_inflight_prealloc=0,
        prealloc_warm_first=False,
        max_cold_inflight_prealloc=2,
    )
    assert len(cold_only) == 1
    assert cold_only[0][0].endswith(".move_preallocated")


def test_prealloc_warm_first_and_cold_cap_prevents_hol_blocking():
    from sglang.srt.managers.req_types import FINISH_ABORT

    # Step 1: prime session s-warm so it is recognized as warm.
    dst = _FakeReqList()
    q = _make_fake_prealloc_queue(
        [_make_decode_req("r-prime", 50000, session_id="s-warm")]
    )
    wrapper = make_prealloc_inflight_cap(
        16, warm_first=True, max_cold_inflight=2, cold_token_threshold=16384
    )
    admitted, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted] == ["r-prime"]
    # r-prime finishes transfer and leaves dst.
    dst.remove_items(admitted)

    # Step 2: tsunami arrives — 4 giant cold prompts ahead of warm/short/aborted/not-ready.
    q.queue._items.extend(
        [
            _make_decode_req("c-huge-1", 400000, session_id="s-c1"),
            _make_decode_req("c-huge-2", 300000, session_id="s-c2"),
            _make_decode_req("c-med-3", 100000, session_id="s-c3"),
            _make_decode_req("c-huge-4", 500000, session_id="s-c4"),
            _make_decode_req("w-follow", 54000, session_id="s-warm"),
            _make_decode_req("short-cold", 8000, session_id="s-short"),
            _make_decode_req(
                "w-not-ready", 10000, session_id="s-warm", waiting_for_input=False
            ),
            _make_decode_req(
                "w-aborted",
                10000,
                session_id="s-warm",
                finished_reason=FINISH_ABORT("aborted"),
            ),
        ]
    )
    admitted2, failed2 = wrapper(_fake_move_preallocated, q, dst)
    # Short cold + warm follow-up go first (shortest-first), then at most 2
    # shortest heavy cold prompts (c-med-3, c-huge-2). Neither w-not-ready nor
    # w-aborted inflates the budget to let a 3rd heavy cold prompt sneak in.
    assert [dr.req.rid for dr in failed2] == ["w-aborted"]
    assert [dr.req.rid for dr in admitted2] == [
        "short-cold",
        "w-follow",
        "c-med-3",
        "c-huge-2",
    ]

    # Step 3: while c-med-3 and c-huge-2 remain in dst, another warm turn sails
    # right through, while c-huge-1 and c-huge-4 stay gated.
    q.queue._items.append(_make_decode_req("w-follow-2", 58000, session_id="s-warm"))
    admitted3, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted3] == ["w-follow-2"]

    # Step 4: once c-med-3 leaves dst, c-huge-1 (shortest remaining) enters, and
    # s-c3 is now recognized as warm on its next turn.
    dst.remove_items([dr for dr in dst.items() if dr.req.rid == "c-med-3"])
    q.queue._items.append(_make_decode_req("s-c3-turn2", 105000, session_id="s-c3"))
    admitted4, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted4] == ["s-c3-turn2", "c-huge-1"]


def test_prealloc_cold_aging_prevents_starvation():
    dst = _FakeReqList()
    q = _make_fake_prealloc_queue(
        [_make_decode_req("r-prime", 50000, session_id="s-warm")]
    )
    wrapper = make_prealloc_inflight_cap(
        2,
        warm_first=True,
        max_cold_inflight=1,
        cold_token_threshold=16384,
        max_cold_aging_skips=2,
    )
    admitted0, _ = wrapper(_fake_move_preallocated, q, dst)
    dst.remove_items(admitted0)

    # Queue 1 heavy cold + 4 warm turns with total limit=2: first pass takes 2
    # warm turns (dispatch_count advances by 2 -> age hits threshold=2).
    q.queue._items.extend(
        [
            _make_decode_req("c-wait", 200000, session_id="s-cold"),
            _make_decode_req("w1", 52000, session_id="s-warm"),
            _make_decode_req("w2", 54000, session_id="s-warm"),
            _make_decode_req("w3", 56000, session_id="s-warm"),
            _make_decode_req("w4", 58000, session_id="s-warm"),
        ]
    )
    admitted1, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted1] == ["w1", "w2"]
    dst.remove_items(admitted1)

    # Next pass: c-wait has age >= 2 and cold_budget=1, so it is promoted ahead
    # of w3/w4 and never starves.
    admitted2, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted2] == ["c-wait", "w3"]


def test_prealloc_warm_first_restores_state_on_exception():
    dst = _FakeReqList()
    q = _make_fake_prealloc_queue([_make_decode_req("r1", 50000, session_id="s1")])
    orig_alloc = q.req_to_metadata_buffer_idx_allocator
    orig_waiters = q._update_handshake_waiters

    def failing_move(self, target_dst, *args, **kwargs):
        self._update_handshake_waiters(None, None, None)
        raise RuntimeError("boom")

    wrapper = make_prealloc_inflight_cap(8, warm_first=True, max_cold_inflight=2)
    with pytest.raises(RuntimeError, match="boom"):
        wrapper(failing_move, q, dst)
    assert q.req_to_metadata_buffer_idx_allocator is orig_alloc
    assert q._update_handshake_waiters is orig_waiters


def test_prealloc_classifies_compaction_and_large_delta_as_heavy_cold():
    dst = _FakeReqList()
    q = _make_fake_prealloc_queue(
        [
            _make_decode_req("p-a", 100000, session_id="s-a"),
            _make_decode_req("p-b", 100000, session_id="s-b"),
            _make_decode_req("p-c", 100000, session_id="s-c"),
        ]
    )
    wrapper = make_prealloc_inflight_cap(
        16, warm_first=True, max_cold_inflight=1, cold_token_threshold=16384
    )
    # Prime all three sessions one by one.
    for _ in range(3):
        admitted, _ = wrapper(_fake_move_preallocated, q, dst)
        assert len(admitted) == 1
        dst.remove_items(admitted)

    # Next turn:
    # - s-a grew by +150k (giant tool output -> heavy cold)
    # - s-b shrank to 60k (compaction/reset -> heavy cold)
    # - s-c grew by +4k (true warm follow-up -> fast-lane)
    q.queue._items.extend(
        [
            _make_decode_req("a-big-delta", 250000, session_id="s-a"),
            _make_decode_req("b-compacted", 60000, session_id="s-b"),
            _make_decode_req("c-warm", 104000, session_id="s-c"),
        ]
    )
    admitted, _ = wrapper(_fake_move_preallocated, q, dst)
    # c-warm goes first; between the two heavy cold turns only 1 fits cold cap
    # (shortest: b-compacted), keeping a-big-delta gated.
    assert [dr.req.rid for dr in admitted] == ["c-warm", "b-compacted"]


def test_prealloc_per_step_cap_smooths_warm_bursts():
    dst = _FakeReqList()
    q = _make_fake_prealloc_queue(
        [
            _make_decode_req("s1", 4000, session_id="a"),
            _make_decode_req("s2", 5000, session_id="b"),
            _make_decode_req("s3", 6000, session_id="c"),
            _make_decode_req("s4", 7000, session_id="d"),
        ]
    )
    wrapper = make_prealloc_inflight_cap(
        16, warm_first=True, max_cold_inflight=2, max_prealloc_per_step=2
    )
    admitted1, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted1] == ["s1", "s2"]
    admitted2, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted2] == ["s3", "s4"]


def test_hook_specs_registers_prealloc_hbm_ratio():
    hbm_only = hook_specs(
        max_admit_per_step=0,
        max_inflight_prealloc=0,
        prealloc_warm_first=False,
        max_cold_inflight_prealloc=0,
        max_prealloc_per_step=0,
        max_prealloc_hbm_ratio=0.30,
    )
    assert len(hbm_only) == 1
    assert hbm_only[0][0].endswith(".move_preallocated")


@pytest.mark.parametrize(
    (
        "dst_len",
        "prealloc_tokens",
        "max_total_tokens",
        "ratio",
        "warm_first",
        "expected_rids",
    ),
    [
        # Below 15% soft cap (100k < 150k): both warm and heavy cold admit.
        (1, 100_000, 1_000_000, 0.15, True, ["warm-1", "cold-1"]),
        # Between 15% soft cap and 35% hard cap: heavy cold pauses, warm sails through.
        (2, 150_000, 1_000_000, 0.15, True, ["warm-1"]),
        (2, 300_000, 1_000_000, 0.15, True, ["warm-1"]),
        # At/above 35% hard safety cap (max(0.30, 0.35)=0.35): all prealloc pauses.
        (2, 350_000, 1_000_000, 0.15, True, []),
        # Without ordering, ratio cap pauses everything at 15% directly.
        (2, 150_000, 1_000_000, 0.15, False, []),
        # Empty dst never deadlocks even if reported tokens >= hard cap.
        (0, 500_000, 1_000_000, 0.15, True, ["warm-1", "cold-1"]),
    ],
)
def test_prealloc_hbm_ratio_cap_gates_and_never_deadlocks(
    dst_len: int,
    prealloc_tokens: int,
    max_total_tokens: int,
    ratio: float,
    warm_first: bool,
    expected_rids: list[str],
):
    dst = _FakeReqList([_make_decode_req(f"in-{i}", 1000) for i in range(dst_len)])
    q = _make_fake_prealloc_queue(
        [
            _make_decode_req("warm-1", 5000, session_id="s1"),
            _make_decode_req("cold-1", 100_000, session_id="s2"),
        ]
    )
    q.scheduler.max_total_num_tokens = max_total_tokens
    q.pre_allocated_token_counts = lambda: (prealloc_tokens, {})

    wrapper = make_prealloc_inflight_cap(
        16,
        warm_first=warm_first,
        max_cold_inflight=2 if warm_first else 0,
        max_prealloc_hbm_ratio=ratio,
    )
    admitted, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted] == expected_rids


def test_evicted_seen_session_caught_pre_prealloc_via_hbm_radix_probe():
    """Returning sessions evicted from Decode HBM must be classified as heavy
    cold before preallocation so they cannot bypass max_cold_inflight."""
    from sglang.srt.mem_cache.radix_cache import RadixKey

    page_size = 256

    class _FakeNode:
        def __init__(self, token_ids=(), evicted=False):
            self.key = RadixKey(list(token_ids))
            self.evicted = evicted
            self.children = {}

    root = _FakeNode()
    # Resident session prefix: 179,968 tokens (703 pages) in HBM.
    warm_tokens = list(range(180_000))
    warm_node = _FakeNode(warm_tokens[:179_968], evicted=False)
    root.children[warm_node.key.child_key_at(0, page_size)] = warm_node

    # Evicted session prefix: tree node marked evicted -> 0 HBM prefix tokens.
    evicted_tokens = list(range(1_000_000, 1_180_000))
    evicted_node = _FakeNode(evicted_tokens[:179_968], evicted=True)
    root.children[evicted_node.key.child_key_at(0, page_size)] = evicted_node

    tree_cache = SimpleNamespace(
        disable=False,
        tree_core=SimpleNamespace(root_node=root, page_size=page_size, is_eagle=False),
    )

    dst = _FakeReqList()
    prime_warm = _make_decode_req("prime-w", 180_000, session_id="s-warm")
    prime_warm.req.origin_input_ids = list(warm_tokens)
    prime_evicted = _make_decode_req("prime-e", 180_000, session_id="s-evicted")
    prime_evicted.req.origin_input_ids = list(evicted_tokens)
    q = _make_fake_prealloc_queue([prime_warm, prime_evicted])
    q.tree_cache = tree_cache

    # Prime both sessions into seen_sessions, then drain dst.
    wrapper = make_prealloc_inflight_cap(
        16, warm_first=True, max_cold_inflight=1, cold_token_threshold=16384
    )
    admitted0, _ = wrapper(_fake_move_preallocated, q, dst)
    dst.remove_items(admitted0)

    # Occupy the single cold slot with an active cold transfer.
    active_cold = _make_decode_req("active-cold", 150_000, session_id="s-cold-busy")
    active_cold.req.origin_input_ids = list(range(2_000_000, 2_150_000))
    q.queue._items.append(active_cold)
    admitted1, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted1] == ["active-cold"]

    # Now enqueue turn 2 of both s-evicted (+1000 tokens, evicted from HBM)
    # and s-warm (+1000 tokens, still resident in HBM).
    evicted_t2 = _make_decode_req("evicted-t2", 181_000, session_id="s-evicted")
    evicted_t2.req.origin_input_ids = evicted_tokens + list(range(1000))
    warm_t2 = _make_decode_req("warm-t2", 181_000, session_id="s-warm")
    warm_t2.req.origin_input_ids = warm_tokens + list(range(1000))
    q.queue._items.extend([evicted_t2, warm_t2])

    # warm-t2 sails through; evicted-t2 is caught pre-prealloc and gated!
    admitted2, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted2] == ["warm-t2"]
    assert [dr.req.rid for dr in q.queue.items()] == ["evicted-t2"]


def test_cold_rids_held_through_waiting_queue_and_evicted_pseudo_warm():
    dst = _FakeReqList()
    # Prime s-evicted at 180k so its next turn at 185k looks "warm" pre-match.
    q = _make_fake_prealloc_queue(
        [_make_decode_req("prime", 180_000, session_id="s-evicted")]
    )
    wrapper = make_prealloc_inflight_cap(
        16, warm_first=True, max_cold_inflight=1, cold_token_threshold=16384
    )
    admitted0, _ = wrapper(_fake_move_preallocated, q, dst)
    dst.remove_items(admitted0)

    # Next turn for s-evicted misses Decode HBM (l1_prefix_len=0 -> 185k uncached),
    # while a new cold request c-new waits behind it.
    evicted_dr = _make_decode_req("evicted-turn2", 185_000, session_id="s-evicted")
    evicted_dr.prefix_match = SimpleNamespace(l1_prefix_len=0)
    cold_dr = _make_decode_req("c-new", 200_000, session_id="s-other")
    cold_dr.prefix_match = SimpleNamespace(l1_prefix_len=0)
    q.queue._items.extend([evicted_dr, cold_dr])

    # Per-step cap = 1 ensures evicted-turn2 is observed before admitting c-new.
    wrapper_step1 = make_prealloc_inflight_cap(
        16,
        warm_first=True,
        max_cold_inflight=1,
        max_prealloc_per_step=1,
        cold_token_threshold=16384,
    )
    admitted1, _ = wrapper_step1(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted1] == ["evicted-turn2"]

    # Move evicted-turn2 from transfer_queue (dst) into scheduler.waiting_queue
    # (transfer finished, waiting for running_batch slot). Cold slot MUST stay held!
    dst.remove_items(admitted1)
    q.scheduler.waiting_queue.append(evicted_dr.req)
    admitted2, _ = wrapper_step1(_fake_move_preallocated, q, dst)
    assert admitted2 == []

    # Once evicted-turn2 leaves waiting_queue (admitted to running_batch), c-new enters.
    q.scheduler.waiting_queue.clear()
    admitted3, _ = wrapper_step1(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted3] == ["c-new"]


def test_reorder_skips_probing_when_budget_zero_or_not_ready(monkeypatch):
    import sglang_tpu.hooks.decode_admission_pacing as mod

    probed_rids: list[str] = []

    def _spy_probe(tree_cache, req):
        probed_rids.append(req.rid)
        return 0

    monkeypatch.setattr(mod, "_probe_hbm_prefix_len", _spy_probe)

    # 1. Budget is 0 (inflight == limit): no probes at all.
    dst = _FakeReqList([_make_decode_req(f"in-{i}", 1000) for i in range(4)])
    not_ready = _make_decode_req("nr-1", 100_000, waiting_for_input=False)
    ready = _make_decode_req("r-1", 100_000, waiting_for_input=True)
    q = _make_fake_prealloc_queue([not_ready, ready])
    wrapper = make_prealloc_inflight_cap(
        4, warm_first=True, max_cold_inflight=2, cold_token_threshold=16384
    )
    admitted, _ = wrapper(_fake_move_preallocated, q, dst)
    assert admitted == []
    assert probed_rids == []

    # 2. Budget > 0: only ready requests are probed; non-ready are skipped.
    dst.remove_items(list(dst.items()))
    admitted2, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted2] == ["r-1"]
    assert probed_rids == ["r-1"]


def test_hook_specs_registers_dram_warm_and_full_usage_knobs():
    dram_only = hook_specs(
        max_admit_per_step=0,
        max_inflight_prealloc=0,
        prealloc_warm_first=False,
        max_cold_inflight_prealloc=0,
        max_dram_warm_inflight_prealloc=8,
        max_prealloc_per_step=0,
        max_prealloc_hbm_ratio=0.0,
        prealloc_max_full_usage=0.0,
    )
    assert len(dram_only) == 1
    assert dram_only[0][0].endswith(".move_preallocated")

    usage_only = hook_specs(
        max_admit_per_step=0,
        max_inflight_prealloc=0,
        prealloc_warm_first=False,
        max_cold_inflight_prealloc=0,
        max_dram_warm_inflight_prealloc=0,
        max_prealloc_per_step=0,
        max_prealloc_hbm_ratio=0.0,
        prealloc_max_full_usage=0.85,
    )
    assert len(usage_only) == 1
    assert usage_only[0][0].endswith(".move_preallocated")


def test_three_tier_classification_and_independent_tier_caps(monkeypatch):
    """3-tier mode separates Tier-0 HBM-warm, Tier-1a offload DRAM-warm,
    Tier-1b seen-session DRAM-warm, and Tier-2 true-cold with independent caps
    and never pollutes cold_rids with DRAM-warm requests."""
    import sglang_tpu.hooks.decode_admission_pacing as mod
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode

    page_size = 256

    def _make_real_node(
        token_ids=(),
        *,
        device_val=None,
        host_val=None,
        pending=None,
        parent=None,
    ):
        node = UnifiedTreeNode(tree_components=(ComponentType.FULL, ComponentType.SWA))
        node.key = RadixKey(list(token_ids))
        node.parent = parent
        node.write_through_pending_id = pending
        node.component_data[ComponentType.FULL].value = device_val
        node.component_data[ComponentType.FULL].host_value = host_val
        return node

    hbm_tokens = list(range(100_000))
    offload_tokens = list(range(1_000_000, 1_100_000))
    offload_tokens_2 = list(range(1_250_000, 1_350_000))
    offload_tokens_3 = list(range(1_400_000, 1_500_000))
    pending_tokens = list(range(1_500_000, 1_600_000))
    seen_tokens = list(range(2_000_000, 2_100_000))
    cold_tokens_a = list(range(3_000_000, 3_120_000))

    hbm_root = _make_real_node()
    hbm_node = _make_real_node(hbm_tokens[:99_840], device_val=[0], parent=hbm_root)
    hbm_root.children[hbm_node.key.child_key_at(0, page_size)] = hbm_node

    offload_root = _make_real_node()
    for toks in (offload_tokens, offload_tokens_2, offload_tokens_3):
        node = _make_real_node(toks[:99_840], host_val=[0], parent=offload_root)
        offload_root.children[node.key.child_key_at(0, page_size)] = node
    pending_node = _make_real_node(
        pending_tokens[:99_840], host_val=[0], pending=7, parent=offload_root
    )
    offload_root.children[pending_node.key.child_key_at(0, page_size)] = pending_node
    offload_node = offload_root.children[
        RadixKey(offload_tokens[:99_840]).child_key_at(0, page_size)
    ]
    assert isinstance(offload_node.component_data, list)
    assert (
        mod._probe_host_prefix_len(
            SimpleNamespace(
                disable=False,
                tree_core=SimpleNamespace(
                    root_node=offload_root, page_size=page_size, is_eagle=False
                ),
            ),
            SimpleNamespace(origin_input_ids=pending_tokens + list(range(500))),
        )
        == 0
    )

    tree_cache = SimpleNamespace(
        disable=False,
        tree_core=SimpleNamespace(
            root_node=hbm_root, page_size=page_size, is_eagle=False
        ),
    )
    offload_cache = SimpleNamespace(
        disable=False,
        tree_core=SimpleNamespace(
            root_node=offload_root, page_size=page_size, is_eagle=False
        ),
    )
    monkeypatch.setattr(mod, "_resolve_offload_cache", lambda tc: offload_cache)

    dst = _FakeReqList()
    prime_seen = _make_decode_req("prime-seen", 100_000, session_id="s-seen")
    prime_seen.req.origin_input_ids = list(seen_tokens)
    q = _make_fake_prealloc_queue([prime_seen])
    q.tree_cache = tree_cache

    wrapper = make_prealloc_inflight_cap(
        16,
        warm_first=True,
        max_cold_inflight=1,
        max_dram_warm_inflight=2,
        cold_token_threshold=16384,
    )
    admitted0, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted0] == ["prime-seen"]
    dst.remove_items(admitted0)

    # Enqueue all tiers together with offload_cache active:
    # - Tier 0: short (6k) + HBM-warm (101k, 99.8k in HBM)
    # - Tier 1a: three offload DRAM-warm turns (101k, 102k, 103k in offload tree)
    # - Tier 2: seen-session turn evicted from both HBM and offload DRAM (101k,
    #   must NOT be promoted to Tier 1b when offload_cache confirms a miss!) plus
    #   true cold prompt (120k)
    r_short = _make_decode_req("t0-short", 6_000, session_id="s-short")
    r_hbm = _make_decode_req("t0-hbm", 101_000, session_id="s-hbm")
    r_hbm.req.origin_input_ids = hbm_tokens + list(range(1000))
    r_hbm.prefix_match = SimpleNamespace(l1_prefix_len=99_840)

    r_offload1 = _make_decode_req("t1a-offload-1", 101_000, session_id="s-off-1")
    r_offload1.req.origin_input_ids = offload_tokens + list(range(1000))
    r_offload1.prefix_match = SimpleNamespace(l1_prefix_len=0)

    r_offload2 = _make_decode_req("t1a-offload-2", 102_000, session_id="s-off-2")
    r_offload2.req.origin_input_ids = offload_tokens_2 + list(range(2000))
    r_offload2.prefix_match = SimpleNamespace(l1_prefix_len=0)

    r_offload3 = _make_decode_req("t1a-offload-3", 103_000, session_id="s-off-3")
    r_offload3.req.origin_input_ids = offload_tokens_3 + list(range(3000))
    r_offload3.prefix_match = SimpleNamespace(l1_prefix_len=0)

    r_seen_evicted = _make_decode_req("t2-seen-evicted", 101_000, session_id="s-seen")
    r_seen_evicted.req.origin_input_ids = seen_tokens + list(range(1000))
    r_seen_evicted.prefix_match = SimpleNamespace(l1_prefix_len=0)

    r_cold1 = _make_decode_req("t2-cold-1", 120_000, session_id="s-cold-a")
    r_cold1.req.origin_input_ids = list(cold_tokens_a)
    r_cold1.prefix_match = SimpleNamespace(l1_prefix_len=0)

    q.queue._items.extend(
        [r_cold1, r_seen_evicted, r_offload3, r_offload2, r_offload1, r_hbm, r_short]
    )
    admitted1, _ = wrapper(_fake_move_preallocated, q, dst)
    # Priority order + independent caps:
    # Tier 0 (both), Tier 1a capped at 2 (t1a-offload-1 & t1a-offload-2;
    # t1a-offload-3 deferred), Tier 2 capped at 1 (t2-seen-evicted classified as
    # true-cold despite seen_sessions and occupies the cold slot; t2-cold-1 deferred).
    assert [dr.req.rid for dr in admitted1] == [
        "t0-short",
        "t0-hbm",
        "t1a-offload-1",
        "t1a-offload-2",
        "t2-seen-evicted",
    ]
    assert q._tpu_prealloc_state.dram_warm_rids == {"t1a-offload-1", "t1a-offload-2"}
    assert q._tpu_prealloc_state.cold_rids == {"t2-seen-evicted"}
    assert {dr.req.rid for dr in q.queue.items()} == {"t1a-offload-3", "t2-cold-1"}

    # Once t1a-offload-1 finishes, t1a-offload-3 enters while t2-cold-1 remains gated.
    dst.remove_items([r_offload1])
    admitted2, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted2] == ["t1a-offload-3"]
    assert q._tpu_prealloc_state.dram_warm_rids == {"t1a-offload-2", "t1a-offload-3"}
    assert q._tpu_prealloc_state.cold_rids == {"t2-seen-evicted"}


@pytest.mark.parametrize(
    ("mode", "expected_probe_len", "expected_tier", "expected_bucket"),
    [
        # Hybrid offload cache has both FULL + SWA settled -> Tier 1a DRAM-warm.
        ("offload_full_and_swa_hit", 99_840, 1, "dram_warm"),
        # Hybrid offload cache has FULL settled but SWA window evicted -> must
        # NOT be promoted to Tier 1a or Tier 1b despite seen_sessions history.
        ("offload_swa_evicted_seen", 0, 3, "cold"),
        # Offload cache confirms FULL miss -> must NOT fall back to Tier 1b via
        # seen_sessions; counts against max_cold_inflight.
        ("offload_full_miss_seen", 0, 3, "cold"),
        # No offload cache available -> seen_sessions incremental fallback -> Tier 1b.
        ("no_offload_cache_seen", None, 2, "dram_warm"),
    ],
)
def test_offload_cache_miss_and_swa_eviction_classify_as_true_cold(
    monkeypatch,
    mode: str,
    expected_probe_len: int | None,
    expected_tier: int,
    expected_bucket: str,
):
    """When offload_cache is present, an SWA-evicted or FULL-evicted session
    must classify directly as Tier 2 (true-cold) instead of bypassing max_cold
    via seen_sessions; is_incremental_session fallback applies only when
    offload_cache is None."""
    import sglang_tpu.hooks.decode_admission_pacing as mod
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode

    page_size = 256
    prompt_prefix = list(range(5_000_000, 5_100_000))

    def _make_hybrid_node(token_ids=(), *, full_host=None, swa_host=None, parent=None):
        node = UnifiedTreeNode(tree_components=(ComponentType.FULL, ComponentType.SWA))
        node.key = RadixKey(list(token_ids))
        node.parent = parent
        node.component_data[ComponentType.FULL].host_value = full_host
        node.component_data[ComponentType.SWA].host_value = swa_host
        return node

    hbm_root = _make_hybrid_node()
    tree_cache = SimpleNamespace(
        disable=False,
        tree_core=SimpleNamespace(
            root_node=hbm_root, page_size=page_size, is_eagle=False
        ),
    )

    if mode == "no_offload_cache_seen":
        offload_cache = None
    else:
        offload_root = _make_hybrid_node()
        if mode in ("offload_full_and_swa_hit", "offload_swa_evicted_seen"):
            node = _make_hybrid_node(
                prompt_prefix[:99_840],
                full_host=[0],
                swa_host=[0] if mode == "offload_full_and_swa_hit" else None,
                parent=offload_root,
            )
            offload_root.children[node.key.child_key_at(0, page_size)] = node
        offload_cache = SimpleNamespace(
            disable=False,
            supports_swa=lambda: True,
            components={
                ComponentType.SWA: SimpleNamespace(sliding_window_size=2048),
            },
            tree_core=SimpleNamespace(
                root_node=offload_root, page_size=page_size, is_eagle=False
            ),
        )

    monkeypatch.setattr(mod, "_resolve_offload_cache", lambda _tc: offload_cache)

    followup = _make_decode_req("followup-1", 101_000, session_id="s-active")
    followup.req.origin_input_ids = prompt_prefix + list(range(1000))
    followup.prefix_match = SimpleNamespace(l1_prefix_len=0)

    if offload_cache is not None:
        assert (
            mod._probe_host_prefix_len(offload_cache, followup.req)
            == expected_probe_len
        )

    # Prime session "s-active" into seen_sessions at len=100k, then drain dst.
    dst = _FakeReqList()
    prime = _make_decode_req("prime-1", 100_000, session_id="s-active")
    prime.req.origin_input_ids = list(prompt_prefix)
    q = _make_fake_prealloc_queue([prime])
    q.tree_cache = tree_cache

    wrapper = make_prealloc_inflight_cap(
        16,
        warm_first=True,
        max_cold_inflight=2,
        max_dram_warm_inflight=6,
        max_prealloc_per_step=1,
        cold_token_threshold=16384,
    )
    admitted0, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted0] == ["prime-1"]
    dst.remove_items(admitted0)

    # Enqueue a short Tier-0 turn alongside followup so per_step=1 defers
    # followup on pass 1 (exposing its cached tier tag), then admits it on pass 2.
    q.queue._items.extend(
        [_make_decode_req("t0-first", 4_000, session_id="s-short"), followup]
    )
    admitted1, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted1] == ["t0-first"]
    assert q._tpu_prealloc_state.probe_cache["followup-1"][0] == expected_tier

    admitted2, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted2] == ["followup-1"]
    if expected_bucket == "cold":
        assert q._tpu_prealloc_state.cold_rids == {"followup-1"}
        assert q._tpu_prealloc_state.dram_warm_rids == set()
    else:
        assert q._tpu_prealloc_state.dram_warm_rids == {"followup-1"}
        assert q._tpu_prealloc_state.cold_rids == set()


@pytest.mark.parametrize(
    ("prealloc_tokens", "full_usage", "expected_rids"),
    [
        # Below 0.40 cold soft ratio & below 0.85 usage with projected headroom:
        # all 3 tiers admit.
        (300_000, 0.60, ["t0-short", "t1-warm", "t2-cold"]),
        # Below 0.40 soft ratio, but projected step sum (350k+4k+102k+150k=606k
        # > 600k hard cap, and 700k+256k=956k > 900k ceiling) defers t2-cold.
        (350_000, 0.70, ["t0-short", "t1-warm"]),
        # Between 0.40 cold soft and 0.50 DRAM-warm soft: Tier 2 paused, Tier 0/1 admit.
        (420_000, 0.70, ["t0-short", "t1-warm"]),
        # Between 0.50 DRAM-warm soft and 0.60 hard cap: Tier 1/2 paused, Tier 0 admits.
        (520_000, 0.70, ["t0-short"]),
        # At/above 0.60 hard cap: all preallocs paused.
        (600_000, 0.70, []),
        # Full usage >= 0.85 pauses Tier 1 & Tier 2 even when prealloc ratio is low,
        # while letting Tier 0 sail through.
        (100_000, 0.85, ["t0-short"]),
    ],
)
def test_three_tier_hbm_ratios_and_full_usage_gate(
    prealloc_tokens: int,
    full_usage: float,
    expected_rids: list[str],
):
    dst = _FakeReqList()
    q = _make_fake_prealloc_queue(
        [_make_decode_req("prime-s1", 100_000, session_id="s1")]
    )
    q.scheduler.max_total_num_tokens = 1_000_000
    q.scheduler.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: SimpleNamespace(full_token_usage=full_usage)
    )
    q.pre_allocated_token_counts = lambda: (prealloc_tokens, {})

    wrapper = make_prealloc_inflight_cap(
        16,
        warm_first=True,
        max_cold_inflight=2,
        max_dram_warm_inflight=4,
        max_prealloc_hbm_ratio=0.50,
        max_full_usage=0.85,
        cold_token_threshold=16384,
    )
    # Prime s1 while dst is empty (never deadlocks even at full_usage=0.85).
    admitted0, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted0] == ["prime-s1"]
    dst.remove_items(admitted0)

    # Put 1 dummy active transfer in dst so HBM/usage gates are active.
    dst._items.append(_make_decode_req("in-flight", 1000))
    q.queue._items.extend(
        [
            _make_decode_req("t0-short", 4_000, session_id="s0"),
            _make_decode_req("t1-warm", 102_000, session_id="s1"),
            _make_decode_req("t2-cold", 150_000, session_id="s2"),
        ]
    )
    admitted, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted] == expected_rids


def test_emergency_cold_aging_grants_plus_one_only_when_hbm_healthy():
    dst = _FakeReqList()
    q = _make_fake_prealloc_queue(
        [_make_decode_req("c-busy", 120_000, session_id="s-busy")]
    )
    q.scheduler.max_total_num_tokens = 1_000_000
    prealloc_state = {"tokens": 200_000}
    q.pre_allocated_token_counts = lambda: (prealloc_state["tokens"], {})

    wrapper = make_prealloc_inflight_cap(
        16,
        warm_first=True,
        max_cold_inflight=1,
        max_dram_warm_inflight=4,
        max_prealloc_hbm_ratio=0.50,
        cold_token_threshold=16384,
        max_cold_aging_skips=2,
    )
    # Occupy the single cold slot with c-busy.
    admitted0, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted0] == ["c-busy"]

    # Enqueue waiting cold c-aged plus 4 short turns to push dispatch_count by 4
    # (>= 2 * aging_skips = 4).
    q.queue._items.extend(
        [
            _make_decode_req("c-aged", 150_000, session_id="s-aged"),
            _make_decode_req("s1", 4_000, session_id="a"),
            _make_decode_req("s2", 4_000, session_id="b"),
            _make_decode_req("s3", 4_000, session_id="c"),
            _make_decode_req("s4", 4_000, session_id="d"),
        ]
    )
    admitted1, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted1] == ["s1", "s2", "s3", "s4"]
    dst.remove_items(admitted1)

    # While HBM prealloc ratio >= 0.40 (cold soft cap), emergency +1 stays blocked.
    prealloc_state["tokens"] = 450_000
    admitted2, _ = wrapper(_fake_move_preallocated, q, dst)
    assert admitted2 == []

    # Once HBM drops below 0.40, emergency +1 unblocks c-aged even though c-busy
    # still holds the normal cold slot!
    prealloc_state["tokens"] = 200_000
    admitted3, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted3] == ["c-aged"]
    assert q._tpu_prealloc_state.cold_rids == {"c-busy", "c-aged"}


class _FakeWaitingQueue:
    def __init__(self, items=()):
        self._items = list(items)

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def reorder(self, new_order):
        self._items = list(new_order)


def _make_prebuilt_req(rid: str, prompt_len: int, out_len: int = 1, restore=None):
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=[0] * prompt_len,
        output_ids=[0] * out_len,
        kv=SimpleNamespace(restore_done_event=restore),
        finished=lambda: False,
    )


def _fake_get_new_prebuilt_batch(scheduler, running_batch, *, health_check_only=False):
    cap = max(0, scheduler.max_running_requests - running_batch.batch_size())
    admitted = list(scheduler.waiting_queue._items[:cap])
    scheduler.waiting_queue._items = scheduler.waiting_queue._items[cap:]
    running_batch.reqs.extend(admitted)
    return admitted


@pytest.mark.parametrize(
    ("running_lens", "waiting_spec", "budget", "expected_admitted", "expected_skips"),
    [
        # Normal FIFO under budget: admits consecutive fitting reqs up to max_admit.
        (
            [400_000],
            [("w1", 300_000), ("w2", 200_000), ("w3", 200_000)],
            1_000_000,
            ["w1", "w2"],
            {},
        ),
        # Solo oversize prompt never deadlocks when running_batch is empty.
        ([], [("giant", 1_200_000)], 1_000_000, ["giant"], {}),
        # Oversize head enters once running_sigma <= 0.25 * budget without draining to bs=0.
        (
            [200_000],
            [("giant", 1_200_000), ("small", 50_000)],
            1_000_000,
            ["giant"],
            {},
        ),
        # Oversize head waits while running_sigma > 0.25 * budget, allowing bounded backfill.
        (
            [400_000],
            [("giant", 1_200_000), ("small", 50_000)],
            1_000_000,
            ["small"],
            {"giant": 1},
        ),
        # Backfill reorders fitting reqs ahead of head and clamps strictly to k so head is NOT admitted.
        (
            [700_000],
            [("head", 500_000), ("s1", 100_000), ("s2", 150_000)],
            1_000_000,
            ["s1", "s2"],
            {"head": 2},
        ),
    ],
)
def test_sigma_seq_admission_and_bounded_backfill(
    running_lens: list[int],
    waiting_spec: list[tuple[str, int]],
    budget: int,
    expected_admitted: list[str],
    expected_skips: dict[str, int],
):
    running_reqs = [
        _make_prebuilt_req(f"r{i}", n, 0) for i, n in enumerate(running_lens)
    ]
    running_batch = SimpleNamespace(
        reqs=running_reqs,
        batch_size=lambda: len(running_reqs),
    )
    waiting = _FakeWaitingQueue(
        [_make_prebuilt_req(rid, n, 0) for rid, n in waiting_spec]
    )
    scheduler = SimpleNamespace(max_running_requests=16, waiting_queue=waiting)

    wrapper = make_prebuilt_admit_pacer(
        limit=2,
        max_running_sigma_seq=budget,
        max_backfill_skips=8,
    )
    admitted = wrapper(_fake_get_new_prebuilt_batch, scheduler, running_batch)
    assert [r.rid for r in admitted] == expected_admitted
    assert scheduler.max_running_requests == 16
    assert getattr(scheduler, "_tpu_sigma_skips", {}) == expected_skips


def test_sigma_seq_backfill_stops_after_max_skips_and_admits_health_probe():
    from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX

    running_reqs = [_make_prebuilt_req("r0", 800_000, 0)]
    running_batch = SimpleNamespace(
        reqs=running_reqs,
        batch_size=lambda: len(running_reqs),
    )
    waiting = _FakeWaitingQueue(
        [
            _make_prebuilt_req("head", 400_000, 0),
            _make_prebuilt_req("s1", 50_000, 0),
            _make_prebuilt_req("s2", 50_000, 0),
            _make_prebuilt_req("s3", 50_000, 0),
        ]
    )
    scheduler = SimpleNamespace(max_running_requests=16, waiting_queue=waiting)
    wrapper = make_prebuilt_admit_pacer(
        limit=2, max_running_sigma_seq=1_000_000, max_backfill_skips=2
    )
    # First pass backfills 2 short reqs, hitting max_backfill_skips=2.
    admitted1 = wrapper(_fake_get_new_prebuilt_batch, scheduler, running_batch)
    assert [r.rid for r in admitted1] == ["s1", "s2"]
    assert scheduler._tpu_sigma_skips == {"head": 2}

    # Second pass refuses further backfill (reserving budget for head) even though s3 fits.
    admitted2 = wrapper(_fake_get_new_prebuilt_batch, scheduler, running_batch)
    assert admitted2 == []

    # When only a health-check probe is waiting, it passes unconditionally.
    probe = _make_prebuilt_req(f"{HEALTH_CHECK_RID_PREFIX}_probe-1", 10, 0)
    scheduler.waiting_queue = _FakeWaitingQueue([probe])
    admitted_probe = wrapper(_fake_get_new_prebuilt_batch, scheduler, running_batch)
    assert [r.rid for r in admitted_probe] == [probe.rid]


def test_sigma_seq_prealloc_hysteresis_and_swa_usage_guard():
    dst = _FakeReqList()
    q = _make_fake_prealloc_queue([_make_decode_req("prime", 100_000, session_id="s1")])
    q.scheduler.max_total_num_tokens = 2_000_000
    running_reqs = [_make_prebuilt_req("run", 1_000_000, 0)]
    q.scheduler.running_batch = SimpleNamespace(
        reqs=running_reqs, is_empty=lambda: len(running_reqs) == 0
    )
    # Verify SWA usage via get_kv_token_stats() is also honored by full_usage_cap.
    usage_state = {"full": 0.50, "swa": 0.50}
    q.scheduler.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: SimpleNamespace(
            full_token_usage=usage_state["full"],
            get_kv_token_stats=lambda: (
                0,
                max(usage_state["full"], usage_state["swa"]),
            ),
        )
    )
    q.pre_allocated_token_counts = lambda: (100_000, {})

    wrapper = make_prealloc_inflight_cap(
        16,
        warm_first=True,
        max_cold_inflight=2,
        max_dram_warm_inflight=4,
        max_prealloc_hbm_ratio=0.50,
        max_full_usage=0.85,
        max_running_sigma_seq=1_000_000,
        cold_token_threshold=16384,
    )
    admitted0, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted0] == ["prime"]
    dst.remove_items(admitted0)

    # Pipeline sigma = 1.0M (running) + 0.45M (waiting) = 1.45M >= 1.4M -> pause Tier-1/2.
    # Keep a dummy transfer in dst so HBM/usage gates remain active.
    dst._items.append(_make_decode_req("tx-active", 10_000))
    q.scheduler.waiting_queue.append(_make_prebuilt_req("wait-big", 450_000, 0))
    q.queue._items.extend(
        [
            _make_decode_req("t0", 4_000, session_id="a"),
            _make_decode_req("t1", 102_000, session_id="s1"),
            _make_decode_req("t2", 120_000, session_id="s2"),
        ]
    )
    admitted1, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted1] == ["t0"]
    assert q._tpu_prealloc_state.sigma_prealloc_paused is True

    # Hysteresis: drop running+waiting to 1.30M (between 1.25M and 1.40M) -> stays paused.
    q.scheduler.waiting_queue[:] = [_make_prebuilt_req("wait-mid", 300_000, 0)]
    admitted2, _ = wrapper(_fake_move_preallocated, q, dst)
    assert admitted2 == []

    # Drop running+waiting to 1.20M (<= 1.25M) -> resumes Tier-1/2, unless SWA usage >= 0.85!
    q.scheduler.waiting_queue[:] = [_make_prebuilt_req("wait-low", 200_000, 0)]
    usage_state["swa"] = 0.88
    admitted3, _ = wrapper(_fake_move_preallocated, q, dst)
    assert admitted3 == []

    usage_state["swa"] = 0.50
    admitted4, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted4] == ["t1", "t2"]
    assert q._tpu_prealloc_state.sigma_prealloc_paused is False


@pytest.mark.parametrize(
    (
        "running_tokens",
        "waiting_tokens",
        "dst_tokens",
        "expected_paused",
        "expected_rids",
    ),
    [
        # Healthy 1P2D transfer_queue (2.5M in dst) with running+waiting=1.3M
        # (< 1.4x * 2.0M = 2.8M) and fu=0.45 (< 0.85): MUST NOT pause prealloc.
        (1_000_000, 300_000, 2_500_000, False, ["t0-short", "t1-warm"]),
        # Empty waiting_queue never pauses even with large running + large dst.
        (3_000_000, 0, 2_500_000, False, ["t0-short", "t1-warm"]),
        # running+waiting = 2.9M (>= 1.4x * 2.0M = 2.8M, < 1.6x = 3.2M):
        # pauses Tier-1/2 while letting Tier-0 proceed.
        (1_800_000, 1_100_000, 500_000, True, ["t0-short"]),
        # running+waiting = 3.3M (>= 1.6x * 2.0M = 3.2M): hard-caps Lane C
        # while two-lane Tier-0 bypass stays open (< 0.90 fu, < 0.80 pu).
        (1_800_000, 1_500_000, 500_000, True, ["t0-short"]),
    ],
)
def test_sigma_seq_prealloc_excludes_transfer_queue_dst(
    running_tokens: int,
    waiting_tokens: int,
    dst_tokens: int,
    expected_paused: bool,
    expected_rids: list[str],
):
    """transfer_queue (dst) is bounded by HBM/usage/inflight caps and must not
    trip sigma_prealloc_paused when running + waiting < 1.4x sigma_budget."""
    dst = _FakeReqList()
    q = _make_fake_prealloc_queue(
        [_make_decode_req("prime-s1", 100_000, session_id="s1")]
    )
    q.scheduler.max_total_num_tokens = 5_500_000
    running_reqs = [_make_prebuilt_req("run-0", running_tokens, 0)]
    q.scheduler.running_batch = SimpleNamespace(
        reqs=running_reqs, is_empty=lambda: False
    )
    q.scheduler.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: SimpleNamespace(full_token_usage=0.45)
    )
    q.pre_allocated_token_counts = lambda: (dst_tokens, {})

    wrapper = make_prealloc_inflight_cap(
        24,
        warm_first=True,
        max_cold_inflight=3,
        max_dram_warm_inflight=8,
        max_prealloc_per_step=2,
        max_prealloc_hbm_ratio=0.60,
        max_full_usage=0.85,
        max_running_sigma_seq=2_000_000,
        tier0_bypass_slots=8,
        cold_token_threshold=16384,
    )
    admitted0, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted0] == ["prime-s1"]
    dst.remove_items(admitted0)

    # Seed transfer_queue (dst) with 10 requests totaling dst_tokens.
    for i in range(10):
        dst._items.append(_make_decode_req(f"tx-{i}", dst_tokens // 10))
    if waiting_tokens > 0:
        q.scheduler.waiting_queue.append(
            _make_prebuilt_req("wait-0", waiting_tokens, 0)
        )
    q.queue._items.extend(
        [
            _make_decode_req("t0-short", 6_000, session_id="s0"),
            _make_decode_req("t1-warm", 102_000, session_id="s1"),
        ]
    )
    admitted, _ = wrapper(_fake_move_preallocated, q, dst)
    assert q._tpu_prealloc_state.sigma_prealloc_paused is expected_paused
    assert [dr.req.rid for dr in admitted] == expected_rids


@pytest.mark.parametrize(
    ("inflight_lane_c", "prealloc_tokens", "full_usage", "expected_rids"),
    [
        # Lane C saturated (inflight == 24) with healthy HBM: Tier-0 bypasses up
        # to per_step_cap=2 while Tier-1/2 stay blocked.
        (24, 300_000, 0.70, ["t0-a", "t0-b"]),
        # Lane C HBM hard-capped (>= 0.72 at ratio=0.60): Tier-0 still sails
        # through while Tier-1/2 pause.
        (10, 740_000, 0.75, ["t0-a", "t0-b"]),
        # Active full_usage >= 0.90 pauses Tier-0 bypass too (safety guard).
        (24, 300_000, 0.91, []),
        # Lane C open (< 24, prealloc < 0.50, usage < 0.85): Tier-0 precedes
        # Tier-1/2 within per_step_cap=3.
        (10, 300_000, 0.70, ["t0-a", "t0-b", "t1-warm"]),
    ],
)
def test_two_lane_tier0_bypass_never_locks_out_below_90pct_usage(
    inflight_lane_c: int,
    prealloc_tokens: int,
    full_usage: float,
    expected_rids: list[str],
):
    dst = _FakeReqList()
    q = _make_fake_prealloc_queue(
        [_make_decode_req("prime-s1", 100_000, session_id="s1")]
    )
    q.scheduler.max_total_num_tokens = 1_000_000
    q.scheduler.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: SimpleNamespace(full_token_usage=full_usage)
    )
    q.pre_allocated_token_counts = lambda: (prealloc_tokens, {})

    per_step = 3 if inflight_lane_c == 10 and prealloc_tokens == 300_000 else 2
    wrapper = make_prealloc_inflight_cap(
        24,
        warm_first=True,
        max_cold_inflight=3,
        max_dram_warm_inflight=8,
        max_prealloc_per_step=per_step,
        max_prealloc_hbm_ratio=0.60,
        max_full_usage=0.85,
        tier0_bypass_slots=8,
        cold_token_threshold=16384,
    )
    admitted0, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted0] == ["prime-s1"]
    dst.remove_items(admitted0)

    # Seed Lane-C inflight transfers.
    for i in range(inflight_lane_c):
        dst._items.append(_make_decode_req(f"inflight-{i}", 100_000))

    q.queue._items.extend(
        [
            _make_decode_req("t2-cold", 150_000, session_id="s-cold"),
            _make_decode_req("t1-warm", 102_000, session_id="s1"),
            _make_decode_req("t0-b", 6_000, session_id="s-b"),
            _make_decode_req("t0-a", 4_000, session_id="s-a"),
        ]
    )
    admitted, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted] == expected_rids


def test_two_lane_aging_stays_inside_lane_c_and_tier0_cap_is_bounded():
    dst = _FakeReqList()
    q = _make_fake_prealloc_queue(
        [_make_decode_req("prime-s1", 100_000, session_id="s1")]
    )
    q.scheduler.max_total_num_tokens = 1_000_000
    q.scheduler.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: SimpleNamespace(full_token_usage=0.60)
    )
    q.pre_allocated_token_counts = lambda: (100_000, {})

    wrapper = make_prealloc_inflight_cap(
        4,
        warm_first=True,
        max_cold_inflight=1,
        max_dram_warm_inflight=2,
        tier0_bypass_slots=2,
        cold_token_threshold=16384,
        max_cold_aging_skips=2,
    )
    admitted0, _ = wrapper(_fake_move_preallocated, q, dst)
    dst.remove_items(admitted0)

    # Fill Lane C to its cap (4) so Lane C is closed; aged cold must NOT steal
    # Tier-0's 2 bypass slots, and Tier-0 caps cleanly at 2 in-flight.
    for i in range(4):
        dst._items.append(_make_decode_req(f"lc-{i}", 100_000))

    q.queue._items.extend(
        [
            _make_decode_req("c-aged", 200_000, session_id="s-cold"),
            _make_decode_req("t0-1", 4_000, session_id="a"),
            _make_decode_req("t0-2", 5_000, session_id="b"),
            _make_decode_req("t0-3", 6_000, session_id="c"),
        ]
    )
    # Artificially age c-aged past 2x aging_skips while Lane C is full.
    admitted1, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted1] == ["t0-1", "t0-2"]
    assert q._tpu_prealloc_state.tier0_rids == {"t0-1", "t0-2"}

    # Tier-0 bypass slots are now full (2/2) and Lane C is closed -> t0-3 & c-aged wait.
    q._tpu_prealloc_state.dispatch_count += 10
    admitted2, _ = wrapper(_fake_move_preallocated, q, dst)
    assert admitted2 == []

    # Free 2 Lane-C slots so Lane C reopens (2 open slots left to reach 4+2=6):
    # Tier-0 (t0-3) still precedes aged cold (c-aged), while c-aged promotes
    # ahead of Tier-1 (t1-warm) and total inflight stays strictly bounded at 6.
    dst._items[:] = dst._items[2:]
    q.queue._items.append(_make_decode_req("t1-warm", 102_000, session_id="s1"))
    admitted3, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted3] == ["t0-3", "c-aged"]
    assert len(dst) == 6


def test_deterministic_probe_cache_recheck_cadence_and_scan_cap(monkeypatch):
    import sglang_tpu.hooks.decode_admission_pacing as mod

    probe_calls: list[str] = []

    def _spy_hbm_probe(tree_cache, req):
        probe_calls.append(req.rid)
        return 0

    monkeypatch.setattr(mod, "_probe_hbm_prefix_len", _spy_hbm_probe)

    # 1. Cached RadixKey object is reused without rebuilding.
    req = _make_decode_req("key-test", 1024).req
    tree_core = SimpleNamespace(is_eagle=False)
    k1 = mod._make_aligned_probe_key(tree_core, req, 256)
    k2 = mod._make_aligned_probe_key(tree_core, req, 256)
    assert k1 is k2

    # 2. Occupy the single cold slot so queued cold reqs remain across 9 steps.
    dst = _FakeReqList()
    q = _make_fake_prealloc_queue(
        [_make_decode_req("c-active", 100_000, session_id="s-act")]
    )
    wrapper = make_prealloc_inflight_cap(
        32,
        warm_first=True,
        max_cold_inflight=1,
        max_dram_warm_inflight=4,
        tier0_bypass_slots=4,
        cold_token_threshold=16384,
    )
    admitted0, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted0] == ["c-active"]
    probe_calls.clear()

    # Enqueue 20 heavy cold prompts: step 1 probes at most 16 (_PROBE_MAX_SCAN_ITEMS).
    for i in range(20):
        q.queue._items.append(
            _make_decode_req(f"c-{i}", 100_000 + i, session_id=f"s-{i}")
        )
    wrapper(_fake_move_preallocated, q, dst)
    assert len(probe_calls) == mod._PROBE_MAX_SCAN_ITEMS
    assert probe_calls == [f"c-{i}" for i in range(16)]

    # Step 2 probes only the remaining 4 uncached prompts (the first 16 hit cache!).
    probe_calls.clear()
    wrapper(_fake_move_preallocated, q, dst)
    assert probe_calls == [f"c-{i}" for i in range(16, 20)]

    # Steps 3..8: zero tree probes (all 20 are within the 8-step cache window!).
    probe_calls.clear()
    for _ in range(6):
        wrapper(_fake_move_preallocated, q, dst)
    assert probe_calls == []

    # Step 9 (step 1 + 8): first 16 expire deterministically and re-probe once.
    wrapper(_fake_move_preallocated, q, dst)
    assert len(probe_calls) == mod._PROBE_MAX_SCAN_ITEMS


def test_hook_specs_registers_tier0_bypass_slots():
    specs = hook_specs(
        max_admit_per_step=0,
        max_inflight_prealloc=0,
        prealloc_warm_first=False,
        max_cold_inflight_prealloc=0,
        max_dram_warm_inflight_prealloc=0,
        max_prealloc_per_step=0,
        max_prealloc_hbm_ratio=0.0,
        prealloc_max_full_usage=0.0,
        prealloc_tier0_bypass_slots=8,
    )
    assert len(specs) == 1
    assert specs[0][0].endswith(".move_preallocated")


@pytest.mark.parametrize(
    (
        "dst_len",
        "prealloc_tokens",
        "full_usage",
        "queue_spec",
        "expected_rids",
    ),
    [
        # D2 L42084 scenario: fu=0.86, pu=0.79 on 5.5M HBM (ceilings: fu<=4.95M,
        # pu<=4.40M). Two 285k Tier-0 hits are blocked so fu/pu never blow past
        # 0.90/0.80, while a 6k short Tier-0 turn still sails through.
        (
            18,
            4_345_000,
            0.86,
            [
                ("t0-big-1", 285_000, "hbm"),
                ("t0-big-2", 285_000, "hbm"),
                ("t0-short", 6_000, "short"),
            ],
            ["t0-short"],
        ),
        # D2 L41733 / L42188 scenario: fu=0.88 (4.84M, headroom=110k), pu=0.64.
        # First 95k Tier-0 fits (4.935M<=4.95M); second 95k deferred (5.03M>4.95M),
        # while a 6k short turn fits into slot 0 ahead of the 95k hit.
        (
            11,
            3_520_000,
            0.88,
            [
                ("t0-95k-1", 95_000, "hbm"),
                ("t0-95k-2", 95_000, "hbm"),
                ("t0-short", 6_000, "short"),
            ],
            ["t0-short", "t0-95k-1"],
        ),
        # Lane-C multi-request projection: pu=0.59 (3.245M), hard=0.72 (3.96M).
        # Two 450k Lane-C Tier-1 turns under per_step_cap=2 -> 1st fits (3.695M),
        # 2nd deferred (4.145M > 3.96M) so pu never jumps past hard_ratio.
        (
            10,
            3_245_000,
            0.65,
            [("t1-big-1", 450_000, "dram"), ("t1-big-2", 450_000, "dram")],
            ["t1-big-1"],
        ),
        # Hard Tier-0 prealloc ceiling: at pu=0.80 (4.40M), Tier-0 bypass pauses
        # until transfers drain below 0.80.
        (
            18,
            4_400_000,
            0.82,
            [("t0-short", 6_000, "short")],
            [],
        ),
        # Empty dst never deadlocks even if reported fu/pu exceed ceilings.
        (
            0,
            4_600_000,
            0.92,
            [("t0-big-1", 285_000, "hbm")],
            ["t0-big-1"],
        ),
    ],
)
def test_projected_hbm_blocks_large_tier0_and_multi_req_overshoot(
    monkeypatch,
    dst_len: int,
    prealloc_tokens: int,
    full_usage: float,
    queue_spec: list[tuple[str, int, str]],
    expected_rids: list[str],
):
    import sglang_tpu.hooks.decode_admission_pacing as mod

    hbm_rids = {rid for rid, _, kind in queue_spec if kind == "hbm"}
    monkeypatch.setattr(
        mod,
        "_probe_hbm_prefix_len",
        lambda _tc, req: len(req.origin_input_ids) - 1024 if req.rid in hbm_rids else 0,
    )
    monkeypatch.setattr(
        mod,
        "_resolve_offload_cache",
        lambda _tc: "fake-offload",
    )
    monkeypatch.setattr(
        mod,
        "_probe_host_prefix_len",
        lambda _oc, req: (
            len(req.origin_input_ids) - 1024 if req.rid not in hbm_rids else 0
        ),
    )

    dst = _FakeReqList([_make_decode_req(f"in-{i}", 100_000) for i in range(dst_len)])
    q = _make_fake_prealloc_queue(
        [
            _make_decode_req(rid, length, session_id=f"s-{rid}")
            for rid, length, _ in queue_spec
        ]
    )
    q.scheduler.max_total_num_tokens = 5_500_000
    q.scheduler.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: SimpleNamespace(full_token_usage=full_usage)
    )
    q.pre_allocated_token_counts = lambda: (prealloc_tokens, {})

    wrapper = make_prealloc_inflight_cap(
        24,
        warm_first=True,
        max_cold_inflight=3,
        max_dram_warm_inflight=8,
        max_prealloc_per_step=2,
        max_prealloc_hbm_ratio=0.60,
        max_full_usage=0.85,
        tier0_bypass_slots=8,
        cold_token_threshold=16384,
    )
    admitted, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted] == expected_rids


def test_stale_tier0_probe_reverified_under_hbm_pressure(monkeypatch):
    """A large prompt cached as Tier-0 within _PROBE_RECHECK_INTERVAL must be
    re-probed under HBM pressure (fu >= max_full_usage) so an evicted prefix
    cannot sneak through Tier-0 bypass."""
    import sglang_tpu.hooks.decode_admission_pacing as mod

    hbm_hit = {"big-t0": True}
    probe_calls: list[str] = []

    def _probe_hbm(_tc, req):
        probe_calls.append(req.rid)
        return len(req.origin_input_ids) - 512 if hbm_hit.get(req.rid) else 0

    monkeypatch.setattr(mod, "_probe_hbm_prefix_len", _probe_hbm)

    dst = _FakeReqList([_make_decode_req("in-0", 100_000)])
    q = _make_fake_prealloc_queue(
        [
            _make_decode_req("t0-short-1", 4_000, session_id="a"),
            _make_decode_req("big-t0", 150_000, session_id="b"),
        ]
    )
    q.scheduler.max_total_num_tokens = 5_500_000
    usage = {"fu": 0.50}
    q.scheduler.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: SimpleNamespace(full_token_usage=usage["fu"])
    )
    q.pre_allocated_token_counts = lambda: (500_000, {})

    wrapper = make_prealloc_inflight_cap(
        24,
        warm_first=True,
        max_cold_inflight=3,
        max_dram_warm_inflight=8,
        max_prealloc_per_step=1,
        max_prealloc_hbm_ratio=0.60,
        max_full_usage=0.85,
        tier0_bypass_slots=8,
        cold_token_threshold=16384,
    )
    # Step 1 (healthy HBM): t0-short-1 enters (per_step=1), big-t0 is probed and
    # cached as Tier 0 at probe_step=1.
    admitted1, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted1] == ["t0-short-1"]
    assert q._tpu_prealloc_state.probe_cache["big-t0"] == (0, 1)
    probe_calls.clear()

    # Step 2 (only 1 step later, well inside _PROBE_RECHECK_INTERVAL=8):
    # big-t0 gets evicted from HBM and fu rises to 0.86 (>= 0.85).
    hbm_hit["big-t0"] = False
    usage["fu"] = 0.86
    admitted2, _ = wrapper(_fake_move_preallocated, q, dst)
    assert probe_calls == ["big-t0"]
    assert q._tpu_prealloc_state.probe_cache["big-t0"][0] == 3
    assert admitted2 == []


@pytest.mark.parametrize(
    (
        "scenario",
        "age",
        "dram_busy",
        "full_usage",
        "prealloc_tokens",
        "tier0_flood",
        "expected_rids",
    ),
    [
        # Stage 1: aged 601k Tier-1 promotes ahead of younger shorter Tier-1 turns.
        (
            "tier1_aging_beats_shorter",
            24,
            0,
            0.50,
            500_000,
            False,
            ["t1-601k", "t1-short"],
        ),
        # Stage 2: past 2*aging_skips, 601k Tier-1 gets +1 emergency DRAM-warm slot
        # even when max_dram_warm=1 is currently occupied.
        ("tier1_emergency_plus_one", 48, 1, 0.50, 500_000, False, ["t1-601k"]),
        # Stage 3: continuous Tier-0 flood with per_step_cap=2 shares slot 1 with
        # aged 601k Tier-1 while keeping Tier-0 at slot 0.
        ("tier0_flood_slot_sharing", 24, 0, 0.50, 500_000, True, ["t0-a", "t1-601k"]),
        # Stage 4: high-age (>= max(64, 3*24)=72) overrides soft fu>=0.85 and
        # pu>=0.60 caps as long as projected fu<=0.90 and pu<=0.80.
        ("starvation_override_soft_caps", 72, 1, 0.78, 3_500_000, False, ["t1-601k"]),
        # Stage 4 safety: starvation override STILL obeys projected 0.90 fu ceiling.
        ("starvation_override_respects_90pct_fu", 72, 1, 0.85, 3_500_000, False, []),
    ],
)
def test_tier1_aging_emergency_slot_sharing_and_soft_cap_override(
    monkeypatch,
    scenario: str,
    age: int,
    dram_busy: int,
    full_usage: float,
    prealloc_tokens: int,
    tier0_flood: bool,
    expected_rids: list[str],
):
    """Covers the D1 601k Tier-1 (a752b9f9) 600s starvation failure mode across
    all four deterministic anti-starvation safeguards."""
    import sglang_tpu.hooks.decode_admission_pacing as mod

    monkeypatch.setattr(mod, "_probe_hbm_prefix_len", lambda _tc, _req: 0)
    monkeypatch.setattr(mod, "_resolve_offload_cache", lambda _tc: "fake-offload")
    monkeypatch.setattr(
        mod,
        "_probe_host_prefix_len",
        lambda _oc, req: len(req.origin_input_ids) - 512,
    )

    dst = _FakeReqList([_make_decode_req("in-base", 100_000)])
    q = _make_fake_prealloc_queue([])
    q.scheduler.max_total_num_tokens = 5_500_000
    q.scheduler.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: SimpleNamespace(full_token_usage=full_usage)
    )
    q.pre_allocated_token_counts = lambda: (prealloc_tokens, {})

    wrapper = make_prealloc_inflight_cap(
        24,
        warm_first=True,
        max_cold_inflight=3,
        max_dram_warm_inflight=1,
        max_prealloc_per_step=2,
        max_prealloc_hbm_ratio=0.60,
        max_full_usage=0.85,
        tier0_bypass_slots=8,
        cold_token_threshold=16384,
        max_cold_aging_skips=24,
    )
    # Seed state with t1-601k already waiting at dispatch_count=0.
    state = mod._PreallocOrderState()
    q._tpu_prealloc_state = state
    state.arrival_seq["t1-601k"] = 0
    state.first_seen_dispatch["t1-601k"] = 0
    state.next_arrival = 1
    state.dispatch_count = age
    for i in range(dram_busy):
        rid = f"busy-t1-{i}"
        dst._items.append(_make_decode_req(rid, 100_000))
        state.dram_warm_rids.add(rid)

    items = [_make_decode_req("t1-601k", 601_216, session_id="s-601k")]
    if scenario == "tier1_aging_beats_shorter":
        items.append(_make_decode_req("t1-short", 30_000, session_id="s-short"))
        state.dram_warm_rids.clear()
        # Allow 2 DRAM-warm slots so both t1-601k and t1-short admit in order.
        wrapper = make_prealloc_inflight_cap(
            24,
            warm_first=True,
            max_cold_inflight=3,
            max_dram_warm_inflight=2,
            max_prealloc_per_step=2,
            max_prealloc_hbm_ratio=0.60,
            max_full_usage=0.85,
            tier0_bypass_slots=8,
            cold_token_threshold=16384,
            max_cold_aging_skips=24,
        )
    if tier0_flood:
        items.extend(
            [
                _make_decode_req("t0-a", 4_000, session_id="sa"),
                _make_decode_req("t0-b", 5_000, session_id="sb"),
                _make_decode_req("t0-c", 6_000, session_id="sc"),
            ]
        )
    q.queue._items.extend(items)
    admitted, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted] == expected_rids


@pytest.mark.parametrize(
    ("age", "expected_first"),
    [
        # Below aging_skips: shortest-first for fast TTFT.
        (0, "c-100k"),
        # At/above aging_skips: equal-age wave breaks ties FIFO by arr_seq so
        # the earliest 581k prompt promotes first instead of starving past 600s.
        (24, "c-581k"),
    ],
)
def test_aged_cold_wave_breaks_equal_age_ties_fifo_not_by_length(
    age: int, expected_first: str
):
    import sglang_tpu.hooks.decode_admission_pacing as mod

    dst = _FakeReqList()
    q = _make_fake_prealloc_queue(
        [
            _make_decode_req("c-581k", 581_000, session_id="s1"),
            _make_decode_req("c-293k", 293_000, session_id="s2"),
            _make_decode_req("c-100k", 100_000, session_id="s3"),
        ]
    )
    state = mod._PreallocOrderState()
    q._tpu_prealloc_state = state
    for idx, rid in enumerate(("c-581k", "c-293k", "c-100k")):
        state.arrival_seq[rid] = idx
        state.first_seen_dispatch[rid] = 0
    state.next_arrival = 3
    state.dispatch_count = age

    wrapper = make_prealloc_inflight_cap(
        24,
        warm_first=True,
        max_cold_inflight=1,
        max_dram_warm_inflight=8,
        max_prealloc_per_step=1,
        tier0_bypass_slots=8,
        cold_token_threshold=16384,
        max_cold_aging_skips=24,
    )
    admitted, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted] == [expected_first]


def test_physical_kv_fit_guard_prevents_hol_blocking_and_prunes_aborted(monkeypatch):
    """An aged 600k cold prompt exceeding available+evictable KV (300k) must not
    be placed at slot 0 (which would trigger core's `if not fits: break`),
    allowing fitting Tier-0 HBM-warm (needs <=16k) and 150k Lane-C requests
    behind it to proceed, while aborted requests are cleanly pruned."""
    import sglang_tpu.hooks.decode_admission_pacing as mod
    from sglang.srt.managers.req_types import FINISH_ABORT

    monkeypatch.setattr(
        mod,
        "_probe_hbm_prefix_len",
        lambda _tc, req: (
            len(req.origin_input_ids) - 512 if req.rid == "t0-hbm-400k" else 0
        ),
    )

    dst = _FakeReqList([_make_decode_req("in-0", 100_000)])
    q = _make_fake_prealloc_queue(
        [
            _make_decode_req("c-600k-aged", 600_000, session_id="s-big"),
            _make_decode_req("t0-hbm-400k", 400_000, session_id="s-hbm"),
            _make_decode_req("c-150k-fits", 150_000, session_id="s-fit"),
            _make_decode_req(
                "aborted-req",
                50_000,
                session_id="s-abort",
                finished_reason=FINISH_ABORT("timeout"),
            ),
        ]
    )
    # Physical KV capacity = 200k free + 100k evictable = 300k tokens.
    q.token_to_kv_pool_allocator = SimpleNamespace(
        full_attn_allocator=SimpleNamespace(available_size=lambda: 200_000)
    )
    q.tree_cache = SimpleNamespace(evictable_size=lambda: 100_000)

    state = mod._PreallocOrderState()
    q._tpu_prealloc_state = state
    state.arrival_seq["c-600k-aged"] = 0
    state.first_seen_dispatch["c-600k-aged"] = 0
    state.arrival_seq["aborted-req"] = 1
    state.first_seen_dispatch["aborted-req"] = 0
    state.probe_cache["aborted-req"] = (3, 1)
    state.next_arrival = 2
    state.dispatch_count = 30

    wrapper = make_prealloc_inflight_cap(
        24,
        warm_first=True,
        max_cold_inflight=3,
        max_dram_warm_inflight=8,
        max_prealloc_per_step=2,
        tier0_bypass_slots=8,
        cold_token_threshold=16384,
        max_cold_aging_skips=24,
    )
    admitted, failed = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in failed] == ["aborted-req"]
    assert [dr.req.rid for dr in admitted] == ["t0-hbm-400k", "c-150k-fits"]
    assert "aborted-req" not in state.arrival_seq
    assert "aborted-req" not in state.first_seen_dispatch
    assert "aborted-req" not in state.probe_cache
    assert [dr.req.rid for dr in q.queue.items()] == ["c-600k-aged"]


@pytest.mark.parametrize(
    "decode_active, max_heavy, tier0_bypass, queue_spec, expected_rids",
    [
        # Active decode + heavy_cap=1 (two-lane): only 1 heavy Tier-1 preallocates
        # per step so two 350k pre_alloc+radix_evict+offer_host_prefix never stack.
        (
            True,
            1,
            4,
            [("t1-a", 350_000, "dram"), ("t1-b", 350_000, "dram")],
            ["t1-a"],
        ),
        # Active decode + heavy_cap=1 (two-lane): Tier-0 still fills both slots.
        (
            True,
            1,
            4,
            [("t0-a", 6_000, "short"), ("t0-b", 6_000, "short")],
            ["t0-a", "t0-b"],
        ),
        # Active decode + heavy_cap=1 (two-lane): 1 Tier-0 + 1 heavy Lane-C pack!
        (
            True,
            1,
            4,
            [
                ("t0-a", 6_000, "short"),
                ("t1-a", 350_000, "dram"),
                ("t1-b", 350_000, "dram"),
            ],
            ["t0-a", "t1-a"],
        ),
        # Empty running_batch (cold startup): heavy_cap does NOT throttle drain.
        (
            False,
            1,
            4,
            [("t1-a", 350_000, "dram"), ("t1-b", 350_000, "dram")],
            ["t1-a", "t1-b"],
        ),
        # Single-lane mode + active decode + heavy_cap=1: caps heavy Lane-C to 1.
        (
            True,
            1,
            0,
            [
                ("t0-a", 6_000, "short"),
                ("t1-a", 350_000, "dram"),
                ("t1-b", 350_000, "dram"),
            ],
            ["t0-a", "t1-a"],
        ),
    ],
    ids=[
        "active_decode_caps_two_heavy_to_one",
        "active_decode_allows_two_tier0",
        "active_decode_allows_tier0_plus_one_heavy",
        "idle_decode_drains_two_heavy",
        "single_lane_caps_heavy_to_one",
    ],
)
def test_max_heavy_prealloc_per_step_prevents_double_heavy_stall(
    monkeypatch,
    decode_active: bool,
    max_heavy: int,
    tier0_bypass: int,
    queue_spec: list[tuple[str, int, str]],
    expected_rids: list[str],
):
    import sglang_tpu.hooks.decode_admission_pacing as mod

    monkeypatch.setattr(mod, "_probe_hbm_prefix_len", lambda _tc, _req: 0)
    monkeypatch.setattr(mod, "_resolve_offload_cache", lambda _tc: "fake-offload")
    monkeypatch.setattr(
        mod,
        "_probe_host_prefix_len",
        lambda _oc, req: len(req.origin_input_ids) - 1024,
    )

    dst = _FakeReqList([])
    q = _make_fake_prealloc_queue(
        [
            _make_decode_req(rid, length, session_id=f"s-{rid}")
            for rid, length, _ in queue_spec
        ]
    )
    q.scheduler.running_batch = SimpleNamespace(
        is_empty=lambda: not decode_active,
        reqs=[_make_decode_req("run-0", 10_000).req] if decode_active else [],
    )
    wrapper = make_prealloc_inflight_cap(
        16,
        warm_first=True,
        max_cold_inflight=2,
        max_dram_warm_inflight=6,
        max_prealloc_per_step=2,
        max_heavy_prealloc_per_step=max_heavy,
        tier0_bypass_slots=tier0_bypass,
        cold_token_threshold=16384,
    )
    admitted, _ = wrapper(_fake_move_preallocated, q, dst)
    assert [dr.req.rid for dr in admitted] == expected_rids


@pytest.mark.parametrize(
    "polling_interval, decode_active, retracted_on_next, expected_trace",
    [
        # Active decode, polling_interval=4: step 4 runs move_transferred only;
        # step 5 runs deferred _preallocate_new_requests.
        (
            4,
            True,
            False,
            {
                4: ["resolve", "move_transferred"],
                5: ["resolve", "preallocate"],
                8: ["resolve", "move_transferred"],
            },
        ),
        # Idle decode, polling_interval=4: move_transferred still runs FIRST,
        # followed immediately by _preallocate_new_requests (zero idle delay).
        (
            4,
            False,
            False,
            {
                4: ["resolve", "move_transferred", "preallocate"],
                8: ["resolve", "move_transferred", "preallocate"],
            },
        ),
        # polling_interval=1: runs move_transferred then preallocate every step.
        (
            1,
            True,
            False,
            {
                1: ["resolve", "move_transferred", "preallocate"],
                2: ["resolve", "move_transferred", "preallocate"],
            },
        ),
        # Retraction arriving before deferred step 5 suppresses preallocate cleanly.
        (
            4,
            True,
            True,
            {
                4: ["resolve", "move_transferred"],
                5: ["resolve"],
            },
        ),
    ],
    ids=[
        "active_decode_staggers_prealloc_to_next_step",
        "idle_decode_runs_transferred_before_prealloc_immediately",
        "polling_interval_1_runs_transferred_then_prealloc",
        "retracted_queue_blocks_deferred_prealloc",
    ],
)
def test_stagger_decode_prealloc_runs_move_transferred_first_and_separates_steps(
    monkeypatch,
    polling_interval: int,
    decode_active: bool,
    retracted_on_next: bool,
    expected_trace: dict[int, list[str]],
):
    from sglang.srt import runtime_context
    from sglang_tpu.hooks.decode_admission_pacing import (
        make_stagger_decode_prealloc_hook,
    )

    monkeypatch.setattr(
        runtime_context,
        "get_disagg",
        lambda: SimpleNamespace(disaggregation_decode_host_receive_threshold=1),
    )

    hook = make_stagger_decode_prealloc_hook()
    step_events: dict[int, list[str]] = {}
    cur_step = [0]

    retracted: list[object] = []

    class _FakeScheduler:
        enable_hisparse = False
        polling_count = 0

        def __init__(self):
            self.polling_interval = polling_interval
            self.running_batch = SimpleNamespace(is_empty=lambda: not decode_active)
            self.disagg_decode_prealloc_queue = SimpleNamespace(
                retracted_queue=retracted
            )

        def _preallocate_new_requests(self):
            step_events[cur_step[0]].append("preallocate")

    sched = _FakeScheduler()

    def _orig_process_decode_queue(self, defer_prealloc: bool = False) -> bool:
        step_events[cur_step[0]].append("resolve")
        self.polling_count = (self.polling_count + 1) % self.polling_interval
        prealloc_deferred = False
        if self.polling_count % self.polling_interval == 0:
            if len(self.disagg_decode_prealloc_queue.retracted_queue) == 0:
                if defer_prealloc:
                    prealloc_deferred = True
                else:
                    self._preallocate_new_requests()
            step_events[cur_step[0]].append("move_transferred")
        return prealloc_deferred

    for step in range(1, max(expected_trace) + 1):
        cur_step[0] = step
        step_events[step] = []
        if retracted_on_next and step == 5:
            retracted.append("r")
        ret = hook(_orig_process_decode_queue, sched, defer_prealloc=False)
        assert ret is False

    for step, expected in expected_trace.items():
        assert step_events[step] == expected


def test_four_phase_decode_queue_staggering_has_zero_collisions(monkeypatch):
    """Across 128 active decode steps with polling_interval=4, cadence=64,
    stage_cadence=8, and unpin_cadence=16, none of the 5 control-plane phases
    (move_transferred, move_preallocated, victim_admit, victim_finish,
    unpin_settled_host_offers) ever collide in the same decode step."""
    from sglang.srt import runtime_context
    from sglang_tpu.disaggregation.decode_dram_offload import (
        decode_dram_victim_receiver,
        dram_offload_hooks,
    )
    from sglang_tpu.disaggregation.decode_dram_offload.decode_dram_prefix_offerer import (
        DecodeDramPrefixOfferer,
    )
    from sglang_tpu.disaggregation.decode_dram_offload.dram_offload_hooks import (
        DecodeDramOffloadExtension,
    )
    from sglang_tpu.hooks.decode_admission_pacing import (
        make_stagger_decode_prealloc_hook,
    )

    monkeypatch.setattr(
        runtime_context,
        "get_disagg",
        lambda: SimpleNamespace(disaggregation_decode_host_receive_threshold=1),
    )

    per_step_ops: list[list[str]] = []
    cur_ops: list[str] = []

    class _FakeCtx:
        channel = SimpleNamespace(
            drain_host_reads=lambda: None,
            host_prefix_pending=lambda _r: False,
            release_prefix_offer=lambda _r: None,
        )
        cache = SimpleNamespace()
        page_size = 256
        host_pool = None
        swa_host_pool = None
        window_tokens = 0
        lockstep = SimpleNamespace()

    transfer_q = SimpleNamespace(
        tree_cache="tree",
        queue=SimpleNamespace(items=lambda: []),
        _deferred_releases={},
        scheduler=None,
    )
    source = DecodeDramPrefixOfferer(_FakeCtx(), transfer_q)
    source.unpin_settled_host_offers = lambda: (
        cur_ops.append("settle_unpin"),
        source._released.clear(),
    )
    receiver = decode_dram_victim_receiver.DecodeDramVictimReceiver(_FakeCtx())
    receiver._landings[("p", 1)] = object()
    receiver._admit_agreed_pushes = lambda max_admit=1: cur_ops.append("victim_admit")
    receiver.finish_agreed_landings = lambda max_finish=1: cur_ops.append(
        "victim_finish"
    )
    extension = DecodeDramOffloadExtension(source=source, landing=receiver)

    class _Sched:
        enable_hisparse = False
        polling_count = 0
        polling_interval = 4
        running_batch = SimpleNamespace(is_empty=lambda: False)
        disagg_decode_prealloc_queue = SimpleNamespace(retracted_queue=[])

        def _preallocate_new_requests(self):
            cur_ops.append("move_preallocated")

    sched = _Sched()
    transfer_q.scheduler = sched
    stagger = make_stagger_decode_prealloc_hook()

    def _orig_pdq(self, defer_prealloc: bool = False) -> bool:
        dram_offload_hooks._resolve_deferred_releases(lambda _q: None, transfer_q)
        self.polling_count = (self.polling_count + 1) % self.polling_interval
        deferred = False
        if self.polling_count % self.polling_interval == 0:
            deferred = defer_prealloc
            cur_ops.append("move_transferred")
            # Simulate a request departing transfer_queue on every polling step
            # so settle_offers constantly wants to run its Gloo barrier!
            source._released.add(len(per_step_ops))
        return deferred

    monkeypatch.setattr(dram_offload_hooks, "_extension", lambda _tc: extension)

    for _ in range(128):
        cur_ops = []
        assert stagger(_orig_pdq, sched, defer_prealloc=False) is False
        assert len(cur_ops) <= 1, (
            f"Collision at step {len(per_step_ops) + 1}: {cur_ops}"
        )
        per_step_ops.append(cur_ops)

    all_ops = [op for ops in per_step_ops for op in ops]
    assert all_ops.count("move_transferred") == 32
    assert all_ops.count("move_preallocated") == 31
    assert all_ops.count("victim_admit") == 2
    assert all_ops.count("victim_finish") == 16
    assert all_ops.count("settle_unpin") >= 31


def test_defer_decode_prealloc_default_off_registers_zero_hooks():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.hooks import _collect_runtime_hooks

    assert tpu_envs.SGLANG_TPU_DECODE_DEFER_PREALLOC.get() is False
    assert hook_specs() == []
    targets = {target for target, _, _ in _collect_runtime_hooks()}
    assert (
        "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin.process_decode_queue"
        not in targets
    )
    assert (
        "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin._preallocate_new_requests"
        not in targets
    )


def test_defer_decode_prealloc_registration_and_mutual_exclusion():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.hooks import _collect_runtime_hooks

    with tpu_envs.SGLANG_TPU_DECODE_DEFER_PREALLOC.override(True):
        specs = hook_specs()
        assert len(specs) == 2
        assert {t.rsplit(".", 1)[-1] for t, _, _ in specs} == {
            "process_decode_queue",
            "_preallocate_new_requests",
        }
        assert all(ht is HookType.AROUND for _, _, ht in specs)

        runtime_targets = {target for target, _, _ in _collect_runtime_hooks()}
        assert (
            "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin.process_decode_queue"
            in runtime_targets
        )
        assert (
            "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin._preallocate_new_requests"
            in runtime_targets
        )

    with pytest.raises(ValueError, match="mutually exclusive"):
        hook_specs(stagger_decode_prealloc=True, defer_decode_prealloc=True)

    with (
        tpu_envs.SGLANG_TPU_DECODE_STAGGER_PREALLOC.override(True),
        tpu_envs.SGLANG_TPU_DECODE_DEFER_PREALLOC.override(True),
        pytest.raises(ValueError, match="mutually exclusive"),
    ):
        hook_specs()


@pytest.mark.parametrize(
    ("polling_interval", "polling_count", "retracted", "expected_ret", "expected_ops"),
    [
        # Polling step, no retractions: defers prealloc and runs move_transferred.
        (4, 3, [], True, ["move_transferred"]),
        # Non-polling step: skips both and returns False.
        (4, 0, [], False, []),
        # Polling step with retracted requests: runs move_transferred only, returns False.
        (4, 3, ["retracted-req"], False, ["move_transferred"]),
    ],
    ids=[
        "polling_step_defers_prealloc",
        "non_polling_step_returns_false",
        "retracted_queue_returns_false",
    ],
)
def test_defer_decode_prealloc_overlap_pp1_returns_due_status(
    monkeypatch,
    polling_interval: int,
    polling_count: int,
    retracted: list[str],
    expected_ret: bool,
    expected_ops: list[str],
):
    from sglang.srt import runtime_context
    from sglang.srt.disaggregation import decode as decode_mod
    from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
    from sglang_tpu.hooks.decode_admission_pacing import (
        make_defer_decode_prealloc_hook,
    )

    fake_disagg = lambda: SimpleNamespace(
        disaggregation_decode_host_receive_threshold=1,
        disaggregation_decode_enable_offload_kvcache=False,
        disaggregation_decode_polling_interval=polling_interval,
    )
    monkeypatch.setattr(runtime_context, "get_disagg", fake_disagg)
    monkeypatch.setattr(decode_mod, "get_disagg", fake_disagg)
    monkeypatch.setattr(
        runtime_context,
        "get_parallel",
        lambda: SimpleNamespace(pp_size=1),
    )

    ops: list[str] = []
    observed_defer_args: list[bool] = []
    real_pdq = SchedulerDisaggregationDecodeMixin.process_decode_queue

    def _spy_pdq(self, defer_prealloc: bool = False) -> bool:
        observed_defer_args.append(defer_prealloc)
        return real_pdq(self, defer_prealloc=defer_prealloc)

    sched = SimpleNamespace(
        enable_overlap=True,
        enable_hisparse=False,
        enable_decode_hicache=False,
        scheduler_stage_metrics=None,
        tree_cache=SimpleNamespace(linker=None),
        polling_count=polling_count,
        polling_interval=polling_interval,
        waiting_queue=[],
        disagg_decode_prealloc_queue=SimpleNamespace(
            retracted_queue=retracted,
            publish_pending_destinations=lambda: None,
            move_resumed=lambda _wq: None,
        ),
        disagg_decode_transfer_queue=SimpleNamespace(
            resolve_deferred_releases=lambda: None,
            publish_pending_metadata=lambda: None,
            move_transferred=lambda _wq: (ops.append("move_transferred"), [])[1],
        ),
        _preallocate_new_requests=lambda: ops.append("preallocate"),
    )

    hook = make_defer_decode_prealloc_hook()
    ret = hook(_spy_pdq, sched, defer_prealloc=False)
    assert observed_defer_args == [True]
    assert ret is expected_ret
    assert ops == expected_ops


@pytest.mark.parametrize(
    (
        "caller_defer",
        "enable_overlap",
        "pp_size",
        "enable_hisparse",
        "host_receive_threshold",
        "expected_defer_arg",
    ),
    [
        # Already deferred by caller -> pass through True unchanged.
        (True, True, 1, False, 1, True),
        # Non-overlap mode (event_loop_normal_disagg_decode ignores return value) -> False.
        (False, False, 1, False, 1, False),
        # PP > 1 (event_loop_pp_disagg_decode) -> False.
        (False, True, 2, False, 1, False),
        # HiSparse enabled -> False.
        (False, True, 1, True, 1, False),
        # Host receive threshold != 1 -> False.
        (False, True, 1, False, 0.5, False),
    ],
    ids=[
        "caller_already_deferred",
        "non_overlap_falls_back",
        "pp_gt_1_falls_back",
        "hisparse_falls_back",
        "host_receive_threshold_falls_back",
    ],
)
def test_defer_decode_prealloc_safety_guards_fallback(
    monkeypatch,
    caller_defer: bool,
    enable_overlap: bool,
    pp_size: int,
    enable_hisparse: bool,
    host_receive_threshold: float,
    expected_defer_arg: bool,
):
    from sglang.srt import runtime_context
    from sglang_tpu.hooks.decode_admission_pacing import (
        make_defer_decode_prealloc_hook,
    )

    monkeypatch.setattr(
        runtime_context,
        "get_disagg",
        lambda: SimpleNamespace(
            disaggregation_decode_host_receive_threshold=host_receive_threshold
        ),
    )
    monkeypatch.setattr(
        runtime_context,
        "get_parallel",
        lambda: SimpleNamespace(pp_size=pp_size),
    )

    seen_defer: list[bool] = []
    preallocated: list[bool] = []

    def _orig_pdq(self, defer_prealloc: bool = False) -> bool:
        seen_defer.append(defer_prealloc)
        if not defer_prealloc:
            preallocated.append(True)
            return False
        return True

    sched = SimpleNamespace(
        enable_overlap=enable_overlap,
        enable_hisparse=enable_hisparse,
    )
    hook = make_defer_decode_prealloc_hook()
    ret = hook(_orig_pdq, sched, defer_prealloc=caller_defer)
    assert seen_defer == [expected_defer_arg]
    assert ret is expected_defer_arg
    assert preallocated == ([] if expected_defer_arg else [True])


def test_defer_decode_prealloc_end_to_end_overlap_ordering_and_kv_free_fence(
    monkeypatch,
):
    """End-to-end ordering + real KVFreeFence test over the real
    ``event_loop_overlap_disagg_decode`` and ``process_decode_queue`` methods:
    1. ``move_transferred`` runs before ``run_batch``.
    2. ``_preallocate_new_requests`` runs AFTER ``run_batch`` and BEFORE
       ``kv_free_fence.on_forward_launched``.
    3. Fast-path prealloc holds recently freed pages at tag N and allocates
       free pages with zero device sync, releasing tag-N pages on
       ``on_forward_done``.
    4. High-pressure eviction inside deferred prealloc safely synchronizes
       and releases tag-N pages via ``launched_pending_batch()`` without
       failing allocation or violating ``on_forward_launched`` /
       ``on_forward_done`` invariants.
    5. Idle steps (``batch is None``) still run deferred prealloc immediately.
    """
    from types import MethodType

    import torch

    from sglang.srt import runtime_context
    from sglang.srt.disaggregation import decode as decode_mod
    from sglang.srt.disaggregation.decode import (
        SchedulerDisaggregationDecodeMixin,
        alloc_for_decode_prealloc,
    )
    from sglang.srt.managers.schedule_batch import ReqKvInfo
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
    from sglang_tpu.hooks.decode_admission_pacing import (
        make_defer_decode_prealloc_hook,
        make_defer_prealloc_fence_hook,
    )
    from sglang_tpu.kv_free_fence import install_kv_free_fence

    fake_disagg = lambda: SimpleNamespace(
        disaggregation_decode_host_receive_threshold=1,
        disaggregation_decode_enable_offload_kvcache=False,
        disaggregation_decode_polling_interval=2,
    )
    monkeypatch.setattr(runtime_context, "get_disagg", fake_disagg)
    monkeypatch.setattr(decode_mod, "get_disagg", fake_disagg)
    monkeypatch.setattr(
        runtime_context,
        "get_parallel",
        lambda: SimpleNamespace(pp_size=1),
    )

    page = 4
    num_pages = 4
    sync_log: list[str] = []
    allocator = TpuPagedTokenToKVPoolAllocator(
        size=num_pages * page,
        page_size=page,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=None,
        need_sort=False,
    )
    fence = install_kv_free_fence(
        allocator,
        synchronize_device=lambda: sync_log.append("device_sync"),
        spec_algorithm=SpeculativeAlgorithm.NONE,
        copies_draft_tail=False,
    )
    storage = kv_storage_of(
        ReqToTokenPool(
            size=4,
            max_context_len=num_pages * page,
            device="cpu",
            enable_memory_saver=False,
        ),
        allocator,
    )

    def _pages_of(locs: torch.Tensor) -> set[int]:
        return set((locs[::page] // page).tolist())

    def _do_prealloc(n_pages: int) -> torch.Tensor | None:
        return alloc_for_decode_prealloc(
            storage,
            allocator,
            req=SimpleNamespace(kv=ReqKvInfo()),
            fill_len=n_pages * page,
            delta_len=n_pages * page,
            prefix_len=0,
            total_prefix_len=0,
            prefix_indices=None,
            uses_swa_tail=False,
            window_tails={},
        )

    # Pre-allocate 2 pages owned by active / recently finished requests.
    held_fast_locs = allocator.alloc(page)
    held_pressure_locs = allocator.alloc(page)
    assert held_fast_locs is not None and held_pressure_locs is not None

    step_traces: dict[int, list[str]] = {}
    prealloc_allocs: dict[int, torch.Tensor | None] = {}
    # 5 iterations:
    # 1: non-polling, active batch -> forward 1 launched
    # 2: polling, active batch -> fast-path deferred prealloc (frees 1 page
    #    held at tag 2, allocates 1 free page without device sync)
    # 3: non-polling, active batch -> processes forward 2 -> releases tag-2 page
    # 4: polling, active batch -> pressure deferred prealloc (frees 1 page held
    #    at tag 4, allocates 3 pages requiring tag-4 page -> device syncs & succeeds!)
    # 5: non-polling, idle (batch=None) -> processes forward 4 cleanly
    # 6: polling, idle (batch=None) -> deferred prealloc runs in else branch
    total_steps = 6
    idle_steps = {5, 6}
    step_num = [0]

    defer_hook = make_defer_decode_prealloc_hook()
    fence_hook = make_defer_prealloc_fence_hook()
    orig_pdq = SchedulerDisaggregationDecodeMixin.process_decode_queue

    # Instrument fence lifecycle methods to record exact ordering while
    # invoking the real KVFreeFence implementation.
    orig_on_formed = fence.on_batch_formed
    orig_on_launched = fence.on_forward_launched
    orig_on_done = fence.on_forward_done

    def _traced_on_formed():
        step_traces[step_num[0]].append("on_batch_formed")
        return orig_on_formed()

    def _traced_on_launched(res):
        step_traces[step_num[0]].append("on_forward_launched")
        return orig_on_launched(res)

    def _traced_on_done(res):
        step_traces[step_num[0]].append("on_forward_done")
        return orig_on_done(res)

    fence.on_batch_formed = _traced_on_formed
    fence.on_forward_launched = _traced_on_launched
    fence.on_forward_done = _traced_on_done

    class _FakeBatch:
        def __init__(self, step: int) -> None:
            self.step = step

        def copy(self):
            return self

    class _FakeScheduler:
        enable_overlap = True
        enable_hisparse = False
        enable_decode_hicache = False
        scheduler_stage_metrics = None
        gracefully_exit = False
        chunked_req = None
        running_batch = None
        pause_state = SimpleNamespace(paused=False)
        tree_cache = SimpleNamespace(linker=None)
        waiting_queue: list[object] = []
        kv_free_fence = fence
        ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req=None: batch
        )
        invariant_checker = SimpleNamespace(run=lambda _phase, _batch: None)

        def __init__(self) -> None:
            self.disagg_decode_prealloc_queue = SimpleNamespace(
                retracted_queue=[],
                prefetch_prefill_dp_rank_queries=lambda: None,
                publish_pending_destinations=lambda: None,
                move_resumed=lambda _wq: None,
            )
            self.disagg_decode_transfer_queue = SimpleNamespace(
                staging_handler=None,
                resolve_deferred_releases=lambda: None,
                publish_pending_metadata=lambda: None,
                move_transferred=self._move_transferred,
            )

        def _move_transferred(self, _wq):
            step_traces[step_num[0]].append("move_transferred")
            return []

        def increment_scheduler_iterations(self):
            step_num[0] += 1
            step_traces[step_num[0]] = []

        def ingest_requests(self):
            pass

        def should_process_last_batch_early(self, _last_batch):
            return False

        def get_next_disagg_decode_batch_to_run(self, running_batch=None):
            step_traces[step_num[0]].append("get_next_batch")
            b = None if step_num[0] in idle_steps else _FakeBatch(step_num[0])
            return SimpleNamespace(running_batch=b, batch_to_run=b)

        def _flush_staging_scatters(self):
            pass

        def _apply_war_barrier(self):
            pass

        def run_batch(self, batch):
            step_traces[step_num[0]].append(f"run_batch:{batch.step}")
            return SimpleNamespace(
                step=batch.step,
                copy_done=SimpleNamespace(
                    query=lambda: False,
                    synchronize=lambda: None,
                ),
            )

        def _raw_preallocate(self):
            s = step_num[0]
            step_traces[s].append(f"preallocate:{s}")
            if s == 2:
                # Fast path: evict 1 recently written page (held at tag 2),
                # allocate 1 from free_pages without any device sync.
                allocator.free(held_fast_locs)
                assert allocator.held_pages.num_pages == 1
                locs = _do_prealloc(1)
                assert locs is not None
                assert not (_pages_of(locs) & _pages_of(held_fast_locs))
                assert sync_log == []
                prealloc_allocs[s] = locs
                # Free the allocated page once forward 2 retires in step 3
                # by keeping track of it on self.
                self._step2_locs = locs
            elif s == 4:
                # High-pressure path: free step2's page (held at tag 4) +
                # held_pressure_locs (held at tag 4), then demand all 4 pages
                # -> requires releasing tag-4 pages via launched_pending_batch!
                allocator.free(self._step2_locs)
                allocator.free(held_pressure_locs)
                assert allocator.held_pages.num_pages >= 2
                locs = _do_prealloc(num_pages)
                assert locs is not None
                assert _pages_of(held_pressure_locs) <= _pages_of(locs)
                assert sync_log == ["device_sync"]
                prealloc_allocs[s] = locs
                allocator.free(locs)
            elif s == 6:
                # Idle deferred prealloc (batch is None).
                locs = _do_prealloc(1)
                assert locs is not None
                prealloc_allocs[s] = locs
                allocator.free(locs)

        def _preallocate_new_requests(self):
            return fence_hook(lambda s: s._raw_preallocate(), self)

        def process_decode_queue(self, defer_prealloc: bool = False) -> bool:
            return defer_hook(orig_pdq, self, defer_prealloc=defer_prealloc)

        def process_batch_result(self, batch, result):
            step_traces[step_num[0]].append(f"process_result:{batch.step}")
            self.kv_free_fence.on_forward_done(result)

        def launch_batch_sample_if_needed(self, _res, _batch):
            if step_num[0] >= total_steps:
                self.gracefully_exit = True

        def on_idle(self):
            step_traces[step_num[0]].append("on_idle")

    sched = _FakeScheduler()
    sched.event_loop_overlap_disagg_decode = MethodType(
        SchedulerDisaggregationDecodeMixin.event_loop_overlap_disagg_decode,
        sched,
    )
    sched.event_loop_overlap_disagg_decode()

    # Step 2 (polling, active): move_transferred precedes run_batch, and
    # preallocate runs strictly AFTER run_batch and BEFORE on_forward_launched.
    assert step_traces[2] == [
        "move_transferred",
        "get_next_batch",
        "on_batch_formed",
        "run_batch:2",
        "preallocate:2",
        "on_forward_launched",
        "process_result:1",
        "on_forward_done",
    ]
    # Step 3 retired forward 2 (releasing tag-2 held page).
    assert "on_forward_done" in step_traces[3]
    # Step 4 (polling, high-pressure eviction): same exact ordering, device sync
    # released tag-4 pages cleanly, and on_forward_launched + step 5's
    # on_forward_done completed with zero fence errors.
    assert step_traces[4] == [
        "move_transferred",
        "get_next_batch",
        "on_batch_formed",
        "run_batch:4",
        "preallocate:4",
        "on_forward_launched",
        "process_result:3",
        "on_forward_done",
    ]
    assert step_traces[5] == [
        "get_next_batch",
        "process_result:4",
        "on_forward_done",
    ]
    # Step 6 (polling, idle): deferred prealloc still runs in the else branch.
    assert step_traces[6] == [
        "move_transferred",
        "get_next_batch",
        "preallocate:6",
        "on_idle",
    ]
    assert allocator.held_pages.num_pages == 0
    assert fence._in_flight == type(fence._in_flight)()


def test_defer_decode_prealloc_excluded_from_compile_cache_key():
    from sglang_tpu import compile_cache
    from sglang_tpu.envs import envs as tpu_envs

    with tpu_envs.SGLANG_TPU_DECODE_DEFER_PREALLOC.override(False):
        digest_off = compile_cache.tpu_kernel_inputs_digest()
    with tpu_envs.SGLANG_TPU_DECODE_DEFER_PREALLOC.override(True):
        digest_on = compile_cache.tpu_kernel_inputs_digest()
    assert digest_on == digest_off
