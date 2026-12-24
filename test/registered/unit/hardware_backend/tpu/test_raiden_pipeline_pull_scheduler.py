# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Raiden pipeline WSPT pull scheduling, single-writer pull pump,
and non-zero TP rank TwinBook non-blocking admission."""

from __future__ import annotations

import concurrent.futures
import importlib.util
import pathlib
import threading
import time

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.disaggregation.raiden.host_pool import StagingAdmission
from sglang_tpu.disaggregation.raiden.pull_scheduler import (
    PullCandidate,
    is_candidate_aged,
    select_next_wspt_candidate,
    wspt_score,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _load_sibling(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(
        name, pathlib.Path(__file__).with_name(filename)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


overlap_mod = _load_sibling(
    "raiden_pipeline_overlap_for_pull_sched", "test_raiden_pipeline_overlap.py"
)
swa_mod = _load_sibling(
    "raiden_pipeline_swa_for_pull_sched", "test_raiden_pipeline_swa.py"
)


# ---------------------------------------------------------------------------
# 1. Pure StagingAdmission helpers (validate_transfer / has_capacity)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "should_raise"),
    [
        ({"pages": 8, "swa_pages": 2}, False),
        ({"pages": 9, "swa_pages": 0}, True),
        ({"pages": 4, "swa_pages": 3}, True),
        ({"pages": 4, "state_pages": 2}, True),
        ({"pages": 4, "draft_pages": 2}, True),
    ],
)
def test_staging_admission_validate_and_has_capacity(kwargs, should_raise):
    gate = StagingAdmission(
        capacity=8,
        swa_capacity=2,
        state_capacity=1,
        draft_capacity=1,
        max_in_flight=1,
    )
    if should_raise:
        with pytest.raises(ValueError):
            gate.validate_transfer("k", **kwargs)
        assert not gate.has_capacity(**kwargs)
    else:
        gate.validate_transfer("k", **kwargs)
        assert gate.has_capacity(**kwargs)
    # has_capacity must never latch _waiting.
    assert gate.waiting is None
    assert gate.admit("first", 4)
    assert not gate.has_capacity(4)
    assert gate.waiting is None


# ---------------------------------------------------------------------------
# 2. Pure Smith's rule (WSPT) + aging candidate selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("candidates", "now", "aging_factor", "expected_room", "expected_aged"),
    [
        # Warm 1-part room (580k tok held = 2265 pages, 9 pages to pull)
        # strictly beats cold 46-part room (738k tok = 2882 pages, 46 parts).
        (
            [
                PullCandidate(
                    room=100,
                    kind="part",
                    index=1,
                    p0_held_pages=2882,
                    remaining_transfers=45,
                    remaining_pages=2818,
                    total_transfers=46,
                    closing_ready=True,
                    first_ready_at=10.0,
                    deadline=70.0,
                ),
                PullCandidate(
                    room=200,
                    kind="closing",
                    index=None,
                    p0_held_pages=2265,
                    remaining_transfers=1,
                    remaining_pages=9,
                    total_transfers=1,
                    closing_ready=True,
                    first_ready_at=10.1,
                    deadline=70.1,
                ),
            ],
            10.2,
            2.0,
            200,
            False,
        ),
        # Nearly-finished 738k cold room (2 parts left) beats tiny 32k warm room
        # because freeing 2882 pages in 2 parts yields higher HBM/unit-cost.
        (
            [
                PullCandidate(
                    room=100,
                    kind="part",
                    index=44,
                    p0_held_pages=2882,
                    remaining_transfers=2,
                    remaining_pages=128,
                    total_transfers=46,
                    closing_ready=True,
                    first_ready_at=10.0,
                    deadline=70.0,
                ),
                PullCandidate(
                    room=201,
                    kind="closing",
                    index=None,
                    p0_held_pages=128,
                    remaining_transfers=1,
                    remaining_pages=8,
                    total_transfers=1,
                    closing_ready=True,
                    first_ready_at=10.5,
                    deadline=70.5,
                ),
            ],
            10.6,
            2.0,
            100,
            False,
        ),
        # Closing-ready room beats an early-part-only room still computing on P0.
        (
            [
                PullCandidate(
                    room=101,
                    kind="part",
                    index=0,
                    p0_held_pages=4000,
                    remaining_transfers=2,
                    remaining_pages=64,
                    total_transfers=2,
                    closing_ready=False,
                    first_ready_at=10.0,
                    deadline=70.0,
                ),
                PullCandidate(
                    room=202,
                    kind="closing",
                    index=None,
                    p0_held_pages=500,
                    remaining_transfers=1,
                    remaining_pages=16,
                    total_transfers=1,
                    closing_ready=True,
                    first_ready_at=10.1,
                    deadline=70.1,
                ),
            ],
            10.2,
            2.0,
            202,
            False,
        ),
        # Aging promotion: once cold room waits >= aging_factor * total_parts * 45ms,
        # it is promoted ahead of incoming high-score warm rooms.
        (
            [
                PullCandidate(
                    room=100,
                    kind="part",
                    index=5,
                    p0_held_pages=2882,
                    remaining_transfers=18,
                    remaining_pages=2304,
                    total_transfers=23,
                    closing_ready=True,
                    first_ready_at=10.0,
                    deadline=70.0,
                ),
                PullCandidate(
                    room=203,
                    kind="closing",
                    index=None,
                    p0_held_pages=2265,
                    remaining_transfers=1,
                    remaining_pages=9,
                    total_transfers=1,
                    closing_ready=True,
                    first_ready_at=12.4,
                    deadline=72.4,
                ),
            ],
            12.5,  # 2.5s >= 2.0 * 23 * 0.045s (2.07s)
            2.0,
            100,
            True,
        ),
        # Deadline guard promotes even when aging_factor == 0.
        (
            [
                PullCandidate(
                    room=100,
                    kind="part",
                    index=1,
                    p0_held_pages=100,
                    remaining_transfers=20,
                    remaining_pages=1280,
                    total_transfers=21,
                    closing_ready=True,
                    first_ready_at=10.0,
                    deadline=65.0,
                ),
                PullCandidate(
                    room=204,
                    kind="closing",
                    index=None,
                    p0_held_pages=3000,
                    remaining_transfers=1,
                    remaining_pages=4,
                    total_transfers=1,
                    closing_ready=True,
                    first_ready_at=54.0,
                    deadline=114.0,
                ),
            ],
            55.0,  # 10s left <= 15s deadline margin
            0.0,
            100,
            True,
        ),
    ],
)
def test_wspt_candidate_selection(
    candidates, now, aging_factor, expected_room, expected_aged
):
    chosen, was_aged = select_next_wspt_candidate(
        candidates,
        now=now,
        rpc_equiv_pages=64,
        aging_factor=aging_factor,
        timeout_s=60.0,
    )
    assert chosen is not None
    assert chosen.room == expected_room
    assert was_aged is expected_aged
    assert wspt_score(chosen, rpc_equiv_pages=64) > 0.0
    assert (
        is_candidate_aged(chosen, now=now, aging_factor=aging_factor, timeout_s=60.0)
        is expected_aged
    )


# ---------------------------------------------------------------------------
# 3. End-to-end WSPT vs FIFO interleaving under MAX_INFLIGHT_PULLS=1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("schedule", "expect_interleave"),
    [
        ("wspt", True),
        ("fifo", False),
    ],
)
def test_wspt_interleaves_warm_closing_between_cold_parts(schedule, expect_interleave):
    world = overlap_mod.build_world(stage_parts=False)
    d = world.decode
    d.early_parts = False
    d.pull_schedule = schedule
    d.admission = StagingAdmission(4 * d.max_blocks, max_in_flight=1)
    for s in world.stages:
        s.early_parts = False

    # Hold native completions manually so only 1 transfer lands per step.
    landed_queue = []

    def manual_client(unit):
        base = world.controller.client(unit)

        def deferred_coord(**kwargs):
            # Record transfer without immediately putting it on engine.received.
            world.controller.transfers.append(kwargs)
            req_id = kwargs["req_id"]
            sources = {u.data_replica_idx for u in kwargs["src_units"]}
            assert set(world.controller.registered[req_id]) == sources, req_id
            landed_queue.append(req_id)
            return True

        base.coordinate_transfer = deferred_coord
        return base

    d.client_type = manual_client
    d._thread_clients = threading.local()

    cold_room = 1001
    warm_room = 2002

    # Register cold room (4 parts of 4 pages + 2 closing pages = 18 pages, prefix=0).
    d.register_decode(
        cold_room, list(range(100, 118)), [200, 201], None, world.infos, prefix_len=0
    )
    world.pump()
    for s in world.stages:
        s.max_transfer_pages = 4
        with s.manager._state_lock:
            s.manager._prefill.send_blocks[cold_room] = list(range(10, 28))
            s.manager._prefill.send_swa_blocks[cold_room] = [30, 31]
        assert s.finalize_send(cold_room, None)
    world.pump()

    # Kick off cold_room.p0 (occupies the single in-flight slot; closing transfer
    # has not started yet so maybe_start_pull returns False in both modes).
    assert d.maybe_start_pull(cold_room) is False
    assert len(d.admission) == 1
    assert landed_queue == [f"{cold_room}.p0"]

    # While cold_room.p0 is in flight, warm_room arrives with a large prefix
    # already on Decode (holds 1000 pages on P0, needs only 2 pages transferred).
    d.register_decode(
        warm_room,
        list(range(300, 302)),
        [202, 203],
        None,
        world.infos,
        prefix_len=1000 * d.manager.kv_args.page_size,
    )
    world.pump()
    for s in world.stages:
        with s.manager._state_lock:
            s.manager._prefill.send_blocks[warm_room] = list(range(50, 1052))
            s.manager._prefill.send_swa_blocks[warm_room] = [32, 33]
        assert s.finalize_send(warm_room, None)
    world.pump()

    # Asking while slot is full must NOT violate max_in_flight=1.
    d.maybe_start_pull(cold_room)
    d.maybe_start_pull(warm_room)
    assert len(d.admission) == 1

    # Now land cold_room.p0 and poll -> slot opens!
    d.engine.received.append(landed_queue.pop(0))
    overlap_mod.poll(d)
    assert len(d.admission) == 0

    # Trigger next pull: WSPT must interleave warm_room immediately; FIFO runs cold_room.p1.
    d.maybe_start_pull(cold_room)
    d.maybe_start_pull(warm_room)
    assert len(d.admission) == 1
    second_dispatched = landed_queue[-1]
    if expect_interleave:
        assert second_dispatched == str(warm_room)
        assert d._pull_telemetry.interleaves_after_part == 1
    else:
        assert second_dispatched == f"{cold_room}.p1"
        assert d._pull_telemetry.interleaves_after_part == 0

    # Drain all remaining transfers cleanly.
    for _ in range(20):
        if not landed_queue:
            break
        rid = landed_queue.pop(0)
        d.engine.received.append(rid)
        for s in world.stages:
            s.engine.sent.append(rid)
        overlap_mod.poll(d)
        d.maybe_start_pull(cold_room)
        d.maybe_start_pull(warm_room)

    assert str(warm_room) in d.manager._completed_recv
    assert str(cold_room) in d.manager._completed_recv
    assert len(d.admission) == 0


# ---------------------------------------------------------------------------
# 4. TP1..TP7 TwinBook non-blocking admission under interleaving
# ---------------------------------------------------------------------------


def test_nonzero_tp_rank_declares_interleaved_twin_past_many_announced_parts():
    """When a multi-part cold room announces more parts than a non-zero TP
    rank's local staging slots, TP1 must still immediately declare TwinBook
    expectations for an interleaved warm closing room instead of deadlocking
    behind admission._waiting."""
    w = swa_mod.build_world()
    d0, d1 = w.decodes
    for s in w.stages:
        s.early_parts = False
    for d in (d0, d1):
        d.early_parts = False
    d0.pull_schedule = "wspt"
    d1.pull_schedule = "wspt"
    # Give d0 max_in_flight=1, and give d1 only 2 local staging slots while cold
    # room announces 4 early parts (> 2 slots!).
    d0.admission = StagingAdmission(
        4 * d0.max_blocks, 4 * swa_mod.WINDOW_PAGES, max_in_flight=1
    )
    d1.admission = StagingAdmission(
        2 * d1.max_blocks, 2 * swa_mod.WINDOW_PAGES, max_in_flight=None
    )
    w.fa.auto_land = False
    w.swa.auto_land = False

    cold_room = 5001
    warm_room = 5002

    for d in (d0, d1):
        d.register_decode(
            cold_room, list(range(10, 20)), [0, 1], None, w.infos, prefix_len=0
        )
    w.pump()
    for s in w.stages:
        s.max_transfer_pages = 2  # cuts 10 pages into 4 early parts + 2-page closing
        with s.manager._state_lock:
            s.manager._prefill.send_blocks[cold_room] = list(range(10))
            s.manager._prefill.send_swa_blocks[cold_room] = [2, 3]
        assert s.finalize_send(cold_room, None)
    w.pump()

    # d1 processes all 4 announced early parts + closing without latching _waiting.
    assert d1.maybe_start_pull(cold_room) is True
    assert d1.admission.waiting is None
    assert d1.admission.pages() == 0

    # d0 starts cold_room.p0 (closing transfer waits for p0..p3 to drain).
    assert d0.maybe_start_pull(cold_room) is False
    assert len(d0.admission) == 1

    # Warm room arrives with a 20-page prefix held on P0 and 2 new pages + SWA twin.
    for d in (d0, d1):
        d.register_decode(
            warm_room,
            [20, 21],
            [2, 3],
            None,
            w.infos,
            prefix_len=20 * d.manager.kv_args.page_size,
        )
    w.pump()
    for s in w.stages:
        with s.manager._state_lock:
            s.manager._prefill.send_blocks[warm_room] = list(range(22))
            s.manager._prefill.send_swa_blocks[warm_room] = [4, 5]
        assert s.finalize_send(warm_room, None)
    w.pump()

    # d1 immediately accepts warm_room and registers its TwinBook expectation.
    assert d1.maybe_start_pull(warm_room) is True
    assert d1.admission.waiting is None

    # Land cold_room.p0 on all ranks -> d0 interleaves warm_room next!
    w.fa.land(f"{cold_room}.p0")
    swa_mod.poll_all(w)
    assert len(d0.admission) == 0

    assert d0.maybe_start_pull(warm_room) is True
    assert d0._pull_telemetry.interleaves_after_part == 1

    # Land warm_room (FA + SWA twin) on all ranks -> BOTH d0 AND d1 settle
    # warm_room immediately while cold_room.p1..p3 are still unstarted!
    w.fa.land(str(warm_room))
    w.swa.land(f"swa:{warm_room}")
    swa_mod.poll_all(w)
    assert str(warm_room) in d0.manager._completed_recv
    assert str(warm_room) in d1.manager._completed_recv
    assert str(cold_room) not in d0.manager._completed_recv

    # Non-zero rank still validates single-transfer pool bounds loudly.
    oversized = d1.max_blocks
    d1.max_blocks = d1.admission.capacity + 1
    try:
        with pytest.raises(ValueError):
            d1._admit(9999, d1.receives[cold_room], ("p", 99))
    finally:
        d1.max_blocks = oversized


# ---------------------------------------------------------------------------
# 5. Dedicated single-writer background pull pump (zero poll-tick wait)
# ---------------------------------------------------------------------------


def test_single_writer_pull_pump_drains_without_scheduler_polls():
    """With the pull pump enabled on Decode rank 0, multi-part and interleaved
    warm rooms drain automatically without scheduler poll ticks, strictly on
    the single pump thread, while enforcing max_in_flight=1."""
    world = overlap_mod.build_world(stage_parts=False)
    d = world.decode
    d.early_parts = False
    for s in world.stages:
        s.early_parts = False
    d.pull_schedule = "wspt"
    d.pull_pump_interval_s = 0.002
    d.admission = StagingAdmission(4 * d.max_blocks, max_in_flight=1)
    d.executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="test-pull-coord"
    )

    # Wire _try_drain_engine onto the test Manager just like RaidenKVManager.
    drain_lock = threading.Lock()

    def _try_drain_engine():
        if not drain_lock.acquire(blocking=False):
            return False
        try:
            overlap_mod.poll(d)
        finally:
            drain_lock.release()
        return True

    d.manager._try_drain_engine = _try_drain_engine

    # Track dispatch caller thread and max concurrent in-flight transfers.
    submit_threads: set[str] = set()
    dispatch_order: list[str] = []
    max_inflight_seen = 0
    orig_submit_pull = d._submit_pull

    def tracked_submit_pull(*args, **kwargs):
        nonlocal max_inflight_seen
        submit_threads.add(threading.current_thread().name)
        dispatch_order.append(kwargs["req_id"])
        max_inflight_seen = max(max_inflight_seen, len(d.admission))
        return orig_submit_pull(*args, **kwargs)

    d._submit_pull = tracked_submit_pull

    # Async controller that simulates a short 8 ms DMA landing on a timer.
    def async_client(unit):
        base = world.controller.client(unit)

        def delayed_coord(**kwargs):
            req_id = kwargs["req_id"]
            world.controller.transfers.append(kwargs)
            time.sleep(0.008)
            with d.lock:
                d.engine.received.append(req_id)
            return True

        base.coordinate_transfer = delayed_coord
        return base

    d.client_type = async_client
    d._thread_clients = threading.local()

    d.start_pump()
    try:
        cold_room = 7001
        warm_room = 7002
        d.register_decode(
            cold_room, list(range(100, 118)), [200], None, world.infos, prefix_len=0
        )
        d.register_decode(
            warm_room,
            [300, 301],
            [201],
            None,
            world.infos,
            prefix_len=1000 * d.manager.kv_args.page_size,
        )
        world.pump()
        for s in world.stages:
            s.max_transfer_pages = 4
            with s.manager._state_lock:
                s.manager._prefill.send_blocks[cold_room] = list(range(10, 28))
                s.manager._prefill.send_swa_blocks[cold_room] = [30]
                s.manager._prefill.send_blocks[warm_room] = list(range(50, 1052))
                s.manager._prefill.send_swa_blocks[warm_room] = [31]
            assert s.finalize_send(cold_room, None)
            assert s.finalize_send(warm_room, None)
        world.pump()

        # Simulate a single listener wakeup on PIPELINE_READY — NO scheduler polls!
        d.maybe_start_pull(cold_room)
        d.maybe_start_pull(warm_room)

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if (
                str(cold_room) in d.manager._completed_recv
                and str(warm_room) in d.manager._completed_recv
            ):
                break
            time.sleep(0.01)

        assert str(warm_room) in d.manager._completed_recv
        assert str(cold_room) in d.manager._completed_recv
        # Strict single-writer invariant: only the pump thread submits pulls.
        assert submit_threads == {"raiden-pipeline-pull-pump"}
        assert max_inflight_seen == 1
        # Warm room must dispatch before cold_room finishes its closing transfer.
        assert dispatch_order.index(str(warm_room)) < dispatch_order.index(
            str(cold_room)
        )
        assert len(d.admission) == 0
    finally:
        d.stop_pump()
        d.executor.shutdown(wait=True)
