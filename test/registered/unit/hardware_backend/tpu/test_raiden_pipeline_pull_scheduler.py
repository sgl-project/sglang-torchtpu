# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Raiden pipeline WSPT pull scheduling, page-scaled aging
calibration, synchronous PULL_PUMP_MS=0 dispatch, opt-in pull pump contention
floor, and non-zero TP rank TwinBook non-blocking admission."""

from __future__ import annotations

import concurrent.futures
import importlib.util
import pathlib
import threading
import time

import pytest

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.disaggregation.raiden.host_pool import StagingAdmission
from sglang_tpu.disaggregation.raiden.pool_transfer import _PUMP_ACTIVE_FALLBACK_MIN_S
from sglang_tpu.disaggregation.raiden.pull_scheduler import (
    PullCandidate,
    estimate_room_pull_seconds,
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
# 2. Page-scaled duration estimate & WSPT + aging candidate selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("total_transfers", "total_transfer_pages", "expected_est_s"),
    [
        # 0-page SWA-only/state-only transfer still carries 1 RPC overhead.
        (1, 0, 0.045),
        # 1-part 10-page warm room.
        (1, 10, 0.05125),
        # 1-part 64-page slice (~85 ms).
        (1, 64, 0.085),
        # 1-part 128-page slice (~125 ms, matching v12.13 106-123 ms telemetry).
        (1, 128, 0.125),
        # 46-part 64-page cold room (738k tokens = 2,944 pages -> 3.91 s).
        (46, 2944, 3.91),
        # 23-part 128-page cold room (2,944 pages -> 2.875 s).
        (23, 2944, 2.875),
    ],
)
def test_estimate_room_pull_seconds_scales_with_pages_and_is_progress_invariant(
    total_transfers, total_transfer_pages, expected_est_s
):
    early = PullCandidate(
        room=1,
        kind="part",
        index=0,
        p0_held_pages=max(1, total_transfer_pages),
        remaining_transfers=total_transfers,
        remaining_pages=total_transfer_pages,
        total_transfers=total_transfers,
        total_transfer_pages=total_transfer_pages,
        closing_ready=True,
        first_ready_at=10.0,
        deadline=190.0,
    )
    late = PullCandidate(
        room=1,
        kind="closing",
        index=None,
        p0_held_pages=max(1, total_transfer_pages),
        remaining_transfers=1,
        remaining_pages=min(total_transfer_pages, 4),
        total_transfers=total_transfers,
        total_transfer_pages=total_transfer_pages,
        closing_ready=True,
        first_ready_at=10.0,
        deadline=190.0,
    )
    assert estimate_room_pull_seconds(early) == pytest.approx(expected_est_s)
    # Aging estimate must stay invariant as remaining_pages shrinks so a room's
    # threshold never drops as it makes progress.
    assert estimate_room_pull_seconds(late) == pytest.approx(expected_est_s)


def test_estimate_room_pull_seconds_rejects_negative_pages():
    bad = PullCandidate(
        room=1,
        kind="closing",
        index=None,
        p0_held_pages=10,
        remaining_transfers=1,
        remaining_pages=0,
        total_transfers=1,
        total_transfer_pages=-1,
        closing_ready=True,
        first_ready_at=10.0,
        deadline=70.0,
    )
    with pytest.raises(ValueError, match="non-negative"):
        estimate_room_pull_seconds(bad)


@pytest.mark.parametrize(
    (
        "candidates",
        "now",
        "aging_factor",
        "min_aging_wait_s",
        "expected_room",
        "expected_aged",
    ),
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
                    total_transfer_pages=2882,
                    closing_ready=True,
                    first_ready_at=10.0,
                    deadline=190.0,
                ),
                PullCandidate(
                    room=200,
                    kind="closing",
                    index=None,
                    p0_held_pages=2265,
                    remaining_transfers=1,
                    remaining_pages=9,
                    total_transfers=1,
                    total_transfer_pages=9,
                    closing_ready=True,
                    first_ready_at=10.1,
                    deadline=190.1,
                ),
            ],
            10.2,
            4.0,
            1.5,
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
                    total_transfer_pages=2882,
                    closing_ready=True,
                    first_ready_at=10.0,
                    deadline=190.0,
                ),
                PullCandidate(
                    room=201,
                    kind="closing",
                    index=None,
                    p0_held_pages=128,
                    remaining_transfers=1,
                    remaining_pages=8,
                    total_transfers=1,
                    total_transfer_pages=8,
                    closing_ready=True,
                    first_ready_at=10.5,
                    deadline=190.5,
                ),
            ],
            10.6,
            4.0,
            1.5,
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
                    total_transfer_pages=128,
                    closing_ready=False,
                    first_ready_at=10.0,
                    deadline=190.0,
                ),
                PullCandidate(
                    room=202,
                    kind="closing",
                    index=None,
                    p0_held_pages=500,
                    remaining_transfers=1,
                    remaining_pages=16,
                    total_transfers=1,
                    total_transfer_pages=16,
                    closing_ready=True,
                    first_ready_at=10.1,
                    deadline=190.1,
                ),
            ],
            10.2,
            4.0,
            1.5,
            202,
            False,
        ),
        # Calibrated burst protection: 46-part 64p cold room (est=3.91s ->
        # threshold=15.64s at aging_factor=4.0) does NOT self-age at t=+10.0s,
        # allowing newly arrived 1-part warm rooms to interleave cleanly.
        (
            [
                PullCandidate(
                    room=100,
                    kind="part",
                    index=20,
                    p0_held_pages=2944,
                    remaining_transfers=26,
                    remaining_pages=1664,
                    total_transfers=46,
                    total_transfer_pages=2944,
                    closing_ready=True,
                    first_ready_at=10.0,
                    deadline=190.0,
                ),
                PullCandidate(
                    room=203,
                    kind="closing",
                    index=None,
                    p0_held_pages=2265,
                    remaining_transfers=1,
                    remaining_pages=9,
                    total_transfers=1,
                    total_transfer_pages=9,
                    closing_ready=True,
                    first_ready_at=19.9,
                    deadline=199.9,
                ),
            ],
            20.0,  # 10.0s < 15.64s -> NOT aged, warm room interleaves!
            4.0,
            1.5,
            203,
            False,
        ),
        # Anti-starvation promotion: once that same 46-part cold room waits past
        # 15.64s (e.g. 16.0s), it promotes to the aged tier and finishes ahead
        # of incoming warm rooms.
        (
            [
                PullCandidate(
                    room=100,
                    kind="part",
                    index=20,
                    p0_held_pages=2944,
                    remaining_transfers=26,
                    remaining_pages=1664,
                    total_transfers=46,
                    total_transfer_pages=2944,
                    closing_ready=True,
                    first_ready_at=10.0,
                    deadline=190.0,
                ),
                PullCandidate(
                    room=203,
                    kind="closing",
                    index=None,
                    p0_held_pages=2265,
                    remaining_transfers=1,
                    remaining_pages=9,
                    total_transfers=1,
                    total_transfer_pages=9,
                    closing_ready=True,
                    first_ready_at=25.9,
                    deadline=205.9,
                ),
            ],
            26.0,  # 16.0s >= 4.0 * 3.91s (15.64s) -> aged promotion!
            4.0,
            1.5,
            100,
            True,
        ),
        # min_aging_wait_s floor (1.5s): a small 1-part warm room does NOT
        # prematurely age at 0.8s during a burst (letting larger warm rooms
        # drain first), but DOES promote once it waits >= 1.5s.
        (
            [
                PullCandidate(
                    room=300,
                    kind="closing",
                    index=None,
                    p0_held_pages=200,
                    remaining_transfers=1,
                    remaining_pages=8,
                    total_transfers=1,
                    total_transfer_pages=8,
                    closing_ready=True,
                    first_ready_at=10.0,
                    deadline=190.0,
                ),
                PullCandidate(
                    room=301,
                    kind="closing",
                    index=None,
                    p0_held_pages=2400,
                    remaining_transfers=1,
                    remaining_pages=8,
                    total_transfers=1,
                    total_transfer_pages=8,
                    closing_ready=True,
                    first_ready_at=10.7,
                    deadline=190.7,
                ),
            ],
            10.8,  # 0.8s < 1.5s -> room 301 wins by WSPT
            4.0,
            1.5,
            301,
            False,
        ),
        (
            [
                PullCandidate(
                    room=300,
                    kind="closing",
                    index=None,
                    p0_held_pages=200,
                    remaining_transfers=1,
                    remaining_pages=8,
                    total_transfers=1,
                    total_transfer_pages=8,
                    closing_ready=True,
                    first_ready_at=10.0,
                    deadline=190.0,
                ),
                PullCandidate(
                    room=301,
                    kind="closing",
                    index=None,
                    p0_held_pages=2400,
                    remaining_transfers=1,
                    remaining_pages=8,
                    total_transfers=1,
                    total_transfer_pages=8,
                    closing_ready=True,
                    first_ready_at=11.5,
                    deadline=191.5,
                ),
            ],
            11.6,  # 1.6s >= 1.5s -> room 300 ages and avoids starvation
            4.0,
            1.5,
            300,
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
                    total_transfer_pages=1344,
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
                    total_transfer_pages=4,
                    closing_ready=True,
                    first_ready_at=54.0,
                    deadline=114.0,
                ),
            ],
            55.0,  # 10s left <= 15s deadline margin
            0.0,
            1.5,
            100,
            True,
        ),
    ],
)
def test_wspt_candidate_selection(
    candidates, now, aging_factor, min_aging_wait_s, expected_room, expected_aged
):
    chosen, was_aged = select_next_wspt_candidate(
        candidates,
        now=now,
        rpc_equiv_pages=64,
        aging_factor=aging_factor,
        timeout_s=60.0,
        min_aging_wait_s=min_aging_wait_s,
    )
    assert chosen is not None
    assert chosen.room == expected_room
    assert was_aged is expected_aged
    assert wspt_score(chosen, rpc_equiv_pages=64) > 0.0
    assert (
        is_candidate_aged(
            chosen,
            now=now,
            aging_factor=aging_factor,
            timeout_s=60.0,
            min_aging_wait_s=min_aging_wait_s,
        )
        is expected_aged
    )


def test_wspt_46part_cold_burst_interleaves_warm_rooms_without_fifo_collapse():
    """Simulate a realistic 46-part 64p cold room (738k tokens = 2,944 pages)
    with 12 bursts of 1-part warm rooms arriving during its ~6s pull window.
    With calibrated aging (aging_factor=4.0, min_aging_wait_s=1.5), every warm
    room interleaves ahead of cold parts with zero premature aged promotions,
    while the cold room still completes cleanly."""
    cold_total_parts = 46
    cold_remaining = cold_total_parts
    warm_arrivals = {
        3 + i * 3: (2000 + i, 2000 - i * 40, 10) for i in range(12)
    }  # tick -> (room, p0_held_pages, pages)
    active_warm: dict[int, tuple[int, int, float]] = {}  # room -> (p0, pages, ready_at)

    now = 100.0
    cold_ready_at = now
    aged_count = 0
    warm_wait_times: list[float] = []
    interleaves = 0
    last_room = None
    last_was_cold_part = False

    step = 0
    while cold_remaining > 0 or active_warm:
        if step in warm_arrivals:
            w_room, w_held, w_pages = warm_arrivals[step]
            active_warm[w_room] = (w_held, w_pages, now)

        cands: list[PullCandidate] = []
        if cold_remaining > 0:
            cands.append(
                PullCandidate(
                    room=1000,
                    kind="part" if cold_remaining > 1 else "closing",
                    index=(cold_total_parts - cold_remaining)
                    if cold_remaining > 1
                    else None,
                    p0_held_pages=2944,
                    remaining_transfers=cold_remaining,
                    remaining_pages=cold_remaining * 64,
                    total_transfers=cold_total_parts,
                    total_transfer_pages=2944,
                    closing_ready=True,
                    first_ready_at=cold_ready_at,
                    deadline=cold_ready_at + 180.0,
                )
            )
        for w_room, (w_held, w_pages, w_ready) in active_warm.items():
            cands.append(
                PullCandidate(
                    room=w_room,
                    kind="closing",
                    index=None,
                    p0_held_pages=w_held,
                    remaining_transfers=1,
                    remaining_pages=w_pages,
                    total_transfers=1,
                    total_transfer_pages=w_pages,
                    closing_ready=True,
                    first_ready_at=w_ready,
                    deadline=w_ready + 180.0,
                )
            )

        chosen, was_aged = select_next_wspt_candidate(
            cands,
            now=now,
            rpc_equiv_pages=64,
            aging_factor=4.0,
            timeout_s=180.0,
            min_aging_wait_s=1.5,
        )
        assert chosen is not None
        if was_aged:
            aged_count += 1
        if last_was_cold_part and chosen.room != last_room:
            interleaves += 1
        last_room = chosen.room
        last_was_cold_part = chosen.kind == "part"

        if chosen.room == 1000:
            cold_remaining -= 1
            now += 0.105  # ~105 ms per 64p part at polling_interval=4
        else:
            _, _, w_ready = active_warm.pop(chosen.room)
            warm_wait_times.append(now - w_ready)
            now += 0.055  # ~55 ms per 1-part warm room
        step += 1

    assert aged_count == 0
    assert interleaves == len(warm_arrivals)
    assert max(warm_wait_times) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 3. End-to-end synchronous WSPT (PULL_PUMP_MS=0) vs FIFO interleaving
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("schedule", "expect_interleave"),
    [
        ("wspt", True),
        ("fifo", False),
    ],
)
def test_wspt_interleaves_warm_closing_between_cold_parts(schedule, expect_interleave):
    """Verify synchronous PULL_PUMP_MS=0 dispatch through maybe_start_pull /
    poll interleaves warm rooms between cold parts under WSPT with zero pump
    thread running."""
    world = overlap_mod.build_world(stage_parts=False)
    d = world.decode
    d.early_parts = False
    d.pull_schedule = schedule
    d.pull_pump_interval_s = 0.0
    assert d._pump_thread is None
    assert d._pump_active_rank0() is False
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
        assert d._pull_telemetry.aged_promotions == 0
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
    assert d._pump_thread is None


def test_sync_wspt_isolates_malformed_peer_room_without_poisoning_caller():
    """In synchronous WSPT (PULL_PUMP_MS=0), a malformed candidate room raising
    ValueError must be failed in isolation while the healthy peer room still
    dispatches cleanly in the same poll pass."""
    world = overlap_mod.build_world(stage_parts=False)
    d = world.decode
    d.early_parts = False
    d.pull_schedule = "wspt"
    d.pull_pump_interval_s = 0.0
    d.admission = StagingAdmission(4 * d.max_blocks, max_in_flight=1)
    for s in world.stages:
        s.early_parts = False

    bad_room = 3001
    good_room = 3002

    for room in (bad_room, good_room):
        d.register_decode(
            room,
            list(range(100, 104)),
            [200],
            None,
            world.infos,
            prefix_len=0,
        )
    world.pump()
    for s in world.stages:
        with s.manager._state_lock:
            s.manager._prefill.send_blocks[bad_room] = list(range(10, 14))
            s.manager._prefill.send_swa_blocks[bad_room] = [30]
            s.manager._prefill.send_blocks[good_room] = list(range(20, 24))
            s.manager._prefill.send_swa_blocks[good_room] = [31]
        assert s.finalize_send(bad_room, None)
        assert s.finalize_send(good_room, None)
    world.pump()

    # Corrupt bad_room's stage metadata so its geometry disagrees across stages.
    bad_req = d.receives[bad_room]
    first_rank = min(bad_req.sources)
    bad_req.sources[first_rank] = dict(bad_req.sources[first_rank], full=999)

    # Calling maybe_start_pull on good_room must NOT raise; bad_room fails
    # cleanly while good_room is admitted and dispatched in the same pass.
    assert d.maybe_start_pull(good_room) is True
    assert bad_room in d.failed
    assert str(bad_room) in d.manager._failed
    assert good_room not in d.failed

    # Calling maybe_start_pull on bad_room returns False (never Transferring).
    assert d.maybe_start_pull(bad_room) is False


def test_receiver_poll_concludes_failed_when_sync_maybe_start_pull_fails_room():
    """If synchronous WSPT maybe_start_pull fails the calling room itself,
    RaidenKVReceiver.poll() must immediately conclude KVPoll.Failed on that
    same poll rather than returning stale WaitingForInput."""
    from sglang_tpu.disaggregation.raiden.receiver import RaidenKVReceiver

    class _FakeMgr:
        waiting_timeout = 300.0

        def __init__(self):
            self.failed = False
            self.concluded = False

        def _drain_engine(self):
            pass

        def is_failed(self, room):
            return self.failed

        def check_status(self, room):
            return KVPoll.Failed if self.failed else KVPoll.WaitingForInput

        def is_recv_done(self, room):
            return False

        def last_announcement_age(self, room):
            return None

        def maybe_start_pull(self, room):
            self.failed = True
            return False

    receiver = RaidenKVReceiver.__new__(RaidenKVReceiver)
    receiver.bootstrap_room = 4242
    receiver.conclude_state = None
    receiver.init_time = None
    receiver._started = False
    receiver._handshake_start = time.time()
    receiver._handshake_timeout = 300.0
    receiver.kv_mgr = _FakeMgr()
    concluded_calls = []

    def _fake_conclude(notify=True, reason=None):
        concluded_calls.append((notify, reason))
        receiver.conclude_state = KVPoll.Failed
        return KVPoll.Failed

    receiver._conclude_failed = _fake_conclude

    assert receiver.poll() == KVPoll.Failed
    assert len(concluded_calls) == 1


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
# 5. Opt-in single-writer background pull pump + 25 ms Chip-0 fallback floor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("configured_s", "expected_fallback_s"),
    [
        (0.0005, _PUMP_ACTIVE_FALLBACK_MIN_S),
        (0.002, _PUMP_ACTIVE_FALLBACK_MIN_S),
        (0.025, 0.025),
        (0.050, 0.050),
    ],
)
def test_pump_fallback_timeout_clamps_below_25ms_floor(
    configured_s, expected_fallback_s
):
    world = overlap_mod.build_world(stage_parts=False)
    d = world.decode
    d.pull_pump_interval_s = configured_s
    assert d._pump_fallback_timeout_s() == pytest.approx(expected_fallback_s)


def test_single_writer_pull_pump_drains_without_scheduler_polls():
    """With the opt-in pull pump enabled on Decode rank 0, active fallback poll
    wait is floored at 25 ms (preventing 500 Hz Chip-0 spinning) while event
    wakeups via _on_pull_future_done still drain 6 transfers far faster than
    6 * 25 ms."""
    world = overlap_mod.build_world(stage_parts=False)
    d = world.decode
    d.early_parts = False
    for s in world.stages:
        s.early_parts = False
    d.pull_schedule = "wspt"
    d.pull_pump_interval_s = 0.002  # clamped to >= 25 ms fallback in _pump_loop
    assert d._pump_fallback_timeout_s() == pytest.approx(_PUMP_ACTIVE_FALLBACK_MIN_S)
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

    # Async controller that simulates a short 5 ms DMA landing before future resolves.
    def async_client(unit):
        base = world.controller.client(unit)

        def delayed_coord(**kwargs):
            req_id = kwargs["req_id"]
            world.controller.transfers.append(kwargs)
            time.sleep(0.005)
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
        t0 = time.monotonic()
        d.maybe_start_pull(cold_room)
        d.maybe_start_pull(warm_room)

        deadline = t0 + 3.0
        while time.monotonic() < deadline:
            if (
                str(cold_room) in d.manager._completed_recv
                and str(warm_room) in d.manager._completed_recv
            ):
                break
            time.sleep(0.005)
        elapsed = time.monotonic() - t0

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
        # 6 transfers x 5 ms = ~30 ms via immediate _on_pull_future_done wakeup,
        # strictly faster than falling back to 6 x 25 ms = 150 ms polling.
        assert elapsed < 0.14
    finally:
        d.stop_pump()
        d.executor.shutdown(wait=True)
