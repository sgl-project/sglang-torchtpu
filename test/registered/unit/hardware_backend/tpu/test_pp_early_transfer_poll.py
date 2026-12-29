"""CPU tests for SGLANG_TPU_PP_EARLY_TRANSFER_POLL (early Raiden transfer voting)."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch.distributed as dist

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.disaggregation.raiden.sender import RaidenKVSender
from sglang_tpu.envs import envs
from sglang_tpu.hooks import _collect_runtime_hooks
from sglang_tpu.hooks.pp_early_transfer_poll import (
    early_poll_prefill_transferred_ids,
    record_pp_control_mb_id,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _InMemoryConsensusStore:
    """Deterministic in-memory stand-in for PPConsensusStore across PP stages."""

    def __init__(self, pp_size: int, pp_rank: int, shared_peers: dict[int, dict]):
        self._pp_size = pp_size
        self._pp_rank = pp_rank
        self._local: dict[int, int] = {}
        self._peers = shared_peers  # rank -> dict[key, val]

    def __contains__(self, key: int) -> bool:
        return key in self._local

    def get(self, key: int, default=None):
        return self._local.get(key, default)

    def __setitem__(self, key: int, value: int) -> None:
        self._local[key] = value
        if self._pp_rank > 0:
            self._peers.setdefault(self._pp_rank, {})[key] = value

    def pop(self, key: int, default=None):
        if key not in self._local:
            return default
        val = self._local.pop(key)
        if self._pp_rank > 0:
            self._peers.get(self._pp_rank, {}).pop(key, None)
        return val

    def collect(self, key: int) -> list[int | None]:
        assert self._pp_rank == 0
        out = [self._local.get(key)]
        for rank in range(1, self._pp_size):
            out.append(self._peers.get(rank, {}).get(key))
        return out


class _MockSender:
    """Per-(stage, req) Raiden sender driven by wall-clock tick."""

    def __init__(
        self,
        *,
        settle_tick: int | None,
        status: KVPoll = KVPoll.Success,
        drain_tick: int | None = None,
    ):
        self.settle_tick = settle_tick
        self.status = status
        self.drain_tick = drain_tick
        self.aborted = False
        self.cleared = False
        self.poll_calls = 0
        self._tick = 0

    def set_tick(self, tick: int) -> None:
        self._tick = tick

    def poll(self) -> KVPoll:
        self.poll_calls += 1
        if self.aborted:
            if self.drain_tick is not None and self._tick < self.drain_tick:
                return KVPoll.Transferring
            return KVPoll.Failed
        if self.settle_tick is not None and self._tick >= self.settle_tick:
            return self.status
        return KVPoll.Transferring

    def abort(self) -> None:
        self.aborted = True

    def clear(self) -> None:
        self.cleared = True


def _make_req(
    rid: str,
    *,
    bootstrap_room: int,
    sender: _MockSender,
    return_logprob: bool = False,
    return_sampling_mask: bool = False,
    grammar=None,
    pending_bootstrap: bool = False,
    metadata_buffer_index: int = 0,
):
    return SimpleNamespace(
        rid=rid,
        bootstrap_room=bootstrap_room,
        disagg_kv_sender=sender,
        pp_transfer_vote_id=None,
        pp_drain_vote_id=None,
        return_logprob=return_logprob,
        return_sampling_mask=return_sampling_mask,
        grammar=grammar,
        pending_bootstrap=pending_bootstrap,
        metadata_buffer_index=metadata_buffer_index,
        aborted_at_iter=None,
    )


class _StageSim:
    """One pipeline stage executing event_loop_pp_disagg_prefill steps."""

    def __init__(
        self,
        *,
        pp_rank: int,
        pp_size: int,
        pp_async_batch_depth: int,
        shared_peers: dict[int, dict],
        early_close: bool = True,
    ):
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.pp_async_batch_depth = pp_async_batch_depth
        self.pp_loop_size = pp_size + pp_async_batch_depth
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.pp_group = SimpleNamespace(
            is_first_rank=(pp_rank == 0),
            is_last_rank=(pp_rank == pp_size - 1),
        )
        self.attn_cp_cpu_group = None
        self.attn_tp_cpu_group = None
        self.kv_checksum_computer = None
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_manager=SimpleNamespace(
                _pipeline=SimpleNamespace(early_close=early_close)
            )
        )
        self.mbs: list = [None] * self.pp_loop_size
        self.last_mbs: list = [None] * self.pp_loop_size
        self.disagg_prefill_transfer_queue: list = []
        self._deferred_chunked_sender_aborts: list = []
        self._pp_transfer_votes = _InMemoryConsensusStore(
            pp_size, pp_rank, shared_peers
        )
        self._pp_next_vote_id = 0
        self._pipe_inbox: deque[dict[int, bool]] = deque()
        self.next_stage: _StageSim | None = None

        # Per-iteration audit trail for STAGE_CAPACITY_AGREEMENT checks.
        self.held_kv_rids: set[str] = set()
        self.result_processed_iter: dict[str, int] = {}
        self.released_events: dict[int, list[tuple[str, bool]]] = {}
        self.drained_events: dict[int, list[str]] = {}
        self.vote_id_counter_at_iter: dict[int, int] = {}
        self.capacity_at_iter: dict[int, tuple[int, int, int]] = {}
        self.consensus_at_iter: dict[int, dict[int, bool]] = {}

    def _pp_take_vote_id(self) -> int:
        vid = self._pp_next_vote_id
        self._pp_next_vote_id += 1
        return vid

    def _pp_recv_pyobj_from_prev_stage(self):
        return self._pipe_inbox.popleft()

    def _pp_pd_forget_transfer_votes(self, released: dict[int, bool]) -> None:
        for key in released:
            self._pp_transfer_votes.pop(key, None)

    def _release(self, consensus: dict[int, bool], iter_idx: int) -> None:
        # Mirrors process_disagg_prefill_transfer_queue + _release_consensus_sender_aborts.
        still_held = []
        drained_now = []
        for req in self._deferred_chunked_sender_aborts:
            if req.pp_drain_vote_id is not None and req.pp_drain_vote_id in consensus:
                req.disagg_kv_sender.clear()
                self.held_kv_rids.discard(req.rid)
                drained_now.append(req.rid)
            else:
                still_held.append(req)
        self._deferred_chunked_sender_aborts = still_held
        if drained_now:
            self.drained_events[iter_idx] = drained_now

        remaining = []
        released_now = []
        for req in self.disagg_prefill_transfer_queue:
            vid = req.pp_transfer_vote_id
            if vid is not None and vid in consensus:
                # Invariant: release MUST run strictly after _pp_process_batch_result.
                assert req.rid in self.result_processed_iter
                assert iter_idx > self.result_processed_iter[req.rid]
                failed = consensus[vid]
                req.disagg_kv_sender.clear()
                self.held_kv_rids.discard(req.rid)
                released_now.append((req.rid, failed))
            else:
                remaining.append(req)
        self.disagg_prefill_transfer_queue = remaining
        if released_now:
            self.released_events[iter_idx] = released_now
        self._pp_pd_forget_transfer_votes(consensus)

    def step(
        self,
        *,
        iter_idx: int,
        wall_tick: int,
        launch_batch,
    ) -> None:
        """Execute iteration ``iter_idx`` at staggered wall clock ``wall_tick``."""
        mb_id = iter_idx % self.pp_loop_size
        next_mb_id = (mb_id + 1) % self.pp_loop_size

        # Update mock senders' wall clock before polling.
        for req in (
            *self.disagg_prefill_transfer_queue,
            *self._deferred_chunked_sender_aborts,
        ):
            req.disagg_kv_sender.set_tick(wall_tick)
        for batch in self.mbs:
            if batch is not None:
                for req in batch.reqs:
                    req.disagg_kv_sender.set_tick(wall_tick)

        record_pp_control_mb_id(self, mb_id)

        with get_parallel().override(
            pp_size=self.pp_size,
            pp_rank=self.pp_rank,
            pp_async_batch_depth=self.pp_async_batch_depth,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
        ):
            consensus = early_poll_prefill_transferred_ids(
                SchedulerPPMixin._pp_pd_get_prefill_transferred_ids, self
            )

        self.consensus_at_iter[iter_idx] = dict(consensus)
        if self.next_stage is not None:
            self.next_stage._pipe_inbox.append(dict(consensus))

        self._release(consensus, iter_idx)
        self.vote_id_counter_at_iter[iter_idx] = self._pp_next_vote_id
        self.capacity_at_iter[iter_idx] = (
            len(self.held_kv_rids),
            len(self.disagg_prefill_transfer_queue),
            len(self._deferred_chunked_sender_aborts),
        )

        # Launch cur_batch in slot mb_id.
        self.mbs[mb_id] = launch_batch
        if launch_batch is not None:
            for req in launch_batch.reqs:
                self.held_kv_rids.add(req.rid)

        # Post-process next_mb_id (launched pp_loop_size - 1 iterations ago).
        done_batch = self.mbs[next_mb_id]
        if done_batch is not None and done_batch is not self.last_mbs[next_mb_id]:
            for req in done_batch.reqs:
                if req is done_batch.chunked_req:
                    continue
                if req.aborted_at_iter is not None and iter_idx >= req.aborted_at_iter:
                    req.disagg_kv_sender.abort()
                    self._deferred_chunked_sender_aborts.append(req)
                else:
                    self.result_processed_iter[req.rid] = iter_idx
                    self.disagg_prefill_transfer_queue.append(req)
            self.last_mbs[next_mb_id] = done_batch


def _run_8stage_sim(
    *,
    batch_schedule: dict[int, list[dict]],
    total_wall_ticks: int,
    pp_size: int = 8,
    pp_async_batch_depth: int = 4,
    early_close: bool = True,
) -> list[_StageSim]:
    """Run an 8-stage staggered pipeline where stage p executes iter T - p at
    wall-clock tick T, matching real PP8 wavefront execution."""
    shared_peers: dict[int, dict] = {}
    stages = [
        _StageSim(
            pp_rank=p,
            pp_size=pp_size,
            pp_async_batch_depth=pp_async_batch_depth,
            shared_peers=shared_peers,
            early_close=early_close,
        )
        for p in range(pp_size)
    ]
    for p in range(pp_size - 1):
        stages[p].next_stage = stages[p + 1]

    # Create independent per-stage Req objects (same deterministic attributes).
    stage_batches: list[dict[int, SimpleNamespace]] = [{} for _ in range(pp_size)]
    for m, specs in batch_schedule.items():
        for p in range(pp_size):
            reqs = []
            chunked_ref = None
            for spec in specs:
                settle = spec["settle_tick"]
                if callable(settle):
                    settle = settle(p)
                status = spec.get("status", KVPoll.Success)
                if callable(status):
                    status = status(p)
                drain = spec.get("drain_tick")
                if callable(drain):
                    drain = drain(p)
                sender = _MockSender(
                    settle_tick=settle, status=status, drain_tick=drain
                )
                r = _make_req(
                    spec["rid"],
                    bootstrap_room=spec.get("room", 1000 + m),
                    sender=sender,
                    return_logprob=spec.get("return_logprob", False),
                    return_sampling_mask=spec.get("return_sampling_mask", False),
                    grammar=spec.get("grammar"),
                    pending_bootstrap=spec.get("pending_bootstrap", False),
                    metadata_buffer_index=spec.get("metadata_buffer_index", 0),
                )
                r.aborted_at_iter = spec.get("aborted_at_iter")
                reqs.append(r)
                if spec.get("is_chunked"):
                    chunked_ref = r
            stage_batches[p][m] = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                reqs=reqs,
                chunked_req=chunked_ref,
            )

    with patch.object(dist, "get_world_size", return_value=1):
        for wall_tick in range(total_wall_ticks):
            # Stage 0 -> Stage 7 order at the same wall tick mimics PP0 running
            # ahead of PP7 by pp_size - 1 iterations (iter_p = wall_tick - p).
            for p in range(pp_size):
                iter_idx = wall_tick - p
                if iter_idx < 0:
                    continue
                stages[p].step(
                    iter_idx=iter_idx,
                    wall_tick=wall_tick,
                    launch_batch=stage_batches[p].get(iter_idx),
                )

    # Assert exact STAGE_CAPACITY_AGREEMENT across all 8 stages for every
    # iteration reached by all stages.
    max_common_iter = total_wall_ticks - pp_size
    for iter_idx in range(max_common_iter):
        ref = stages[0]
        for p in range(1, pp_size):
            assert (
                stages[p].consensus_at_iter[iter_idx] == ref.consensus_at_iter[iter_idx]
            )
            assert (
                stages[p].vote_id_counter_at_iter[iter_idx]
                == ref.vote_id_counter_at_iter[iter_idx]
            )
            assert (
                stages[p].capacity_at_iter[iter_idx] == ref.capacity_at_iter[iter_idx]
            )
            assert stages[p].released_events.get(iter_idx) == ref.released_events.get(
                iter_idx
            )
            assert stages[p].drained_events.get(iter_idx) == ref.drained_events.get(
                iter_idx
            )
    return stages


def test_early_poll_slashes_result_to_release_on_8_stage_pipeline():
    """With PP8 + depth=4 (loop=12), early_close settles at wall_tick = m + 12.
    In the staggered simulator, stage 0 runs iter T before stage 7 runs iter
    T - 7 at the same wall_tick T, so a vote cast by stage 7 at wall_tick T is
    observed by stage 0 on iter T + 1:
    - Default OFF: PP7 votes at iter 12 (wall_tick 19) -> PP0 releases at iter
      20 (9 steps after result at iter 11).
    - Early poll ON: PP7 votes early at iter 5 (wall_tick 12) -> PP0 releases
      at iter 13 (2 steps after result — exact pp_size - 1 = 7 iterations
      saved!) with identical release iterations and capacity digests across all
      8 stages."""
    schedule = {
        0: [{"rid": "req-0", "room": 100, "settle_tick": 12}],
        1: [{"rid": "req-1", "room": 101, "settle_tick": 13}],
    }

    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(False):
        off_stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=40)

    assert off_stages[0].result_processed_iter["req-0"] == 11
    assert off_stages[0].released_events == {
        20: [("req-0", False)],
        21: [("req-1", False)],
    }

    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
        on_stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=40)

    assert on_stages[0].result_processed_iter["req-0"] == 11
    assert on_stages[0].released_events == {
        13: [("req-0", False)],
        14: [("req-1", False)],
    }
    for stage in on_stages:
        assert stage.held_kv_rids == set()
        assert stage._pp_transfer_votes._local == {}
    assert all(not peer for peer in on_stages[0]._pp_transfer_votes._peers.values())


def test_early_poll_never_releases_before_process_batch_result_even_if_raiden_instant():
    """Even when every stage's Raiden transfer finishes immediately after
    launch (before m + 11), PP0 never emits consensus before iter m + 12 so
    _pp_process_batch_result(m) always runs first on every stage."""
    schedule = {
        0: [{"rid": "instant-0", "room": 200, "settle_tick": 0}],
    }
    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
        stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=35)

    assert stages[0].result_processed_iter["instant-0"] == 11
    # Must NOT release at iter <= 11; releases at exactly iter 12.
    assert stages[0].released_events == {12: [("instant-0", False)]}


def test_early_poll_propagates_kv_poll_failed_across_all_stages():
    """A single stage reporting KVPoll.Failed during early poll causes every
    stage to receive failed=True consensus as soon as all 8 votes land."""
    schedule = {
        0: [
            {
                "rid": "fail-stage5",
                "room": 300,
                "settle_tick": 12,
                "status": lambda p: KVPoll.Failed if p == 5 else KVPoll.Success,
            }
        ],
    }
    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
        stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=35)

    assert stages[0].released_events == {13: [("fail-stage5", True)]}
    for stage in stages:
        assert stage.released_events == {13: [("fail-stage5", True)]}
        assert stage._pp_transfer_votes._local == {}


def test_early_poll_skips_middle_chunks_and_ineligible_requests():
    """Middle chunks (req is batch.chunked_req) are never polled early; requests
    requiring result-point metadata (return_logprob, grammar, sampling_mask,
    pending_bootstrap) stay on the standard post-result poll path."""
    schedule = {
        # Middle chunk in iter 0, final chunk in iter 1.
        0: [{"rid": "chunked-a", "room": 400, "settle_tick": 0, "is_chunked": True}],
        1: [
            {"rid": "chunked-a", "room": 400, "settle_tick": 13, "is_chunked": False},
            {
                "rid": "logprob-req",
                "room": 401,
                "settle_tick": 13,
                "return_logprob": True,
            },
            {
                "rid": "grammar-req",
                "room": 402,
                "settle_tick": 13,
                "grammar": object(),
            },
        ],
    }
    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
        stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=45)

    # chunked-a's final chunk (m=1, settle_tick=13) releases early at iter 14
    # (NOT iter 12/13 from its middle chunk at m=0!), while logprob-req and
    # grammar-req stay on standard post-result voting and release at iter 21.
    assert stages[0].released_events == {
        14: [("chunked-a", False)],
        21: [("logprob-req", False), ("grammar-req", False)],
    }


def test_early_poll_cleans_up_aborted_inflight_votes_without_leak():
    """An in-flight final-chunk request that votes early and then aborts before
    its result point (m + 11) must evict its orphan pp_transfer_vote_id from
    PPConsensusStore on every stage while draining via pp_drain_vote_id."""
    schedule = {
        0: [
            {
                "rid": "aborted-early",
                "room": 500,
                "settle_tick": 10,
                "aborted_at_iter": 7,
                "drain_tick": 20,
            }
        ],
        2: [{"rid": "normal-after", "room": 501, "settle_tick": 14}],
    }
    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
        stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=45)

    # aborted-early never entered transfer_queue (it went to held aborts at
    # iter 11 and drained via pp_drain_vote_id), while normal-after (m=2,
    # settle_tick=14) released at iter 15, and ZERO orphan entries remain in
    # any stage's consensus store.
    assert stages[0].released_events == {15: [("normal-after", False)]}
    assert any("aborted-early" in rids for rids in stages[0].drained_events.values())
    for stage in stages:
        assert stage.held_kv_rids == set()
        assert stage._pp_transfer_votes._local == {}
    assert all(not peer for peer in stages[0]._pp_transfer_votes._peers.values())


def test_early_poll_handles_duplicate_rid_and_bootstrap_room_retries():
    """Distinct Req instances retrying the same (rid, bootstrap_room) receive
    distinct pp_transfer_vote_id keys and never collide."""
    schedule = {
        0: [{"rid": "retry-rid", "room": 777, "settle_tick": 12}],
        1: [{"rid": "retry-rid", "room": 777, "settle_tick": 13}],
    }
    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
        stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=40)

    assert stages[0].released_events == {
        13: [("retry-rid", False)],
        14: [("retry-rid", False)],
    }
    assert stages[0]._pp_next_vote_id == 2


@pytest.mark.parametrize(
    ("flag", "early_close", "pp_size", "depth"),
    [
        (False, True, 8, 4),
        (True, False, 8, 4),
        (True, True, 8, 0),
        (True, True, 1, 4),
    ],
    ids=[
        "env_disabled",
        "early_close_disabled",
        "zero_async_depth",
        "single_stage_pp1",
    ],
)
def test_early_poll_falls_through_when_disabled_or_preconditions_unmet(
    flag, early_close, pp_size, depth
):
    """When disabled or preconditions are unmet, the hook delegates directly to
    original(scheduler) without polling any in-flight mbs requests."""
    sender = _MockSender(settle_tick=0)
    req = _make_req("r0", bootstrap_room=900, sender=sender)
    mb = SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req], chunked_req=None)
    loop_size = max(pp_size + depth, 2)
    sched = SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL,
        disagg_prefill_bootstrap_queue=SimpleNamespace(
            kv_manager=SimpleNamespace(
                _pipeline=SimpleNamespace(early_close=early_close)
            )
        ),
        mbs=[mb] + [None] * (loop_size - 1),
        last_mbs=[None] * loop_size,
        disagg_prefill_transfer_queue=[],
        _deferred_chunked_sender_aborts=[],
        _pp_transfer_votes={},
        kv_checksum_computer=None,
    )
    record_pp_control_mb_id(sched, 1)

    called = []

    def fake_orig(s):
        called.append(s)
        return {"ok": True}

    with (
        envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(flag),
        get_parallel().override(
            pp_size=pp_size,
            pp_rank=0,
            pp_async_batch_depth=depth,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
        ),
    ):
        res = early_poll_prefill_transferred_ids(fake_orig, sched)

    assert res == {"ok": True}
    assert called == [sched]
    assert sender.poll_calls == 0
    assert req.pp_transfer_vote_id is None


def test_raiden_sender_send_guards_early_poll_counts_and_finalize_failure():
    """RaidenKVSender.send() does not double-count snapshotted pipeline page
    counts when early poll settled first, and clears conclude_state if
    finalize_send detects a failure at the result point."""
    finalize_returns = [False]
    kv_mgr = SimpleNamespace(
        is_dummy_cp_rank=False,
        is_aborted=lambda room: False,
        chunked_transfer=False,
        _pipeline=None,
        append_send_blocks=lambda room, blocks, **kw: 0,
        finalize_send=lambda room, aux_index: finalize_returns[0],
    )
    sender = RaidenKVSender.__new__(RaidenKVSender)
    sender.kv_mgr = kv_mgr
    sender.bootstrap_room = 42
    sender.aux_index = 0
    sender._transfer_start_time = None
    sender._last_chunk = True
    sender._started = False
    sender._transfer_num_kv_indices = 7
    sender._transfer_num_state_indices = 2
    sender._pipeline_counts_snapshotted = True
    sender.conclude_state = KVPoll.Success

    sender.send(np.array([10, 11, 12], dtype=np.int32))
    # Snapshotted counts preserved (not 7 + 3 = 10) and conclude_state cleared.
    assert sender._transfer_num_kv_indices == 7
    assert sender._transfer_num_state_indices == 2
    assert sender.conclude_state is None


def test_early_poll_and_first_sharer_hooks_gated_and_excluded_from_compile_cache():
    """Both knobs default OFF (registering no hooks), register cleanly when ON,
    and do not alter the TPU compile-cache key digest."""
    from sglang_tpu.compile_cache import tpu_kernel_inputs_digest

    with (
        envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(False),
        envs.SGLANG_TPU_PP_FIRST_SHARER_MAX_MULT.override(0.0),
    ):
        digest_off = tpu_kernel_inputs_digest()
        targets_off = {target for target, _, _ in _collect_runtime_hooks()}
        assert (
            "sglang.srt.managers.scheduler.Scheduler._pp_pd_get_prefill_transferred_ids"
            not in targets_off
        )
        assert (
            "sglang.srt.managers.schedule_policy.SchedulePolicy.fits_shared_chunk"
            not in targets_off
        )

    with (
        envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True),
        envs.SGLANG_TPU_PP_FIRST_SHARER_MAX_MULT.override(1.35),
    ):
        digest_on = tpu_kernel_inputs_digest()
        targets_on = {target for target, _, _ in _collect_runtime_hooks()}
        assert (
            "sglang.srt.managers.scheduler.Scheduler._pp_pd_get_prefill_transferred_ids"
            in targets_on
        )
        assert (
            "sglang.srt.managers.scheduler.Scheduler._pp_pd_begin_control_step"
            in targets_on
        )
        assert (
            "sglang.srt.managers.schedule_policy.SchedulePolicy.fits_shared_chunk"
            in targets_on
        )
        assert (
            "sglang.srt.managers.scheduler.Scheduler._get_new_batch_prefill_raw"
            in targets_on
        )

    assert digest_on == digest_off


def test_early_poll_attn_tp_ranks_enter_collective_with_identical_senders():
    """With attn_tp_size=2, non-zero TP ranks have _pp_transfer_votes=None yet
    must still invoke poll_and_all_reduce_attn_cp_tp_group with the exact same
    sender list order and advance _pp_next_vote_id identically to rank 0."""
    polled_rooms_by_rank: dict[int, list[int]] = {}

    def fake_poll_reduce(senders, cp_group, tp_group):
        polled_rooms_by_rank[get_parallel().attn_tp_rank] = [
            s.bootstrap_room for s in senders
        ]
        return [KVPoll.Success for _ in senders]

    for tp_rank in (0, 1):
        req_a = _make_req(
            "r-a",
            bootstrap_room=11,
            sender=SimpleNamespace(bootstrap_room=11),
        )
        req_b = _make_req(
            "r-b",
            bootstrap_room=12,
            sender=SimpleNamespace(bootstrap_room=12),
        )
        mb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, reqs=[req_a, req_b], chunked_req=None
        )
        mbs = [None] * 12
        mbs[0] = mb
        sched = SimpleNamespace(
            disaggregation_mode=DisaggregationMode.PREFILL,
            disagg_prefill_bootstrap_queue=SimpleNamespace(
                kv_manager=SimpleNamespace(_pipeline=SimpleNamespace(early_close=True))
            ),
            mbs=mbs,
            last_mbs=[None] * 12,
            disagg_prefill_transfer_queue=[],
            _deferred_chunked_sender_aborts=[],
            _pp_transfer_votes={} if tp_rank == 0 else None,
            _pp_next_vote_id=0,
            attn_cp_cpu_group="cp",
            attn_tp_cpu_group="tp",
            kv_checksum_computer=None,
        )

        def _take(s=sched):
            vid = s._pp_next_vote_id
            s._pp_next_vote_id += 1
            return vid

        sched._pp_take_vote_id = _take
        record_pp_control_mb_id(sched, 4)

        with (
            envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True),
            get_parallel().override(
                pp_size=8,
                pp_rank=7,
                pp_async_batch_depth=4,
                attn_tp_size=2,
                attn_tp_rank=tp_rank,
                attn_cp_size=1,
                attn_cp_rank=0,
            ),
            patch(
                "sglang_tpu.hooks.pp_early_transfer_poll.poll_and_all_reduce_attn_cp_tp_group",
                side_effect=fake_poll_reduce,
            ),
        ):
            res = early_poll_prefill_transferred_ids(lambda _s: {}, sched)

        assert res == {}
        assert sched._pp_next_vote_id == 2
        assert req_a.pp_transfer_vote_id == 0
        assert req_b.pp_transfer_vote_id == 1

    assert polled_rooms_by_rank == {0: [11, 12], 1: [11, 12]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
