"""CPU tests for SGLANG_TPU_PP_EARLY_TRANSFER_POLL (early Raiden transfer voting)."""

from __future__ import annotations

import threading
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.disaggregation.raiden.pool_transfer import RaidenPoolTransfer
from sglang_tpu.disaggregation.raiden.sender import (
    RaidenKVSender,
    _first_repeated_block,
)
from sglang_tpu.envs import envs
from sglang_tpu.hooks import _collect_runtime_hooks
from sglang_tpu.hooks.pp_early_transfer_poll import (
    early_poll_prefill_transferred_ids,
    record_pp_control_mb_id,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PAGE_SIZE = 16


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


class _SimPoolTransfer(RaidenPoolTransfer):
    """Minimal harness subclass binding the real ``RaidenPoolTransfer``
    ``_check_early_close_entry_locked``, ``verify_early_close_ready``, and
    ``finalize_send`` methods without spawning real ZMQ/Raiden engines."""

    def __init__(self, mgr: _SimKVMgr, *, early_close: bool = True):
        self.manager = mgr
        self.lock = threading.Lock()
        self.early_close = early_close
        self.stage_parts = False
        self.side = None
        self.rank = mgr.pp_rank
        self.sent: dict[int, dict] = {}
        self.done_send: set[int] = set()
        self.failed: set[int] = set()
        self.early: dict[int, dict] = {}
        self.replies: dict[int, dict] = {}
        self.stage: dict[int, dict] = {}
        self.late_aux_announced: list[int] = []

    def _validate_room(self, room: int) -> None:
        pass

    def _reply_part(self, room: int, part: dict) -> None:
        pass

    def _reply(self, room: int) -> None:
        pass

    def _announce_aux(self, room: int) -> None:
        self.late_aux_announced.append(room)

    def _abort_room(self, room: int, reason: str) -> None:
        mgr = self.manager
        self.failed.add(room)
        mgr._aborted.add(room)
        mgr._failed.add(room)
        mgr._status[room] = KVPoll.Failed
        mgr.abort_reasons[room] = reason


class _SimKVMgr:
    """In-memory Raiden KV manager driving real ``RaidenKVSender`` +
    ``RaidenPoolTransfer.verify_early_close_ready`` / ``finalize_send``."""

    def __init__(
        self,
        *,
        pp_rank: int,
        pp_size: int,
        early_close: bool = True,
        state_types: tuple = (),
        customized_info_enabled: bool = False,
        is_dummy_cp_rank: bool = False,
    ):
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.is_dummy_cp_rank = is_dummy_cp_rank
        self.customized_info_enabled = customized_info_enabled
        self.chunked_transfer = False
        self.bootstrap_timeout = 10_000.0
        self._dcp_pack_max_tokens = None
        self.deferred_bootstrap = None
        self.request_status: dict[int, KVPoll] = {}
        self.failure_lock = threading.Lock()
        self.failure_records: dict[int, str] = {}
        self._staging_ctx = None
        self._state_lock = threading.Lock()
        self._aborted: set[int] = set()
        self._failed: set[int] = set()
        self._status: dict[int, KVPoll] = {}
        self._settle_ticks: dict[int, int | None] = {}
        self._settle_status: dict[int, KVPoll] = {}
        self._drain_ticks: dict[int, int | None] = {}
        self._tick = 0
        self._prefill = SimpleNamespace(
            send_blocks={},
            send_block_set={},
            send_swa_blocks={},
            send_draft_swa_blocks={},
            send_state_rows={},
        )
        self.abort_reasons: dict[int, str] = {}
        self.kv_args = SimpleNamespace(
            state_types=state_types,
            state_sub_pools=tuple(None for _ in state_types),
            aux_data_ptrs=[],
            aux_item_lens=[],
        )
        self._pipeline = _SimPoolTransfer(self, early_close=early_close)

    def register_room(
        self,
        room: int,
        *,
        settle_tick: int | None,
        status: KVPoll = KVPoll.Success,
        drain_tick: int | None = None,
        prior_send_blocks: list[int] | None = None,
        early_close_full: list[int] | None = None,
        early_close_side: list[int] | None = None,
        early_close_aux: bytes = b"tok0",
    ) -> None:
        self._settle_ticks[room] = settle_tick
        self._settle_status[room] = status
        self._drain_ticks[room] = drain_tick
        self._status[room] = KVPoll.Transferring
        if prior_send_blocks:
            self._prefill.send_blocks[room] = list(prior_send_blocks)
            self._prefill.send_block_set[room] = set(prior_send_blocks)
        if early_close_full is not None and self._pipeline.early_close:
            self._pipeline.sent[room] = {
                "full": list(early_close_full),
                "start": 0,
                "skip": 0,
                "all_full": list(early_close_full),
                "parts": 0,
                "side": list(early_close_side or []),
                "aux": early_close_aux,
                "registered": True,
                "replied": set(),
            }

    def set_tick(self, tick: int) -> None:
        self._tick = tick

    def _drain_engine(self) -> None:
        for room, settle_tick in self._settle_ticks.items():
            if room in self._aborted or room in self._failed:
                continue
            if settle_tick is not None and self._tick >= settle_tick:
                if self._settle_status[room] == KVPoll.Failed:
                    self._failed.add(room)
                    self._pipeline.failed.add(room)
                    self._status[room] = KVPoll.Failed
                else:
                    self._pipeline.done_send.add(room)
                    self._status[room] = KVPoll.Success

    def is_aborted(self, room: int) -> bool:
        return room in self._aborted

    def is_failed(self, room: int) -> bool:
        return room in self._failed

    def is_send_done(self, room: int) -> bool:
        return room in self._pipeline.done_send and room not in self._failed

    def check_status(self, room: int) -> KVPoll:
        return self._status.get(room, KVPoll.Transferring)

    def update_status(self, room: int, status: KVPoll) -> None:
        if room not in self._aborted and room not in self._failed:
            self._status[room] = status

    def sender_has_active_io(self, room: int) -> bool:
        drain = self._drain_ticks.get(room)
        return drain is not None and self._tick < drain

    def finish_bootstrap_if_decode_requested(self, room: int) -> bool:
        return False

    def fail_decode_silence(self, room: int, init_time: float, timeout: float) -> bool:
        return False

    def send_done_time(self, room: int):
        return 1.0

    def take_pipeline_transferred_page_counts(self, room: int):
        item = self._pipeline.sent.get(room)
        if item is None:
            return (0, 0)
        return (len(item["full"]), len(item["side"]))

    def _swa_blocks_from_state_indices(self, state_indices):
        return []

    def _draft_swa_blocks_from_state_indices(self, state_indices):
        return []

    def _state_rows_from_state_indices(self, state_indices):
        return []

    def append_send_blocks(
        self,
        room: int,
        block_ids: list[int],
        swa_block_ids=None,
        state_block_ids=None,
        draft_swa_block_ids=None,
    ):
        with self._state_lock:
            if room in self._aborted:
                return None
            accumulated = self._prefill.send_blocks.setdefault(room, [])
            listed = self._prefill.send_block_set.setdefault(room, set())
            start = len(accumulated)
            repeated = _first_repeated_block(accumulated, listed, block_ids)
            if repeated is not None:
                self._pipeline._abort_room(room, f"duplicate page {repeated[0]}")
                return None
            accumulated.extend(block_ids)
            listed.update(block_ids)
            if swa_block_ids is not None:
                self._prefill.send_swa_blocks[room] = list(swa_block_ids)
            return start

    def finalize_send(self, room: int, aux_index: int | None) -> bool:
        # Stub read_aux_blob so finalize_send receives a non-empty result-point
        # aux blob without needing raw native pointers in CPU unit tests.
        with patch(
            "sglang_tpu.disaggregation.raiden.pool_transfer.read_aux_blob",
            return_value=b"tok0",
        ):
            return self._pipeline.finalize_send(room, aux_index)

    def _mark_aborted_locked(self, room: int) -> None:
        self._aborted.add(room)

    def _fail_room_unless_failed_locked(self, room: int, reason: str) -> None:
        self._failed.add(room)
        self.abort_reasons.setdefault(room, reason)

    def _reply_room_failed(self, *, room: int, endpoint, reason: str) -> None:
        pass

    def notify_decode_room_failed(self, room: int) -> None:
        pass

    def _drop_room_state(self, room: int, clear_failure_record: bool = False) -> None:
        pass

    def clear_status(self, room: int) -> None:
        self._status.pop(room, None)
        self.request_status.pop(room, None)

    def _forget_sends(self, room: int) -> None:
        pass

    def _maybe_ack_drained_abort(self, room: int) -> None:
        pass

    def clear_room(self, room: int) -> None:
        self._pipeline.sent.pop(room, None)
        self._pipeline.done_send.discard(room)
        self._pipeline.failed.discard(room)


def _make_raiden_sender(
    kv_mgr: _SimKVMgr,
    room: int,
    *,
    max_transfer_tokens: int | None = None,
) -> RaidenKVSender:
    sender = RaidenKVSender.__new__(RaidenKVSender)
    sender.kv_mgr = kv_mgr
    sender.bootstrap_room = room
    sender.aux_index = 0
    sender.init_time = 0.0
    sender._transfer_start_time = None
    sender._last_chunk = True
    sender._started = False
    sender._decode_told = False
    sender._transfer_num_kv_indices = 0
    sender._transfer_num_state_indices = 0
    sender._pipeline_counts_snapshotted = False
    sender._transfer_metric = SimpleNamespace(transfer_latency_s=None)
    sender.transfer_finish_time = None
    sender.conclude_state = None
    sender._max_transfer_tokens = max_transfer_tokens
    if max_transfer_tokens is not None:
        sender.get_max_transfer_tokens = lambda: max_transfer_tokens
    return sender


class _SimpleAllocator:
    page_size = _PAGE_SIZE

    def translate_kv_indices_for_transfer(self, kv_indices: torch.Tensor):
        return kv_indices


def _fill_req_pages(req_to_token: torch.Tensor, row_idx: int, pages: list[int]) -> None:
    pos = 0
    for page in pages:
        base = page * _PAGE_SIZE
        req_to_token[row_idx, pos : pos + _PAGE_SIZE] = torch.arange(
            base, base + _PAGE_SIZE, dtype=torch.int32
        )
        pos += _PAGE_SIZE


def _make_req(
    rid: str,
    *,
    bootstrap_room: int,
    sender,
    req_pool_idx: int,
    num_tokens: int = 2 * _PAGE_SIZE,
    extend_end: int | None = None,
    start_send_idx: int = 0,
    disagg_decode_prefix_len: int = 0,
    return_logprob: bool = False,
    return_sampling_mask: bool = False,
    grammar=None,
    pending_bootstrap: bool = False,
    metadata_buffer_index: int = 0,
    customized_info=None,
    custom_logit_processor=None,
    discard_output_reason=None,
):
    return SimpleNamespace(
        rid=rid,
        bootstrap_room=bootstrap_room,
        disagg_kv_sender=sender,
        kv=SimpleNamespace(req_pool_idx=req_pool_idx),
        origin_input_ids=list(range(num_tokens)),
        extend_end=num_tokens if extend_end is None else extend_end,
        start_send_idx=start_send_idx,
        disagg_decode_prefix_len=disagg_decode_prefix_len,
        pp_transfer_vote_id=None,
        pp_drain_vote_id=None,
        return_logprob=return_logprob,
        return_sampling_mask=return_sampling_mask,
        grammar=grammar,
        pending_bootstrap=pending_bootstrap,
        metadata_buffer_index=metadata_buffer_index,
        customized_info=customized_info,
        custom_logit_processor=custom_logit_processor,
        discard_output_reason=discard_output_reason,
        to_finish=None,
        finished_reason=None,
        finished=lambda: False,
        aborted_at_iter=None,
        client_abort_at_iter=None,
    )


class _StageSim:
    """One pipeline stage executing event_loop_pp_disagg_prefill steps with
    real ``RaidenKVSender`` and ``RaidenPoolTransfer`` verification/finalize."""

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
        self.enable_staging = False
        self.enable_overlap = False
        self.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
        self.tree_cache = SimpleNamespace(linker=None)
        self.kv_mgr = _SimKVMgr(
            pp_rank=pp_rank, pp_size=pp_size, early_close=early_close
        )
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(kv_manager=self.kv_mgr)
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.zeros((32, 8 * _PAGE_SIZE), dtype=torch.int32)
        )
        self.token_to_kv_pool_allocator = _SimpleAllocator()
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
                # No stage may silently discard a local Failed behind a Success
                # consensus: this enforces the core post-result voting contract.
                local_poll = req.disagg_kv_sender.poll()
                if not failed:
                    assert local_poll == KVPoll.Success, (
                        f"stage {self.pp_rank} hid local {local_poll} behind "
                        f"Success consensus for {req.rid} at iter {iter_idx}"
                    )
                req.disagg_kv_sender.clear()
                self.held_kv_rids.discard(req.rid)
                released_now.append((req.rid, failed))
            else:
                remaining.append(req)
        self.disagg_prefill_transfer_queue = remaining
        if released_now:
            self.released_events[iter_idx] = released_now
        self._pp_pd_forget_transfer_votes(consensus)

    def _send_kv_chunk_last(self, req) -> None:
        end_idx = min(req.extend_end, len(req.origin_input_ids))
        raw = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, req.start_send_idx : end_idx
        ]
        pages = (raw[::_PAGE_SIZE] // _PAGE_SIZE).numpy().astype(np.int32)
        req.disagg_kv_sender.should_send_kv_chunk(len(pages), True)
        req.disagg_kv_sender.send(pages)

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
        self.kv_mgr.set_tick(wall_tick)

        # Simulate lockstep AbortReq ingestion at the top of iter_idx (before
        # _pp_pd_get_prefill_transferred_ids, matching event_loop_pp_disagg_prefill).
        for batch in self.mbs:
            if batch is not None:
                for req in batch.reqs:
                    if (
                        req.client_abort_at_iter is not None
                        and iter_idx >= req.client_abort_at_iter
                        and req.to_finish is None
                    ):
                        req.to_finish = FINISH_ABORT("Client aborted")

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
                if req.to_finish is not None or (
                    req.aborted_at_iter is not None and iter_idx >= req.aborted_at_iter
                ):
                    req.disagg_kv_sender.abort()
                    self._deferred_chunked_sender_aborts.append(req)
                else:
                    self.result_processed_iter[req.rid] = iter_idx
                    self.disagg_prefill_transfer_queue.append(req)
                    self._send_kv_chunk_last(req)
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

    stage_batches: list[dict[int, SimpleNamespace]] = [{} for _ in range(pp_size)]
    next_row = 0
    for m, specs in batch_schedule.items():
        for spec_idx, spec in enumerate(specs):
            row_idx = next_row
            next_row += 1
            for p in range(pp_size):
                room = spec.get("room", 1000 + m * 10 + spec_idx)
                settle = spec["settle_tick"]
                if callable(settle):
                    settle = settle(p)
                status = spec.get("status", KVPoll.Success)
                if callable(status):
                    status = status(p)
                drain = spec.get("drain_tick")
                if callable(drain):
                    drain = drain(p)
                pages = spec.get("pages", [10 + row_idx * 2, 11 + row_idx * 2])
                if callable(pages):
                    pages = pages(p)
                prior = spec.get("prior_send_blocks")
                if callable(prior):
                    prior = prior(p)
                early_pages = spec.get("early_close_full", pages)
                if callable(early_pages):
                    early_pages = early_pages(p)
                early_aux = spec.get("early_close_aux", b"tok0")
                if callable(early_aux):
                    early_aux = early_aux(p)
                start_send_idx = spec.get(
                    "start_send_idx", len(prior or []) * _PAGE_SIZE
                )
                if callable(start_send_idx):
                    start_send_idx = start_send_idx(p)

                _fill_req_pages(
                    stages[p].req_to_token_pool.req_to_token, row_idx, pages
                )
                stages[p].kv_mgr.register_room(
                    room,
                    settle_tick=settle,
                    status=status,
                    drain_tick=drain,
                    prior_send_blocks=prior,
                    early_close_full=early_pages,
                    early_close_aux=early_aux,
                )
                sender = _make_raiden_sender(stages[p].kv_mgr, room)
                num_tokens = len(pages) * _PAGE_SIZE
                extend_end = _PAGE_SIZE if spec.get("is_chunked") else num_tokens
                r = _make_req(
                    spec["rid"],
                    bootstrap_room=room,
                    sender=sender,
                    req_pool_idx=row_idx,
                    num_tokens=num_tokens,
                    extend_end=extend_end,
                    start_send_idx=start_send_idx,
                    return_logprob=spec.get("return_logprob", False),
                    return_sampling_mask=spec.get("return_sampling_mask", False),
                    grammar=spec.get("grammar"),
                    pending_bootstrap=spec.get("pending_bootstrap", False),
                    metadata_buffer_index=spec.get("metadata_buffer_index", 0),
                )
                r.aborted_at_iter = spec.get("aborted_at_iter")
                r.client_abort_at_iter = spec.get("client_abort_at_iter")
                batch_obj = stage_batches[p].setdefault(
                    m,
                    SimpleNamespace(
                        forward_mode=ForwardMode.EXTEND, reqs=[], chunked_req=None
                    ),
                )
                batch_obj.reqs.append(r)
                if spec.get("is_chunked"):
                    batch_obj.chunked_req = r

    with patch.object(dist, "get_world_size", return_value=1):
        for wall_tick in range(total_wall_ticks):
            for p in range(pp_size):
                iter_idx = wall_tick - p
                if iter_idx < 0:
                    continue
                stages[p].step(
                    iter_idx=iter_idx,
                    wall_tick=wall_tick,
                    launch_batch=stage_batches[p].get(iter_idx),
                )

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
    Default OFF delays PP0 release to iter 20; SGLANG_TPU_PP_EARLY_TRANSFER_POLL=1
    releases at iter 13 (exact pp_size - 1 = 7 iterations saved) with identical
    release iterations and capacity digests across all 8 stages."""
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
    """Even when every stage's Raiden transfer finishes immediately after launch,
    PP0 never emits consensus before iter m + 12 so _pp_process_batch_result(m)
    always runs first on every stage."""
    schedule = {
        0: [{"rid": "instant-0", "room": 200, "settle_tick": 0}],
    }
    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
        stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=35)

    assert stages[0].result_processed_iter["instant-0"] == 11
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


def test_early_poll_blocks_premature_success_on_pp7_finalize_page_mismatch():
    """Adversarial P0 race test: early Raiden transfers succeed on all 8 stages
    by wall_tick=11, but PP7's early-closed pages differ from the pages
    _send_kv_chunk will pass to finalize_send() at iter 11.

    PP7 MUST withhold its early Success vote (deferring to post-result
    finalize_send), PP0 MUST NOT emit an early Success consensus, and once PP7
    rejects the room at iter 11, ALL 8 stages MUST release failed=True in
    lockstep."""
    schedule = {
        0: [
            {
                "rid": "mismatch-pp7",
                "room": 350,
                "settle_tick": 0,
                "pages": lambda p: [10, 99] if p == 7 else [10, 11],
                "early_close_full": [10, 11],
            }
        ],
    }
    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
        stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=40)

    # PP7 withheld early Success -> PP0 did NOT release at iter 12..19 ->
    # PP7 rejected in finalize_send() at iter 11 (wall_tick 18), voted Failed at
    # iter 12 (wall_tick 19), and ALL 8 stages released failed=True at iter 20!
    assert stages[0].released_events == {20: [("mismatch-pp7", True)]}
    assert 350 in stages[7].kv_mgr.abort_reasons
    assert "differ from the result point's" in stages[7].kv_mgr.abort_reasons[350]
    assert stages[7]._pp_early_poll_telemetry.early_votes_deferred > 0
    for stage in stages:
        assert stage.released_events == {20: [("mismatch-pp7", True)]}
        assert stage.held_kv_rids == set()
        assert stage._pp_transfer_votes._local == {}


def test_early_poll_blocks_premature_success_when_pp7_missing_aux_until_result():
    """Adversarial test: when PP7 closed early without first-token aux (the
    tokens_copied size-mismatch path), PP7 withholds early Success until
    finalize_send() announces late_aux at iter 11, then releases cleanly."""
    schedule = {
        0: [
            {
                "rid": "late-aux-pp7",
                "room": 360,
                "settle_tick": 0,
                "early_close_aux": lambda p: b"" if p == 7 else b"tok0",
            }
        ],
    }
    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
        stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=40)

    # PP7 waited for finalize_send() to announce late_aux at iter 11 before
    # voting Success at iter 12 -> released at iter 20 (NOT iter 12!).
    assert stages[7].kv_mgr._pipeline.late_aux_announced == [360]
    assert stages[0].released_events == {20: [("late-aux-pp7", False)]}
    assert stages[7]._pp_early_poll_telemetry.early_votes_deferred > 0


def test_early_poll_blocks_premature_success_on_duplicate_page_in_final_chunk():
    """Adversarial test: a repeated full KV page between prior send_blocks and
    the final chunk will fail append_send_blocks() at iter 11; PP7 detects it
    before early voting and propagates KVPoll.Failed to all 8 stages."""
    schedule = {
        0: [
            {
                "rid": "dup-page-pp7",
                "room": 370,
                "settle_tick": 0,
                "pages": lambda p: [10, 10] if p == 7 else [10, 11],
                "prior_send_blocks": [10],
                "start_send_idx": _PAGE_SIZE,
                "early_close_full": lambda p: [10, 10] if p == 7 else [10, 11],
            }
        ],
    }
    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
        stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=40)

    assert stages[0].released_events == {20: [("dup-page-pp7", True)]}
    assert "duplicate page 10" in stages[7].kv_mgr.abort_reasons[370]
    assert stages[7]._pp_early_poll_telemetry.early_votes_deferred > 0


def test_early_poll_inflight_abort_after_early_votes_never_releases_as_success():
    """Adversarial test: all 8 stages verify and publish early Success (0) votes
    by wall_tick 11, then a client AbortReq is ingested on iter 10 (before the
    result point at iter 11). Every stage must evict the early vote, retire the
    request as aborted without entering transfer_queue, and never emit a
    Success release."""
    schedule = {
        0: [
            {
                "rid": "abort-after-early-vote",
                "room": 380,
                "settle_tick": 0,
                "client_abort_at_iter": 10,
                "drain_tick": 22,
            }
        ],
        2: [{"rid": "normal-after-abort", "room": 381, "settle_tick": 14}],
    }
    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
        stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=45)

    assert stages[0].released_events == {15: [("normal-after-abort", False)]}
    assert any(
        "abort-after-early-vote" in rids for rids in stages[0].drained_events.values()
    )
    for stage in stages:
        assert stage.held_kv_rids == set()
        assert stage._pp_transfer_votes._local == {}
    assert all(not peer for peer in stages[0]._pp_transfer_votes._peers.values())


def test_early_poll_skips_middle_chunks_and_ineligible_requests():
    """Middle chunks (req is batch.chunked_req) are never polled early; requests
    requiring result-point metadata stay on the standard post-result path."""
    schedule = {
        0: [{"rid": "chunked-a", "room": 400, "settle_tick": 0, "is_chunked": True}],
        1: [
            {"rid": "chunked-a", "room": 401, "settle_tick": 13, "is_chunked": False},
            {
                "rid": "logprob-req",
                "room": 402,
                "settle_tick": 13,
                "return_logprob": True,
            },
            {
                "rid": "grammar-req",
                "room": 403,
                "settle_tick": 13,
                "grammar": object(),
            },
        ],
    }
    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
        stages = _run_8stage_sim(batch_schedule=schedule, total_wall_ticks=45)

    assert stages[0].released_events == {
        14: [("chunked-a", False)],
        21: [("logprob-req", False), ("grammar-req", False)],
    }


def test_early_poll_cleans_up_aborted_inflight_votes_without_leak():
    """An in-flight final-chunk request that votes early and then aborts at its
    result point evicts its orphan pp_transfer_vote_id from PPConsensusStore on
    every stage while draining via pp_drain_vote_id."""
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
        1: [{"rid": "retry-rid", "room": 778, "settle_tick": 13}],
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
    kv_mgr = _SimKVMgr(pp_rank=0, pp_size=max(pp_size, 1), early_close=early_close)
    kv_mgr.register_room(900, settle_tick=0, early_close_full=[10, 11])
    sender = _make_raiden_sender(kv_mgr, 900)
    req = _make_req("r0", bootstrap_room=900, sender=sender, req_pool_idx=0)
    mb = SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req], chunked_req=None)
    loop_size = max(pp_size + depth, 2)
    sched = SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL,
        disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=kv_mgr),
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
    assert req.pp_transfer_vote_id is None


@pytest.mark.parametrize(
    "case",
    [
        "fake_sender",
        "non_final_extend_end",
        "eagle_spec",
        "external_linker",
        "mamba_state_type",
        "customized_info_enabled",
        "req_customized_info",
        "enable_staging",
        "enable_overlap",
        "prefill_complete_policy",
        "segmented_max_transfer_tokens",
    ],
)
def test_early_poll_excludes_unsupported_senders_and_result_modes(case: str):
    """Requests or server modes whose result point runs extra metadata, staging,
    linker discard, segmented sends, or non-SWA state stay off early voting."""
    state_types = (StateType.MAMBA,) if case == "mamba_state_type" else ()
    kv_mgr = _SimKVMgr(
        pp_rank=0,
        pp_size=8,
        early_close=True,
        state_types=state_types,
        customized_info_enabled=(case == "customized_info_enabled"),
    )
    kv_mgr.register_room(950, settle_tick=0, early_close_full=[10, 11])
    if case == "fake_sender":
        sender = FakeKVSender.__new__(FakeKVSender)
        sender.bootstrap_room = 950
    else:
        sender = _make_raiden_sender(
            kv_mgr,
            950,
            max_transfer_tokens=(
                128 if case == "segmented_max_transfer_tokens" else None
            ),
        )
    req = _make_req(
        f"r-{case}",
        bootstrap_room=950,
        sender=sender,
        req_pool_idx=0,
        extend_end=_PAGE_SIZE if case == "non_final_extend_end" else 2 * _PAGE_SIZE,
        customized_info={"k": [1]} if case == "req_customized_info" else None,
    )
    mb = SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req], chunked_req=None)
    mbs = [mb] + [None] * 11
    sched = SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL,
        disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=kv_mgr),
        mbs=mbs,
        last_mbs=[None] * 12,
        disagg_prefill_transfer_queue=[],
        _deferred_chunked_sender_aborts=[],
        _pp_transfer_votes={},
        _pp_next_vote_id=0,
        kv_checksum_computer=None,
        enable_staging=(case == "enable_staging"),
        enable_overlap=(case == "enable_overlap"),
        spec_algorithm=SimpleNamespace(is_eagle=lambda: case == "eagle_spec"),
        tree_cache=SimpleNamespace(
            linker=object() if case == "external_linker" else None
        ),
        attn_cp_cpu_group=None,
        attn_tp_cpu_group=None,
    )
    sched._pp_take_vote_id = lambda: 0
    record_pp_control_mb_id(sched, 4)

    policy = "prefill_complete" if case == "prefill_complete_policy" else "bootstrap"
    with (
        envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True),
        get_parallel().override(
            pp_size=8,
            pp_rank=0,
            pp_async_batch_depth=4,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
        ),
        patch(
            "sglang_tpu.hooks.pp_early_transfer_poll.get_disagg",
            return_value=SimpleNamespace(
                disaggregation_decode_allocation_policy=policy
            ),
        ),
    ):
        early_poll_prefill_transferred_ids(lambda _s: {}, sched)

    assert req.pp_transfer_vote_id is None
    assert sched._pp_transfer_votes == {}


def test_raiden_sender_send_guards_early_poll_counts_and_failure_exits():
    """RaidenKVSender.send() preserves snapshotted pipeline page counts and
    clears conclude_state on finalize_send failure, append_send_blocks failure,
    and aborted room."""
    # Case 1: finalize_send returns False.
    kv_mgr = SimpleNamespace(
        is_dummy_cp_rank=False,
        is_aborted=lambda room: False,
        chunked_transfer=False,
        _pipeline=None,
        append_send_blocks=lambda room, blocks, **kw: 0,
        finalize_send=lambda room, aux_index: False,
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
    assert sender._transfer_num_kv_indices == 7
    assert sender._transfer_num_state_indices == 2
    assert sender.conclude_state is None

    # Case 2: append_send_blocks returns None (duplicate page / mid-send abort).
    kv_mgr.append_send_blocks = lambda room, blocks, **kw: None
    sender.conclude_state = KVPoll.Success
    sender._started = False
    sender.send(np.array([10, 10], dtype=np.int32))
    assert sender.conclude_state is None

    # Case 3: room already aborted.
    kv_mgr.is_aborted = lambda room: True
    sender.conclude_state = KVPoll.Success
    sender.send(np.array([10, 11], dtype=np.int32))
    assert sender.conclude_state is None


def test_early_poll_hook_gated_and_excluded_from_compile_cache():
    """SGLANG_TPU_PP_EARLY_TRANSFER_POLL defaults OFF (registering no hooks),
    registers cleanly when ON, and does not alter the TPU compile-cache key."""
    from sglang_tpu.compile_cache import tpu_kernel_inputs_digest

    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(False):
        digest_off = tpu_kernel_inputs_digest()
        targets_off = {target for target, _, _ in _collect_runtime_hooks()}
        assert (
            "sglang.srt.managers.scheduler.Scheduler._pp_pd_get_prefill_transferred_ids"
            not in targets_off
        )

    with envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True):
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

    assert digest_on == digest_off


def test_early_poll_blocks_premature_success_when_non_zero_tp_rank_fails_verification():
    """With attn_tp_size=2, if TP rank 0 passes page verification but TP rank 1
    fails verification, the MIN reduction across TP returns Transferring so
    rank 0 does NOT publish an early Success vote, while both ranks keep
    identical sender order and _pp_next_vote_id."""
    per_rank_raw_polls: dict[int, list[KVPoll]] = {}
    polled_rooms_by_rank: dict[int, list[int]] = {}

    def build_rank_sched(tp_rank: int):
        kv_mgr = _SimKVMgr(pp_rank=7, pp_size=8, early_close=True)
        kv_mgr.set_tick(20)
        # Room 11 matches on both ranks; room 12 mismatches ONLY on TP rank 1!
        kv_mgr.register_room(11, settle_tick=0, early_close_full=[10, 11])
        kv_mgr.register_room(12, settle_tick=0, early_close_full=[20, 21])
        req_to_token = torch.zeros((4, 4 * _PAGE_SIZE), dtype=torch.int32)
        _fill_req_pages(req_to_token, 0, [10, 11])
        _fill_req_pages(req_to_token, 1, [20, 99] if tp_rank == 1 else [20, 21])
        req_a = _make_req(
            "r-a",
            bootstrap_room=11,
            sender=_make_raiden_sender(kv_mgr, 11),
            req_pool_idx=0,
        )
        req_b = _make_req(
            "r-b",
            bootstrap_room=12,
            sender=_make_raiden_sender(kv_mgr, 12),
            req_pool_idx=1,
        )
        mb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, reqs=[req_a, req_b], chunked_req=None
        )
        mbs = [mb] + [None] * 11
        sched = SimpleNamespace(
            disaggregation_mode=DisaggregationMode.PREFILL,
            disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=kv_mgr),
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
            token_to_kv_pool_allocator=_SimpleAllocator(),
            mbs=mbs,
            last_mbs=[None] * 12,
            disagg_prefill_transfer_queue=[],
            _deferred_chunked_sender_aborts=[],
            _pp_transfer_votes={} if tp_rank == 0 else None,
            _pp_next_vote_id=0,
            attn_cp_cpu_group="cp",
            attn_tp_cpu_group="tp",
            kv_checksum_computer=None,
            enable_staging=False,
            enable_overlap=False,
            spec_algorithm=SimpleNamespace(is_eagle=lambda: False),
            tree_cache=SimpleNamespace(linker=None),
        )

        def _take(s=sched):
            vid = s._pp_next_vote_id
            s._pp_next_vote_id += 1
            return vid

        sched._pp_take_vote_id = _take
        record_pp_control_mb_id(sched, 4)
        return sched, req_a, req_b

    sched0, req_a0, req_b0 = build_rank_sched(0)
    sched1, req_a1, req_b1 = build_rank_sched(1)

    # First capture each rank's adapted local polls (matching _poll_with_failure_injection).
    def capture_local(tp_rank: int, adapters):
        polled_rooms_by_rank[tp_rank] = [a.bootstrap_room for a in adapters]
        per_rank_raw_polls[tp_rank] = [a.poll() for a in adapters]
        return per_rank_raw_polls[tp_rank]

    for tp_rank, sched in ((0, sched0), (1, sched1)):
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
                side_effect=lambda adapters, _cp, _tp, r=tp_rank: capture_local(
                    r, adapters
                ),
            ),
        ):
            early_poll_prefill_transferred_ids(lambda _s: {}, sched)

    assert polled_rooms_by_rank == {0: [11, 12], 1: [11, 12]}
    assert per_rank_raw_polls[0] == [KVPoll.Success, KVPoll.Success]
    # Rank 1 downgraded room 12 to Transferring and cleared conclude_state!
    assert per_rank_raw_polls[1] == [KVPoll.Success, KVPoll.Transferring]
    assert req_b1.disagg_kv_sender.conclude_state is None
    assert sched0._pp_next_vote_id == sched1._pp_next_vote_id == 2
    assert (req_a0.pp_transfer_vote_id, req_b0.pp_transfer_vote_id) == (0, 1)
    assert (req_a1.pp_transfer_vote_id, req_b1.pp_transfer_vote_id) == (0, 1)

    # Now apply the real MIN reduction across TP ranks 0 and 1 on rank 0:
    reduced = [
        min(p0, p1)
        for p0, p1 in zip(per_rank_raw_polls[0], per_rank_raw_polls[1], strict=True)
    ]
    assert reduced == [KVPoll.Success, KVPoll.Transferring]
    sched0._pp_transfer_votes.clear()
    with (
        envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True),
        get_parallel().override(
            pp_size=8,
            pp_rank=7,
            pp_async_batch_depth=4,
            attn_tp_size=2,
            attn_tp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
        ),
        patch(
            "sglang_tpu.hooks.pp_early_transfer_poll.poll_and_all_reduce_attn_cp_tp_group",
            return_value=reduced,
        ),
    ):
        early_poll_prefill_transferred_ids(lambda _s: {}, sched0)

    # Only room 11 (vote_id=0) got an early Success vote; room 12 (vote_id=1)
    # was withheld because TP rank 1 failed finalize_send pre-verification!
    assert sched0._pp_transfer_votes == {0: 0}


@pytest.mark.parametrize(
    ("result_swa", "expect_early_vote"),
    [
        ([50, 51], True),
        ([50, 99], False),
    ],
    ids=["matching_swa_side", "mismatched_swa_side"],
)
def test_early_poll_verifies_hybrid_swa_side_pages_before_voting(
    result_swa: list[int], expect_early_vote: bool
):
    """For hybrid SWA models (StateType.SWA), pre-vote verification checks
    both full-attention pages and SWA side pages against early-closed state;
    a side mismatch withholds the early Success vote so finalize_send() fails
    cleanly at the result point."""
    kv_mgr = _SimKVMgr(
        pp_rank=7, pp_size=8, early_close=True, state_types=(StateType.SWA,)
    )
    kv_mgr._swa_blocks_from_state_indices = lambda state_indices: (
        [int(x) for x in state_indices[0]]
        if state_indices and state_indices[0] is not None
        else []
    )
    kv_mgr.set_tick(20)
    kv_mgr.register_room(
        88,
        settle_tick=0,
        early_close_full=[10, 11],
        early_close_side=[50, 51],
    )
    req_to_token = torch.zeros((2, 4 * _PAGE_SIZE), dtype=torch.int32)
    _fill_req_pages(req_to_token, 0, [10, 11])
    sender = _make_raiden_sender(kv_mgr, 88)
    req = _make_req("r-swa", bootstrap_room=88, sender=sender, req_pool_idx=0)
    mb = SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req], chunked_req=None)
    sched = SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL,
        disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=kv_mgr),
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        token_to_kv_pool_allocator=_SimpleAllocator(),
        mbs=[mb] + [None] * 11,
        last_mbs=[None] * 12,
        disagg_prefill_transfer_queue=[],
        _deferred_chunked_sender_aborts=[],
        _pp_transfer_votes={},
        _pp_next_vote_id=0,
        attn_cp_cpu_group=None,
        attn_tp_cpu_group=None,
        kv_checksum_computer=None,
        enable_staging=False,
        enable_overlap=False,
        spec_algorithm=SimpleNamespace(is_eagle=lambda: False),
        tree_cache=SimpleNamespace(linker=None),
    )
    sched._pp_take_vote_id = lambda: 0
    record_pp_control_mb_id(sched, 4)

    fake_storage = SimpleNamespace(
        resume_units=lambda sub_pool, r, token_start, token_boundary: SimpleNamespace(
            unit_ids=torch.tensor(result_swa, dtype=torch.int32)
        )
    )
    with (
        envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.override(True),
        get_parallel().override(
            pp_size=8,
            pp_rank=7,
            pp_async_batch_depth=4,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
        ),
        patch(
            "sglang_tpu.hooks.pp_early_transfer_poll.kv_storage_of",
            return_value=fake_storage,
        ),
        patch(
            "sglang_tpu.hooks.pp_early_transfer_poll.window_sub_pool_of",
            return_value="swa",
        ),
        patch(
            "sglang_tpu.hooks.pp_early_transfer_poll.poll_and_all_reduce_attn_cp_tp_group",
            side_effect=lambda adapters, _cp, _tp: [a.poll() for a in adapters],
        ),
    ):
        early_poll_prefill_transferred_ids(lambda _s: {}, sched)

    if expect_early_vote:
        assert sched._pp_transfer_votes == {0: 0}
        assert sched._pp_early_poll_telemetry.early_votes_deferred == 0
    else:
        assert sched._pp_transfer_votes == {}
        assert sender.conclude_state is None
        assert sched._pp_early_poll_telemetry.early_votes_deferred == 1
        # At the result point, finalize_send rejects the mismatched SWA pages
        # and the next poll reports KVPoll.Failed.
        sender.should_send_kv_chunk(2, True)
        sender.send(
            np.array([10, 11], dtype=np.int32),
            [np.array(result_swa, dtype=np.int32)],
        )
        assert sender.poll() == KVPoll.Failed
        assert "differ from the result point's" in kv_mgr.abort_reasons[88]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
