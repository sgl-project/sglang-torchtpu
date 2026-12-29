# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Adaptive Hybrid PD Decode + standalone router.

Covers:
1. The shared pure ``decide_hybrid_prefill_route(inputs, cfg)`` policy across
   all 6 decision outcomes and exact threshold boundaries.
2. Decode header/IPC forwarding (``X-Sglang-P0-Inflight``), HTTP 409 +
   ``X-Sglang-Offload-Prefill: 1`` abort handling (non-stream & SSE stream),
   and TP/CP ``MIN`` prefix-hit synchronization.
3. Disaggregated Decode scheduler hooks (intake, offload, retraction, abort,
   ``DecodeReqToTokenPool.size`` clamping, ``is_mixed_chunk=False``, merging
   completed local ``EXTEND`` into ``running_batch``, and parked
   ``chunked_req`` safety).
4. End-to-end async HTTP tests of ``AdaptiveHybridPDRouter`` against mock
   ``P0`` / ``D1`` / ``D2`` backends (cold PD, warm sticky local, router-level
   delta offload, HTTP 409 SSE offload fallback, ``/generate`` first-chunk SSE
   offload fallback, and cold-ramp idle-Decode spill while P0 is busy).
5. Default-OFF baseline invariance and 8-env-var compile-cache key invariance.

Runs on CPU with zero TPU hardware or ``torch_tpu`` imports.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import aiohttp
import fastapi
import pytest
import torch
from aiohttp import web

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import AbortReq, GenerateReqInput
from sglang.srt.managers.schedule_batch import NextBatchPlan
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from sglang_tpu.compile_cache import tpu_kernel_inputs_digest
from sglang_tpu.disaggregation import hybrid_pd_router as hybrid_pd_router_mod
from sglang_tpu.disaggregation.hybrid_pd_router import (
    AdaptiveHybridPDRouter,
    HybridRouterConfig,
    PrefillEndpoint,
)
from sglang_tpu.disaggregation.hybrid_pd_router import parse_args as parse_router_args
from sglang_tpu.experimental import runs_draft_prompt_pass
from sglang_tpu.hooks.hybrid_pd_decode import (
    abort_request_hybrid_decode,
    add_request_to_queue_hybrid_decode,
    allow_hybrid_local_generate_request,
    get_hybrid_decode_state,
    get_next_disagg_decode_batch_hybrid,
    handle_abort_finish_reason_hybrid_decode,
    handle_openai_request_hybrid_decode,
    hook_specs,
    inject_hybrid_router_hints,
)
from sglang_tpu.hybrid_pd_decode import (
    HYBRID_LOCAL_BOOTSTRAP_ROOM_SENTINEL,
    HYBRID_OFFLOAD_HEADER,
    HYBRID_P0_INFLIGHT_HEADER,
    build_offload_payload,
    decode_p0_inflight,
    encode_p0_inflight,
    extract_p0_inflight_from_headers,
    format_offload_message,
    is_hybrid_offload_message,
    parse_offload_message,
    policy_config_from_envs,
    sync_hybrid_prefix_hits,
)
from sglang_tpu.hybrid_pd_policy import (
    REASON_COLD_IDLE_SPILL,
    REASON_LOCAL_WARM,
    REASON_OFFLOAD_BACKLOG,
    REASON_OFFLOAD_BUSY_P90,
    REASON_OFFLOAD_DELTA_CAP,
    REASON_OFFLOAD_MISS,
    HybridPolicyConfig,
    HybridRouteDecision,
    HybridRouteInputs,
    decide_hybrid_prefill_route,
)

# ---------------------------------------------------------------------------
# 1. Pure decide_hybrid_prefill_route() tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "inputs,cfg,expected_local,expected_reason",
    [
        # Warm hit at exact t_local_max boundary (4096) with bs < b_busy_guard.
        (
            HybridRouteInputs(104_096, 100_000, 4096, 3, 0, 0),
            HybridPolicyConfig(),
            True,
            REASON_LOCAL_WARM,
        ),
        # Warm hit exceeding t_local_max by 1 token (4097).
        (
            HybridRouteInputs(104_097, 100_000, 4097, 0, 0, 0),
            HybridPolicyConfig(),
            False,
            REASON_OFFLOAD_DELTA_CAP,
        ),
        # Warm hit when busy (bs == 4) at exact t_busy_max (2048) -> local.
        (
            HybridRouteInputs(102_048, 100_000, 2048, 4, 0, 0),
            HybridPolicyConfig(),
            True,
            REASON_LOCAL_WARM,
        ),
        # Warm hit when busy (bs == 4) exceeding t_busy_max (2049) -> offload p90.
        (
            HybridRouteInputs(102_049, 100_000, 2049, 4, 0, 0),
            HybridPolicyConfig(),
            False,
            REASON_OFFLOAD_BUSY_P90,
        ),
        # Busy tightening disabled when b_busy_guard == 0.
        (
            HybridRouteInputs(104_096, 100_000, 4096, 32, 0, 0),
            HybridPolicyConfig(b_busy_guard=0),
            True,
            REASON_LOCAL_WARM,
        ),
        # Local prefill projected backlog at exact q_local_max (3096 + 1000 == 4096).
        (
            HybridRouteInputs(101_000, 100_000, 1000, 1, 3096, 0),
            HybridPolicyConfig(),
            True,
            REASON_LOCAL_WARM,
        ),
        # Local prefill projected backlog exceeding q_local_max (3097 + 1000 == 4097).
        (
            HybridRouteInputs(101_000, 100_000, 1000, 1, 3097, 0),
            HybridPolicyConfig(),
            False,
            REASON_OFFLOAD_BACKLOG,
        ),
        # Wave-4D overflow repro: concurrent 1500 + 1201 = 2701 > q_local_max=2048.
        (
            HybridRouteInputs(101_201, 100_000, 1201, 1, 1500, 0),
            HybridPolicyConfig(t_local_max=2048, q_local_max=2048),
            False,
            REASON_OFFLOAD_BACKLOG,
        ),
        # Empty queue still admits a single delta <= t_local_max even if q_local_max < delta.
        (
            HybridRouteInputs(104_096, 100_000, 4096, 1, 0, 0),
            HybridPolicyConfig(t_local_max=4096, q_local_max=2048),
            True,
            REASON_LOCAL_WARM,
        ),
        # Local prefill backlog above q_local_max (4097) even with delta=0 -> offload backlog.
        (
            HybridRouteInputs(100_000, 100_000, 0, 0, 4097, 8),
            HybridPolicyConfig(),
            False,
            REASON_OFFLOAD_BACKLOG,
        ),
        # Pure-PD 0-spill mode (t_local_max=0, t_cold_max=0): shrunk warm prompt (delta=0) offloads.
        (
            HybridRouteInputs(10_000, 10_000, 0, 0, 0, 0),
            HybridPolicyConfig(t_local_max=0, t_cold_max=0),
            False,
            REASON_OFFLOAD_DELTA_CAP,
        ),
        # Pure-PD 0-spill mode: cold zero-delta prompt still offloads even when P0 is busy.
        (
            HybridRouteInputs(0, 0, 0, 0, 0, 10),
            HybridPolicyConfig(t_local_max=0, t_cold_max=0),
            False,
            REASON_OFFLOAD_MISS,
        ),
        # t_busy_max=0 blocks even delta=0 when running_decode_bs >= b_busy_guard.
        (
            HybridRouteInputs(10_000, 10_000, 0, 4, 0, 0),
            HybridPolicyConfig(t_local_max=4096, b_busy_guard=4, t_busy_max=0),
            False,
            REASON_OFFLOAD_BUSY_P90,
        ),
        # t_busy_max=0 still allows warm local prefill below b_busy_guard.
        (
            HybridRouteInputs(10_000, 10_000, 0, 3, 0, 0),
            HybridPolicyConfig(t_local_max=4096, b_busy_guard=4, t_busy_max=0),
            True,
            REASON_LOCAL_WARM,
        ),
        # Cold miss when P0 below spill threshold (3 < 4) -> offload miss.
        (
            HybridRouteInputs(8192, 0, 8192, 0, 0, 3),
            HybridPolicyConfig(),
            False,
            REASON_OFFLOAD_MISS,
        ),
        # Cold miss when P0 busy (4 >= 4) and Decode idle (bs == 0) at exact t_cold_max.
        (
            HybridRouteInputs(32768, 0, 32768, 0, 0, 4),
            HybridPolicyConfig(),
            True,
            REASON_COLD_IDLE_SPILL,
        ),
        # Cold miss exceeding t_cold_max (32769) even when P0 busy & Decode idle.
        (
            HybridRouteInputs(32769, 0, 32769, 0, 0, 8),
            HybridPolicyConfig(),
            False,
            REASON_OFFLOAD_MISS,
        ),
        # Cold miss when Decode is NOT idle (bs == 1) -> offload miss.
        (
            HybridRouteInputs(8192, 0, 8192, 1, 0, 8),
            HybridPolicyConfig(),
            False,
            REASON_OFFLOAD_MISS,
        ),
        # Backlog guard takes precedence over cold-idle-spill.
        (
            HybridRouteInputs(8192, 0, 8192, 0, 5000, 8),
            HybridPolicyConfig(),
            False,
            REASON_OFFLOAD_BACKLOG,
        ),
    ],
)
def test_decide_hybrid_prefill_route(inputs, cfg, expected_local, expected_reason):
    decision = decide_hybrid_prefill_route(inputs, cfg)
    assert decision == HybridRouteDecision(
        run_local=expected_local, reason=expected_reason
    )


# ---------------------------------------------------------------------------
# 2. Header/IPC carrier, structured offload payloads, and TP/CP prefix sync
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "headers,expected",
    [
        (None, 0),
        ({}, 0),
        ({HYBRID_P0_INFLIGHT_HEADER: "7"}, 7),
        ({"x-sglang-p0-inflight": "4"}, 4),
        ({HYBRID_P0_INFLIGHT_HEADER: "-3"}, 0),
        ({HYBRID_P0_INFLIGHT_HEADER: "not-an-int"}, 0),
    ],
)
def test_extract_and_codec_p0_inflight(headers, expected):
    parsed = extract_p0_inflight_from_headers(headers)
    assert parsed == expected
    encoded = encode_p0_inflight(parsed)
    decoded, matched = decode_p0_inflight(encoded)
    assert matched is True
    assert decoded == parsed
    assert decode_p0_inflight("10.0.0.1") == (0, False)
    assert decode_p0_inflight(None) == (0, False)


def test_inject_hybrid_router_hints(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL", "1")
    fake_disagg = SimpleNamespace(disaggregation_mode="decode")
    req = SimpleNamespace(headers={HYBRID_P0_INFLIGHT_HEADER: "6"})
    obj = GenerateReqInput(text="hello")

    with patch(
        "sglang_tpu.hooks.hybrid_pd_decode.get_disagg", return_value=fake_disagg
    ):
        inject_hybrid_router_hints(None, obj, req)
    val, matched = decode_p0_inflight(obj.bootstrap_host)
    assert matched is True
    assert val == 6

    # Standard PD requests (with bootstrap_room set) must never be overwritten.
    pd_obj = GenerateReqInput(
        text="hello", bootstrap_host="10.0.0.1", bootstrap_room=12345
    )
    with patch(
        "sglang_tpu.hooks.hybrid_pd_decode.get_disagg", return_value=fake_disagg
    ):
        inject_hybrid_router_hints(None, pd_obj, req)
    assert pd_obj.bootstrap_host == "10.0.0.1"


def test_offload_message_roundtrip():
    inputs = HybridRouteInputs(10_000, 2000, 8000, 5, 1024, 2)
    decision = HybridRouteDecision(run_local=False, reason=REASON_OFFLOAD_DELTA_CAP)
    payload = build_offload_payload(
        inputs, decision, device_prefix_len=1500, host_hit_length=500
    )
    msg = format_offload_message(payload)
    assert is_hybrid_offload_message(msg) is True
    assert is_hybrid_offload_message("plain error") is False

    parsed = parse_offload_message(msg)
    assert parsed is not None
    assert parsed["offload_to_prefill"] is True
    assert parsed["reason"] == REASON_OFFLOAD_DELTA_CAP
    assert parsed["device_prefix_len"] == 1500
    assert parsed["host_hit_length"] == 500
    assert parsed["delta_tokens"] == 8000

    wrapped = json.dumps({"error": {"message": msg}})
    assert parse_offload_message(wrapped) == parsed


def test_sync_hybrid_prefix_hits_uses_min_all_reduce():
    calls = []

    def _fake_all_reduce(tensor, op=None, group=None):
        calls.append((op, group, tensor.tolist()))
        if group == "tp_group":
            tensor[0] = min(int(tensor[0].item()), 4096)
            tensor[1] = min(int(tensor[1].item()), 1024)
        elif group == "cp_group":
            tensor[0] = min(int(tensor[0].item()), 2048)

    sched = SimpleNamespace(
        attn_tp_size=8,
        attn_tp_cpu_group="tp_group",
        attn_cp_size=2,
        attn_cp_cpu_group="cp_group",
    )
    with (
        patch("sglang_tpu.hybrid_pd_decode.dist.is_available", return_value=True),
        patch("sglang_tpu.hybrid_pd_decode.dist.is_initialized", return_value=True),
        patch(
            "sglang_tpu.hybrid_pd_decode.dist.all_reduce",
            side_effect=_fake_all_reduce,
        ),
    ):
        dev, host = sync_hybrid_prefix_hits(
            sched, device_prefix_len=8192, host_hit_length=2048
        )
    assert (dev, host) == (2048, 1024)
    assert len(calls) == 2
    assert all(op == torch.distributed.ReduceOp.MIN for op, _, _ in calls)


# ---------------------------------------------------------------------------
# 3. Decode Scheduler & Entrypoint Hooks
# ---------------------------------------------------------------------------


class _FakeReq:
    def __init__(
        self,
        rid: str,
        input_len: int,
        *,
        bootstrap_room=None,
        bootstrap_host=None,
        finished: bool = False,
    ) -> None:
        self.rid = rid
        self.origin_input_ids = list(range(input_len))
        self.output_ids = []
        self.bootstrap_room = bootstrap_room
        self.bootstrap_host = bootstrap_host
        self.to_finish = None
        self.finished_reason = None
        self.extra_key = None
        self.cache_salt = None
        self.return_logprob = False
        self.is_retracted = False
        self.extend_end = 0
        self.prefix_len = 0
        self.kv = SimpleNamespace(holds_kv=False)
        self.time_stats = SimpleNamespace(set_wait_queue_entry_time=lambda: None)
        self._finished = finished
        self.owner_list = None

    def finish_outside_step(self, reason) -> None:
        self.finished_reason = reason

    def finished(self) -> bool:
        return self._finished or self.finished_reason is not None


class _FakeBatch:
    def __init__(self, reqs=None, forward_mode=ForwardMode.DECODE) -> None:
        self.reqs = list(reqs or [])
        self.forward_mode = forward_mode
        self.batch_is_full = False
        self.chunked_req = None
        self.merged_from = []

    def is_empty(self) -> bool:
        return len(self.reqs) == 0

    def batch_size(self) -> int:
        return len(self.reqs)

    def filter_batch(self, reqs_to_exclude=None) -> None:
        excl = set(reqs_to_exclude or [])
        self.reqs = [r for r in self.reqs if r not in excl and not r.finished()]

    def merge_batch(self, other) -> None:
        self.merged_from.append(other)
        self.reqs.extend(other.reqs)

    def copy(self):
        return self


class _FakeScheduler:
    """Hashable, weak-referenceable scheduler stub for WeakKeyDictionary tests."""

    def __init__(self, **kwargs) -> None:
        self.__dict__.update(kwargs)


def _make_fake_decode_scheduler(
    *,
    device_hit: int = 0,
    host_hit: int = 0,
    running_reqs=None,
    pool_size: int = 32,
    max_running_requests: int = 64,
):
    retired = []
    aborted = []

    def _match_prefix(params):
        return SimpleNamespace(device_prefix_len=device_hit, host_hit_length=host_hit)

    tree_cache = SimpleNamespace(
        disable=False,
        page_size=1,
        match_prefix=_match_prefix,
        window_reprefill_tail_tokens=lambda _req: 0,
        extra_key_map={},
    )
    sched = _FakeScheduler(
        disaggregation_mode=DisaggregationMode.DECODE,
        attn_tp_size=1,
        attn_cp_size=1,
        tree_cache=tree_cache,
        waiting_queue=IndexedReqList(ListKind.WAITING),
        running_reqs=IndexedReqList(ListKind.DECODING),
        running_batch=_FakeBatch(running_reqs or [], ForwardMode.DECODE),
        last_batch=None,
        chunked_req=None,
        processed_tokens_counter=0,
        max_running_requests=max_running_requests,
        is_mixed_chunk=True,
        req_to_token_pool=SimpleNamespace(size=pool_size),
        invariant_checker=SimpleNamespace(expect_output=lambda r: None),
        _set_or_validate_priority=lambda r: True,
        request_retirer=SimpleNamespace(
            retire_unadmitted=lambda r: retired.append(r),
            abort=lambda r, **kw: aborted.append((r, kw)),
        ),
        dp_attn_adapter=SimpleNamespace(maybe_prepare_mlp_sync_batch=lambda b: b),
        stash_chunked_request=MagicMock(),
        update_running_batch=lambda rb: rb,
        get_new_batch_prefill=MagicMock(),
    )
    return sched, retired, aborted


def test_hook_specs_off_vs_on(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL", "0")
    assert hook_specs() == []
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL", "1")
    assert len(hook_specs()) == 7


def test_allow_hybrid_local_generate_request_restores_room(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL", "1")
    sched = SimpleNamespace(disaggregation_mode=DisaggregationMode.DECODE)
    recv_req = SimpleNamespace(rid="r1", bootstrap_room=None)
    observed_rooms = []

    def _orig(self, r):
        observed_rooms.append(r.bootstrap_room)
        return "ok"

    assert allow_hybrid_local_generate_request(_orig, sched, recv_req) == "ok"
    assert observed_rooms == [HYBRID_LOCAL_BOOTSTRAP_ROOM_SENTINEL]
    assert recv_req.bootstrap_room is None


def test_add_request_to_queue_admit_offload_spill_retract_abort(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL", "1")
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_T_LOCAL_MAX", "4096")
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_B_BUSY_GUARD", "2")
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_T_BUSY_MAX", "1024")
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_Q_LOCAL_MAX", "4096")
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_P0_SPILL_INFLIGHT", "4")
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_T_COLD_MAX", "16384")

    orig_calls = []

    def _orig(self, req, is_retracted=False):
        orig_calls.append((req.rid, is_retracted))

    # 1) Standard Raiden PD request (bootstrap_room != None) bypasses hook.
    sched, retired, aborted = _make_fake_decode_scheduler(device_hit=0, host_hit=0)
    raiden_req = _FakeReq("raiden-1", 4096, bootstrap_room=999)
    add_request_to_queue_hybrid_decode(_orig, sched, raiden_req)
    assert orig_calls == [("raiden-1", False)]

    # 2) Cold Turn-0 on idle Decode with P0 busy (p0_inflight=5) -> cold_idle_spill.
    cold_req = _FakeReq(
        "cold-1",
        8192,
        bootstrap_room=HYBRID_LOCAL_BOOTSTRAP_ROOM_SENTINEL,
        bootstrap_host=encode_p0_inflight(5),
    )
    add_request_to_queue_hybrid_decode(_orig, sched, cold_req)
    state = get_hybrid_decode_state(sched)
    assert cold_req.bootstrap_room is None
    assert cold_req.bootstrap_host is None
    assert len(state.local_waiting_queue) == 1
    assert state.telemetry.admitted_by_reason == {REASON_COLD_IDLE_SPILL: 1}
    assert state.local_prefill_queue_tokens(sched) == 8192

    # 3) Next arrival sees backlog 8192 > q_local_max (4096) -> HTTP 409 offload_backlog.
    sched.tree_cache.match_prefix = lambda _p: SimpleNamespace(
        device_prefix_len=4000, host_hit_length=0
    )
    backlog_req = _FakeReq("warm-backlog", 4500)
    add_request_to_queue_hybrid_decode(_orig, sched, backlog_req)
    assert len(retired) == 1
    assert retired[0] is backlog_req
    assert retired[0].finished_reason.status_code == HTTPStatus.CONFLICT
    parsed = parse_offload_message(retired[0].finished_reason.message)
    assert parsed is not None
    assert parsed["reason"] == REASON_OFFLOAD_BACKLOG

    # 4) Abort queued local request clears local_waiting_queue & delta accounting.
    abort_request_hybrid_decode(lambda _s, _r: None, sched, AbortReq(rid="cold-1"))
    assert len(aborted) == 1
    assert "cold-1" not in state.admitted_delta_tokens

    # 5) Busy Decode (bs == 2 >= b_busy_guard=2) rejects delta=2048 > t_busy_max=1024.
    sched2, retired2, _ = _make_fake_decode_scheduler(
        device_hit=8000,
        host_hit=0,
        running_reqs=[_FakeReq("d1", 100), _FakeReq("d2", 100)],
    )
    busy_req = _FakeReq("warm-busy", 10048)
    add_request_to_queue_hybrid_decode(_orig, sched2, busy_req)
    assert len(retired2) == 1
    parsed2 = parse_offload_message(retired2[0].finished_reason.message)
    assert parsed2 is not None
    assert parsed2["reason"] == REASON_OFFLOAD_BUSY_P90

    # 6) Retracted local request re-enters local_waiting_queue without re-offloading.
    retracted_req = _FakeReq("retracted-1", 16000)
    add_request_to_queue_hybrid_decode(_orig, sched2, retracted_req, is_retracted=True)
    state2 = get_hybrid_decode_state(sched2)
    assert len(state2.local_waiting_queue) == 1


def test_get_next_disagg_decode_batch_clamps_pool_merges_and_handles_parked_chunked(
    monkeypatch,
):
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL", "1")
    sched, _, _ = _make_fake_decode_scheduler(pool_size=16, max_running_requests=64)
    rb = _FakeBatch([_FakeReq("raiden-active", 100, bootstrap_room=42)])
    orig_called = []

    def _orig(self, running_batch):
        orig_called.append(running_batch.batch_size())
        return NextBatchPlan(batch_to_run=running_batch, running_batch=running_batch)

    # Idle pass-through hits original_fn directly.
    plan = get_next_disagg_decode_batch_hybrid(_orig, sched, rb)
    assert orig_called == [1]
    assert plan.batch_to_run is rb

    # Enqueue a warm local request and verify pool clamping + is_mixed_chunk=False.
    sched.tree_cache.match_prefix = lambda _p: SimpleNamespace(
        device_prefix_len=1000, host_hit_length=0
    )
    local_req = _FakeReq("local-1", 1500)
    add_request_to_queue_hybrid_decode(lambda *_a, **_kw: None, sched, local_req)

    seen_during_prefill = {}

    def _fake_get_new_batch_prefill(running_batch):
        seen_during_prefill["max_running"] = sched.max_running_requests
        seen_during_prefill["is_mixed_chunk"] = sched.is_mixed_chunk
        seen_during_prefill["waiting_len"] = len(sched.waiting_queue)
        out_batch = _FakeBatch([local_req], ForwardMode.EXTEND)
        sched.waiting_queue._leave([local_req])
        return NextBatchPlan(batch_to_run=out_batch, running_batch=running_batch)

    sched.get_new_batch_prefill = _fake_get_new_batch_prefill
    with patch("sglang_tpu.hooks.hybrid_pd_decode.set_schedule_time_batch"):
        plan2 = get_next_disagg_decode_batch_hybrid(_orig, sched, rb)

    assert seen_during_prefill == {
        "max_running": 16,
        "is_mixed_chunk": False,
        "waiting_len": 1,
    }
    # Restored after prefill call!
    assert sched.max_running_requests == 64
    assert sched.is_mixed_chunk is True
    assert plan2.batch_to_run.forward_mode == ForwardMode.EXTEND

    # Next tick: last_batch (EXTEND) merges into running_batch and delegates to orig.
    sched.last_batch = plan2.batch_to_run
    plan3 = get_next_disagg_decode_batch_hybrid(_orig, sched, rb)
    assert len(plan3.running_batch.reqs) == 2
    assert orig_called == [1, 2]

    # Parked chunked_req: must NOT call original_fn; advances running_batch directly.
    sched.last_batch = None
    parked = _FakeReq("chunked-1", 4096)
    sched.chunked_req = parked
    sched.get_new_batch_prefill = lambda running_batch: NextBatchPlan(
        batch_to_run=None, running_batch=running_batch
    )
    with patch("sglang_tpu.hooks.hybrid_pd_decode.set_schedule_time_batch"):
        plan4 = get_next_disagg_decode_batch_hybrid(_orig, sched, rb)
    assert orig_called == [1, 2]
    assert plan4.batch_to_run is rb


@pytest.mark.parametrize("is_stream", [False, True])
def test_handle_abort_finish_reason_raises_409_with_header(is_stream):
    msg = format_offload_message(
        {"offload_to_prefill": True, "reason": REASON_OFFLOAD_BUSY_P90}
    )
    out = {
        "meta_info": {
            "finish_reason": {
                "type": "abort",
                "status_code": HTTPStatus.CONFLICT,
                "message": msg,
            }
        }
    }
    state = SimpleNamespace(obj=SimpleNamespace(rid="r-stream"))
    tm = SimpleNamespace(
        rid_to_state={"r-stream": state},
        _release_lora_once=lambda _s: None,
    )

    async def _orig(*_a, **_kw):
        raise AssertionError("original_fn must not run for hybrid offload aborts")

    with pytest.raises(fastapi.HTTPException) as exc_info:
        asyncio.run(
            handle_abort_finish_reason_hybrid_decode(_orig, tm, out, state, is_stream)
        )
    assert exc_info.value.status_code == HTTPStatus.CONFLICT
    assert exc_info.value.headers == {HYBRID_OFFLOAD_HEADER: "1"}
    assert "r-stream" not in tm.rid_to_state


def test_handle_abort_finish_reason_raw_generate_stream_returns_out():
    msg = format_offload_message(
        {"offload_to_prefill": True, "reason": REASON_OFFLOAD_MISS}
    )
    out = {
        "text": "",
        "meta_info": {
            "finish_reason": {
                "type": "abort",
                "status_code": HTTPStatus.CONFLICT,
                "message": msg,
            }
        },
    }
    state = SimpleNamespace(
        obj=SimpleNamespace(rid="r-gen", _sglang_hybrid_raw_generate_stream=True)
    )
    tm = SimpleNamespace(
        rid_to_state={"r-gen": state},
        _release_lora_once=lambda _s: None,
    )

    async def _orig(*_a, **_kw):
        raise AssertionError("original_fn must not run for hybrid offload aborts")

    returned = asyncio.run(
        handle_abort_finish_reason_hybrid_decode(_orig, tm, out, state, True)
    )
    assert returned is out
    assert "r-gen" not in tm.rid_to_state


def test_handle_openai_request_preserves_offload_header():
    msg = format_offload_message(
        {"offload_to_prefill": True, "reason": REASON_OFFLOAD_MISS}
    )

    async def _orig_offload(_self, _req, _raw):
        return fastapi.responses.JSONResponse(
            status_code=HTTPStatus.CONFLICT,
            content={"error": {"message": msg}},
        )

    resp = asyncio.run(
        handle_openai_request_hybrid_decode(_orig_offload, None, None, None)
    )
    assert resp.status_code == HTTPStatus.CONFLICT
    assert resp.headers.get(HYBRID_OFFLOAD_HEADER) == "1"

    async def _orig_other_409(_self, _req, _raw):
        return fastapi.responses.JSONResponse(
            status_code=HTTPStatus.CONFLICT,
            content={"error": {"message": "ordinary conflict"}},
        )

    resp2 = asyncio.run(
        handle_openai_request_hybrid_decode(_orig_other_409, None, None, None)
    )
    assert resp2.headers.get(HYBRID_OFFLOAD_HEADER) is None


# ---------------------------------------------------------------------------
# 4. End-to-end Async HTTP AdaptiveHybridPDRouter Tests
# ---------------------------------------------------------------------------


async def _start_app(app: web.Application):
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


def test_hybrid_pd_router_end_to_end():
    async def _run():
        p0_hits = []
        d_hits = {"d1": [], "d2": []}
        p0_gate = asyncio.Event()
        p0_gate.set()
        p0_entered = asyncio.Event()
        p0_blocked_count = 0

        async def _p0_handler(request: web.Request):
            nonlocal p0_blocked_count
            body = await request.json()
            p0_hits.append((request.path, body))
            if not p0_gate.is_set():
                p0_blocked_count += 1
                if p0_blocked_count >= 4:
                    p0_entered.set()
                await p0_gate.wait()
            if body.get("stream"):
                resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await resp.prepare(request)
                await resp.write(b'data: {"p0":"done"}\n\n')
                await resp.write_eof()
                return resp
            return web.json_response({"backend": "p0"})

        def _make_d_handler(name: str):
            async def _handler(request: web.Request):
                body = await request.json()
                hdr_p0 = request.headers.get(HYBRID_P0_INFLIGHT_HEADER)
                is_pd = body.get("bootstrap_room") is not None
                d_hits[name].append(
                    {
                        "path": request.path,
                        "is_pd": is_pd,
                        "p0_inflight_hdr": hdr_p0,
                        "body": body,
                    }
                )
                if not is_pd and body.get("force_409"):
                    msg = format_offload_message(
                        {
                            "offload_to_prefill": True,
                            "reason": REASON_OFFLOAD_BUSY_P90,
                        }
                    )
                    return web.json_response(
                        {"error": {"message": msg}},
                        status=HTTPStatus.CONFLICT,
                        headers={HYBRID_OFFLOAD_HEADER: "1"},
                    )
                if not is_pd and body.get("force_sse_offload"):
                    msg = format_offload_message(
                        {
                            "offload_to_prefill": True,
                            "reason": REASON_OFFLOAD_MISS,
                        }
                    )
                    sse_obj = {
                        "text": "",
                        "meta_info": {
                            "finish_reason": {
                                "type": "abort",
                                "status_code": 409,
                                "message": msg,
                            }
                        },
                    }
                    resp = web.StreamResponse(
                        headers={"Content-Type": "text/event-stream"}
                    )
                    await resp.prepare(request)
                    await resp.write(f"data: {json.dumps(sse_obj)}\n\n".encode("utf-8"))
                    await resp.write_eof()
                    return resp

                if is_pd and not p0_gate.is_set():
                    await p0_gate.wait()

                if body.get("stream"):
                    resp = web.StreamResponse(
                        headers={"Content-Type": "text/event-stream"}
                    )
                    await resp.prepare(request)
                    tag = "pd" if is_pd else "local"
                    await resp.write(
                        f'data: {{"worker":"{name}","mode":"{tag}"}}\n\n'.encode()
                    )
                    await resp.write(b"data: [DONE]\n\n")
                    await resp.write_eof()
                    return resp
                return web.json_response(
                    {
                        "worker": name,
                        "mode": "pd" if is_pd else "local",
                        "p0_hdr": hdr_p0,
                    }
                )

            return _handler

        p0_app = web.Application()
        for path in ("/v1/chat/completions", "/v1/completions", "/generate"):
            p0_app.router.add_post(path, _p0_handler)
        d1_app = web.Application()
        d2_app = web.Application()
        for path in ("/v1/chat/completions", "/v1/completions", "/generate"):
            d1_app.router.add_post(path, _make_d_handler("d1"))
            d2_app.router.add_post(path, _make_d_handler("d2"))

        r_p0, url_p0 = await _start_app(p0_app)
        r_d1, url_d1 = await _start_app(d1_app)
        r_d2, url_d2 = await _start_app(d2_app)

        router = AdaptiveHybridPDRouter(
            HybridRouterConfig(
                prefills=(PrefillEndpoint(url=url_p0, bootstrap_port=8998),),
                decodes=(url_d1, url_d2),
                policy=HybridPolicyConfig(
                    t_local_max=512,
                    b_busy_guard=4,
                    t_busy_max=256,
                    q_local_max=4096,
                    p0_spill_inflight=4,
                    t_cold_max=4096,
                ),
            )
        )
        r_router, url_router = await _start_app(router.build_app())

        try:
            async with aiohttp.ClientSession() as client:
                # 1) Cold Turn-0 (P0 quiet) -> routes to P0 + sticky D1.
                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "sess-a"},
                    json={"input_ids": list(range(1000))},
                ) as resp:
                    assert resp.status == 200
                    data = await resp.json()
                    assert data["mode"] == "pd"
                    sticky = data["worker"]
                    assert len(p0_hits) == 1

                # 2) Warm Turn-1 small delta (200 <= 512) -> direct local on sticky D.
                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "sess-a"},
                    json={"input_ids": list(range(1200))},
                ) as resp:
                    assert resp.status == 200
                    data = await resp.json()
                    assert data["mode"] == "local"
                    assert data["worker"] == sticky
                    assert len(p0_hits) == 1  # P0 untouched!

                # 3) Warm Turn-2 streaming small delta -> direct local SSE!
                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "sess-a"},
                    json={"input_ids": list(range(1400)), "stream": True},
                ) as resp:
                    assert resp.status == 200
                    text = await resp.text()
                    assert '"mode":"local"' in text
                    assert len(p0_hits) == 1

                # 4) Warm Turn-3 huge delta (2000 > t_local_max=512) -> router offloads directly.
                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "sess-a"},
                    json={"input_ids": list(range(3400))},
                ) as resp:
                    assert resp.status == 200
                    data = await resp.json()
                    assert data["mode"] == "pd"
                    assert len(p0_hits) == 2

                # 5) Streaming HTTP 409 offload on Decode -> transparent fallback to P0!
                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "sess-a"},
                    json={
                        "input_ids": list(range(3500)),
                        "stream": True,
                        "force_409": True,
                    },
                ) as resp:
                    assert resp.status == 200
                    text = await resp.text()
                    assert '"mode":"pd"' in text
                    assert len(p0_hits) == 3

                # 6) Raw /generate first-SSE offload marker -> transparent fallback to P0!
                async with client.post(
                    f"{url_router}/generate",
                    headers={"X-Session-Id": "sess-a"},
                    json={
                        "input_ids": list(range(3600)),
                        "stream": True,
                        "force_sse_offload": True,
                    },
                ) as resp:
                    assert resp.status == 200
                    text = await resp.text()
                    assert '"mode":"pd"' in text
                    assert len(p0_hits) == 4

                # 7) Cold-ramp idle-Decode spill: block 4 cold reqs in P0, then 5th spills!
                p0_gate.clear()
                cold_tasks = [
                    asyncio.create_task(
                        client.post(
                            f"{url_router}/v1/chat/completions",
                            headers={"X-Session-Id": f"ramp-{i}"},
                            json={"input_ids": list(range(1000))},
                        )
                    )
                    for i in range(4)
                ]
                await asyncio.wait_for(p0_entered.wait(), timeout=5.0)

                # 5th cold request arrives while P0 has 4 in-flight & Decode is idle!
                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "ramp-spill"},
                    json={"input_ids": list(range(1000))},
                ) as spill_resp:
                    assert spill_resp.status == 200
                    spill_data = await spill_resp.json()
                    assert spill_data["mode"] == "local"
                    assert spill_data["p0_hdr"] == "4"

                p0_gate.set()
                for t in cold_tasks:
                    r = await t
                    assert r.status == 200
                    await r.read()
                    r.close()

                # 8) Check /hybrid_stats telemetry counters.
                async with client.get(f"{url_router}/hybrid_stats") as s_resp:
                    assert s_resp.status == 200
                    stats = await s_resp.json()
                    tel = stats["telemetry"]
                    assert tel["d_local_ok"] == 3  # 2 warm + 1 cold spill
                    assert tel["d_cold_spill_ok"] == 1
                    assert tel["d_guard_offload"] == 2
                    assert tel["local_reasons"] == {
                        REASON_LOCAL_WARM: 2,
                        REASON_COLD_IDLE_SPILL: 1,
                    }
                    assert tel["router_offload_reasons"][REASON_OFFLOAD_DELTA_CAP] == 1
                    assert tel["router_offload_reasons"][REASON_OFFLOAD_MISS] == 5
                    assert tel["decode_offload_reasons"] == {
                        REASON_OFFLOAD_BUSY_P90: 1,
                        REASON_OFFLOAD_MISS: 1,
                    }
        finally:
            await r_router.cleanup()
            await r_p0.cleanup()
            await r_d1.cleanup()
            await r_d2.cleanup()

    asyncio.run(_run())


def test_forward_pd_stream_does_not_abort_slow_p0_while_decode_waiting(monkeypatch):
    """P0 queued longer than _PREFILL_DRAIN_TIMEOUT_SECS must NOT be aborted
    while Decode is still running."""
    monkeypatch.setattr(hybrid_pd_router_mod, "_PREFILL_DRAIN_TIMEOUT_SECS", 0.05)

    async def _run():
        p0_done = asyncio.Event()
        p0_completed = False
        p0_aborted = False

        async def _p0_handler(request: web.Request):
            nonlocal p0_completed, p0_aborted
            await request.json()
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            try:
                # 5x longer than _PREFILL_DRAIN_TIMEOUT_SECS (0.05s) while D waits.
                await asyncio.sleep(0.25)
                await resp.write(b'data: {"p0":"done"}\n\n')
                await resp.write_eof()
                p0_completed = True
            except (asyncio.CancelledError, ConnectionResetError):
                p0_aborted = True
                raise
            finally:
                p0_done.set()
            return resp

        async def _d_handler(request: web.Request):
            await request.json()
            await asyncio.wait_for(p0_done.wait(), timeout=2.0)
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b'data: {"token":"hello"}\n\n')
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        p0_app = web.Application()
        p0_app.router.add_post("/v1/chat/completions", _p0_handler)
        d_app = web.Application()
        d_app.router.add_post("/v1/chat/completions", _d_handler)

        r_p0, url_p0 = await _start_app(p0_app)
        r_d, url_d = await _start_app(d_app)
        router = AdaptiveHybridPDRouter(
            HybridRouterConfig(
                prefills=(PrefillEndpoint(url=url_p0, bootstrap_port=8998),),
                decodes=(url_d,),
            )
        )
        r_router, url_router = await _start_app(router.build_app())

        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "slow-p0"},
                    json={"input_ids": list(range(1000)), "stream": True},
                ) as resp:
                    assert resp.status == 200
                    text = await resp.text()
                    assert '"token":"hello"' in text
                    assert "[DONE]" in text

            assert p0_completed is True
            assert p0_aborted is False
            # Wait briefly for background drain cleanup if still winding down.
            for _ in range(20):
                if router.prefills[0].inflight_reqs == 0:
                    break
                await asyncio.sleep(0.01)
            assert router.prefills[0].inflight_reqs == 0
            assert router.prefills[0].inflight_tokens == 0
        finally:
            await r_router.cleanup()
            await r_p0.cleanup()
            await r_d.cleanup()

    asyncio.run(_run())


def test_forward_pd_stream_bounds_hanging_p0_after_decode_finishes(monkeypatch):
    """Once Decode finishes, a slow/hanging P0 drain must be bounded by
    _PREFILL_DRAIN_TIMEOUT_SECS and release prefill.inflight_reqs cleanly."""
    monkeypatch.setattr(hybrid_pd_router_mod, "_PREFILL_DRAIN_TIMEOUT_SECS", 0.05)

    async def _run():
        release_p0 = asyncio.Event()

        async def _p0_handler(request: web.Request):
            await request.json()
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            try:
                await asyncio.wait_for(release_p0.wait(), timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError, ConnectionResetError):
                pass
            return resp

        async def _d_handler(request: web.Request):
            await request.json()
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b'data: {"token":"fast"}\n\n')
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        p0_app = web.Application()
        p0_app.router.add_post("/v1/chat/completions", _p0_handler)
        d_app = web.Application()
        d_app.router.add_post("/v1/chat/completions", _d_handler)

        r_p0, url_p0 = await _start_app(p0_app)
        r_d, url_d = await _start_app(d_app)
        router = AdaptiveHybridPDRouter(
            HybridRouterConfig(
                prefills=(PrefillEndpoint(url=url_p0, bootstrap_port=8998),),
                decodes=(url_d,),
            )
        )
        r_router, url_router = await _start_app(router.build_app())

        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "hang-p0"},
                    json={"input_ids": list(range(1000)), "stream": True},
                ) as resp:
                    assert resp.status == 200
                    text = await resp.text()
                    assert '"token":"fast"' in text

            # Background P0 drain should time out around 0.05s and release inflight_reqs.
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 1.0
            while router.prefills[0].inflight_reqs != 0 and loop.time() < deadline:
                await asyncio.sleep(0.01)
            assert router.prefills[0].inflight_reqs == 0
            assert router.prefills[0].inflight_tokens == 0
        finally:
            release_p0.set()
            await r_router.cleanup()
            await r_p0.cleanup()
            await r_d.cleanup()

    asyncio.run(_run())


def test_direct_decode_stream_releases_prefill_tokens_after_first_chunk():
    """Once Decode emits the first non-offload SSE chunk, local prefill backlog
    counters must drop to 0 while active_decode_reqs stays 1 until stream EOF,
    so a concurrent warm request is not rejected with offload_backlog."""

    async def _run():
        p0_hits = []
        hold_first_stream = asyncio.Event()
        first_chunk_sent = asyncio.Event()

        async def _p0_handler(request: web.Request):
            body = await request.json()
            p0_hits.append(body)
            return web.json_response({"backend": "p0"})

        async def _d_handler(request: web.Request):
            body = await request.json()
            is_pd = body.get("bootstrap_room") is not None
            if body.get("stream"):
                resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await resp.prepare(request)
                tag = "pd" if is_pd else "local"
                await resp.write(f'data: {{"mode":"{tag}","part":1}}\n\n'.encode())
                if body.get("hold_mid_stream"):
                    first_chunk_sent.set()
                    await asyncio.wait_for(hold_first_stream.wait(), timeout=5.0)
                await resp.write(f'data: {{"mode":"{tag}","part":2}}\n\n'.encode())
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp
            return web.json_response({"mode": "pd" if is_pd else "local"})

        p0_app = web.Application()
        p0_app.router.add_post("/v1/chat/completions", _p0_handler)
        d_app = web.Application()
        d_app.router.add_post("/v1/chat/completions", _d_handler)

        r_p0, url_p0 = await _start_app(p0_app)
        r_d, url_d = await _start_app(d_app)
        router = AdaptiveHybridPDRouter(
            HybridRouterConfig(
                prefills=(PrefillEndpoint(url=url_p0, bootstrap_port=8998),),
                decodes=(url_d,),
                policy=HybridPolicyConfig(
                    t_local_max=1000,
                    b_busy_guard=4,
                    t_busy_max=500,
                    q_local_max=500,
                    p0_spill_inflight=4,
                    t_cold_max=4096,
                ),
            )
        )
        r_router, url_router = await _start_app(router.build_app())

        try:
            async with aiohttp.ClientSession() as client:
                # Warm up two sticky sessions on D1 via cold Turn-0 (1000 tok each).
                for sid in ("s1", "s2"):
                    async with client.post(
                        f"{url_router}/v1/chat/completions",
                        headers={"X-Session-Id": sid},
                        json={"input_ids": list(range(1000))},
                    ) as resp:
                        assert resp.status == 200
                assert len(p0_hits) == 2

                # Start Turn-1 streaming on s1 with delta=600 (> q_local_max=500!).
                s1_resp = await client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "s1"},
                    json={
                        "input_ids": list(range(1600)),
                        "stream": True,
                        "hold_mid_stream": True,
                    },
                )
                assert s1_resp.status == 200
                # Read the first SSE chunk (router has received & forwarded it).
                first_line = await asyncio.wait_for(
                    s1_resp.content.readline(), timeout=2.0
                )
                assert b'"mode":"local"' in first_line
                await asyncio.wait_for(first_chunk_sent.wait(), timeout=2.0)

                # Mid-stream: local prefill backlog MUST be 0 while active_decode_reqs == 1!
                d_state = router.decodes[url_d]
                assert d_state.inflight_local_prefills == 0
                assert d_state.inflight_local_prefill_tokens == 0
                assert d_state.active_decode_reqs == 1

                # Concurrent warm Turn-1 on s2 (delta=400) must run LOCALLY (not offload_backlog)!
                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "s2"},
                    json={"input_ids": list(range(1400)), "stream": True},
                ) as s2_resp:
                    assert s2_resp.status == 200
                    s2_text = await s2_resp.text()
                    assert '"mode":"local"' in s2_text
                assert len(p0_hits) == 2
                assert (
                    router.telemetry.router_offload_reasons.get(
                        REASON_OFFLOAD_BACKLOG, 0
                    )
                    == 0
                )

                # Finish s1 stream and verify all counters return cleanly to 0.
                hold_first_stream.set()
                rest = await s1_resp.text()
                s1_resp.close()
                assert '"part":2' in rest
                assert d_state.active_decode_reqs == 0
                assert d_state.inflight_local_prefills == 0
                assert d_state.inflight_local_prefill_tokens == 0
                assert d_state.inflight_tokens == 0
        finally:
            hold_first_stream.set()
            await r_router.cleanup()
            await r_p0.cleanup()
            await r_d.cleanup()

    asyncio.run(_run())


def test_handle_inference_only_bumps_session_on_http_200():
    """Failed (non-200) responses must not advance session.turns or last_prompt_tokens."""

    async def _run():
        fail_next = True

        async def _p0_handler(request: web.Request):
            await request.json()
            return web.json_response({"backend": "p0"})

        async def _d_handler(request: web.Request):
            nonlocal fail_next
            await request.json()
            if fail_next:
                fail_next = False
                return web.json_response(
                    {"error": "temporary failure"},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            return web.json_response({"ok": True})

        p0_app = web.Application()
        p0_app.router.add_post("/v1/chat/completions", _p0_handler)
        d_app = web.Application()
        d_app.router.add_post("/v1/chat/completions", _d_handler)

        r_p0, url_p0 = await _start_app(p0_app)
        r_d, url_d = await _start_app(d_app)
        router = AdaptiveHybridPDRouter(
            HybridRouterConfig(
                prefills=(PrefillEndpoint(url=url_p0, bootstrap_port=8998),),
                decodes=(url_d,),
            )
        )
        r_router, url_router = await _start_app(router.build_app())

        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "err-sess"},
                    json={"input_ids": list(range(1000))},
                ) as resp:
                    assert resp.status == HTTPStatus.INTERNAL_SERVER_ERROR
                rec = router._sessions["hdr:x-session-id:err-sess"]
                assert rec.turns == 0
                assert rec.last_prompt_tokens == 0

                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "err-sess"},
                    json={"input_ids": list(range(1000))},
                ) as resp2:
                    assert resp2.status == HTTPStatus.OK
                assert rec.turns == 1
                assert rec.last_prompt_tokens == 1000
        finally:
            await r_router.cleanup()
            await r_p0.cleanup()
            await r_d.cleanup()

    asyncio.run(_run())


def test_select_decode_for_new_session_balanced_during_cold_spill_burst():
    """Active local spill on one Decode must not starve it while peers wait on P0."""
    decodes = (
        "http://10.0.0.10:30000",
        "http://10.0.0.11:30000",
        "http://10.0.0.12:30000",
    )
    router = AdaptiveHybridPDRouter(
        HybridRouterConfig(
            prefills=(
                PrefillEndpoint(url="http://10.0.0.1:30000", bootstrap_port=8998),
            ),
            decodes=decodes,
        )
    )
    d0, d1, d2 = (router.decodes[u] for u in decodes)

    # Direct regression check: D2 took 1 cold local spill (active=1, waiting=0)
    # while D0/D1 already have waiting_pd_reqs > 1 queued on P0 -> D2 must win.
    d0.waiting_pd_reqs = 2
    d0.assigned_sessions = 2
    d1.waiting_pd_reqs = 2
    d1.assigned_sessions = 2
    d2.active_decode_reqs = 1
    d2.inflight_local_prefills = 1
    d2.inflight_local_prefill_tokens = 4096
    d2.assigned_sessions = 1
    assert router._select_decode_for_new_session().url == d2.url

    # Full 3-Decode Turn-0 burst (144 new sessions): D2 accepts a cold local
    # spill on its first request while peers accumulate waiting_pd_reqs on P0.
    router_burst = AdaptiveHybridPDRouter(
        HybridRouterConfig(
            prefills=(
                PrefillEndpoint(url="http://10.0.0.1:30000", bootstrap_port=8998),
            ),
            decodes=decodes,
        )
    )
    b0, b1, b2 = (router_burst.decodes[u] for u in decodes)
    for i in range(144):
        rec = router_burst._get_or_create_session(f"turn0-sess-{i}")
        chosen = router_burst.decodes[rec.decode_url]
        if chosen is b2 and b2.active_decode_reqs == 0:
            # Simulate D2 taking a cold local spill immediately.
            b2.active_decode_reqs += 1
            b2.inflight_local_prefills += 1
            b2.inflight_local_prefill_tokens += 4096
        else:
            # Remaining Turn-0 requests wait on P0 via PD.
            chosen.waiting_pd_reqs += 1

    counts = [b0.assigned_sessions, b1.assigned_sessions, b2.assigned_sessions]
    assert counts == [48, 48, 48], f"Expected balanced 48/48/48 split, got {counts}"


def test_router_cli_parse_args():
    cfg = parse_router_args(
        [
            "--prefill",
            "http://10.0.0.1:30000",
            "8998",
            "--decode",
            "http://10.0.0.2:30000",
            "--decode",
            "http://10.0.0.3:30000",
            "--t-local-max",
            "3072",
            "--b-busy-guard",
            "6",
            "--t-busy-max",
            "1536",
            "--q-local-max",
            "2048",
            "--p0-spill-inflight",
            "3",
            "--t-cold-max",
            "24576",
        ]
    )
    assert cfg.policy == HybridPolicyConfig(
        t_local_max=3072,
        b_busy_guard=6,
        t_busy_max=1536,
        q_local_max=2048,
        p0_spill_inflight=3,
        t_cold_max=24576,
    )


# ---------------------------------------------------------------------------
# 5. Default-OFF baseline & 8-env-var compile-cache key invariance
# ---------------------------------------------------------------------------


def test_default_off_and_env_policy_snapshot(monkeypatch):
    for var in (
        "SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL",
        "SGLANG_TPU_HYBRID_DECODE_T_LOCAL_MAX",
        "SGLANG_TPU_HYBRID_DECODE_B_BUSY_GUARD",
        "SGLANG_TPU_HYBRID_DECODE_T_BUSY_MAX",
        "SGLANG_TPU_HYBRID_DECODE_Q_LOCAL_MAX",
        "SGLANG_TPU_HYBRID_DECODE_P0_SPILL_INFLIGHT",
        "SGLANG_TPU_HYBRID_DECODE_T_COLD_MAX",
        "SGLANG_TPU_HYBRID_DECODE_LOG_EVERY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("SGLANG_TPU_PD_DECODE_DRAFT_PREFILL", raising=False)

    assert runs_draft_prompt_pass("decode") is False
    assert policy_config_from_envs() == HybridPolicyConfig()

    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL", "1")
    assert runs_draft_prompt_pass("decode") is True


def test_hybrid_pd_envs_excluded_from_compile_cache_key(monkeypatch):
    env_overrides = {
        "SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL": "1",
        "SGLANG_TPU_HYBRID_DECODE_T_LOCAL_MAX": "8192",
        "SGLANG_TPU_HYBRID_DECODE_B_BUSY_GUARD": "8",
        "SGLANG_TPU_HYBRID_DECODE_T_BUSY_MAX": "1024",
        "SGLANG_TPU_HYBRID_DECODE_Q_LOCAL_MAX": "16384",
        "SGLANG_TPU_HYBRID_DECODE_P0_SPILL_INFLIGHT": "2",
        "SGLANG_TPU_HYBRID_DECODE_T_COLD_MAX": "65536",
        "SGLANG_TPU_HYBRID_DECODE_LOG_EVERY": "10",
        "SGLANG_TPU_DECODE_DEFER_PREALLOC": "1",
    }
    for k in env_overrides:
        monkeypatch.delenv(k, raising=False)
    base_digest = tpu_kernel_inputs_digest()

    for k, v in env_overrides.items():
        monkeypatch.setenv(k, v)
    changed_digest = tpu_kernel_inputs_digest()

    assert changed_digest == base_digest


# ---------------------------------------------------------------------------
# 6. Composition with SGLANG_TPU_DECODE_DEFER_PREALLOC + KVFreeFence
# ---------------------------------------------------------------------------


def test_hybrid_local_prefill_and_defer_prealloc_hook_coexistence(monkeypatch):
    """DEFER_PREALLOC=1 and HYBRID_LOCAL_PREFILL=1 register disjoint targets,
    compose cleanly with decode_stall_profiler, and register zero hooks when off."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.hooks import _collect_runtime_hooks
    from sglang_tpu.hooks.decode_admission_pacing import hook_specs as pacing_hook_specs

    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL", "0")
    monkeypatch.setenv("SGLANG_TPU_DECODE_DEFER_PREALLOC", "0")
    monkeypatch.setenv("SGLANG_TPU_DECODE_STALL_LOG_MS", "0")

    off_targets = {target for target, _, _ in _collect_runtime_hooks()}
    assert (
        "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin.process_decode_queue"
        not in off_targets
    )
    assert (
        "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin._preallocate_new_requests"
        not in off_targets
    )
    assert (
        "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin.get_next_disagg_decode_batch_to_run"
        not in off_targets
    )

    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL", "1")
    monkeypatch.setenv("SGLANG_TPU_DECODE_DEFER_PREALLOC", "1")

    hybrid_specs = hook_specs()
    defer_specs = pacing_hook_specs()
    hybrid_targets = {target for target, _, _ in hybrid_specs}
    defer_targets = {target for target, _, _ in defer_specs}
    assert len(hybrid_specs) == 7
    assert len(defer_specs) == 2
    assert hybrid_targets.isdisjoint(defer_targets)

    both_hooks = _collect_runtime_hooks()
    both_targets = {target for target, _, _ in both_hooks}
    assert hybrid_targets <= both_targets
    assert defer_targets <= both_targets
    # Every AROUND target appears at most once after _compose_around_hooks().
    around_targets = [t for t, _, ht in both_hooks if ht is HookType.AROUND]
    assert len(around_targets) == len(set(around_targets))

    # Also composes cleanly when decode_stall_profiler wraps both outer AROUND targets.
    monkeypatch.setenv("SGLANG_TPU_DECODE_STALL_LOG_MS", "5")
    profiled_hooks = _collect_runtime_hooks()
    profiled_around_targets = [
        t for t, _, ht in profiled_hooks if ht is HookType.AROUND
    ]
    assert len(profiled_around_targets) == len(set(profiled_around_targets))
    assert (hybrid_targets | defer_targets) <= {t for t, _, _ in profiled_hooks}


def test_hybrid_local_extend_and_defer_prealloc_overlap_kv_free_fence(monkeypatch):
    """End-to-end overlap loop check composing DEFER_PREALLOC=1 and
    HYBRID_LOCAL_PREFILL=1 over real event_loop_overlap_disagg_decode,
    process_decode_queue, get_next_disagg_decode_batch_hybrid, and KVFreeFence:
    - Deferred _preallocate_new_requests runs AFTER launching a local EXTEND
      batch (both non-chunked and chunked) with Raiden's waiting_queue restored.
    - Fast-path eviction holds freed pages at the local EXTEND tag with 0 syncs.
    - High-pressure eviction during a launched chunked local EXTEND batch
      safely syncs and releases held pages via launched_pending_batch().
    - Completed local EXTEND merges into running_batch on the following step
      and releases its KVFreeFence tag cleanly on on_forward_done.
    """
    from types import MethodType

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

    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL", "1")
    monkeypatch.setenv("SGLANG_TPU_DECODE_DEFER_PREALLOC", "1")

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
        lambda: SimpleNamespace(pp_size=1, attn_tp_rank=0, attn_cp_rank=0),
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

    held_fast_locs = allocator.alloc(page)
    held_pressure_locs = allocator.alloc(page)
    assert held_fast_locs is not None and held_pressure_locs is not None

    defer_hook = make_defer_decode_prealloc_hook()
    fence_hook = make_defer_prealloc_fence_hook()
    orig_pdq = SchedulerDisaggregationDecodeMixin.process_decode_queue

    step_num = [0]
    step_traces: dict[int, list[str]] = {}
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

    raiden_req = _FakeReq("raiden-active", 100, bootstrap_room=42)
    local_req = _FakeReq("local-warm", 1500)
    chunked_local_req = _FakeReq("local-chunked", 4000)

    class _OverlapHybridScheduler:
        disaggregation_mode = DisaggregationMode.DECODE
        attn_tp_size = 1
        attn_cp_size = 1
        enable_overlap = True
        enable_hisparse = False
        enable_decode_hicache = False
        scheduler_stage_metrics = None
        gracefully_exit = False
        chunked_req = None
        last_batch = None
        is_mixed_chunk = True
        max_running_requests = 16
        processed_tokens_counter = 0
        pause_state = SimpleNamespace(paused=False)
        kv_free_fence = fence
        req_to_token_pool = SimpleNamespace(size=8)
        dp_attn_adapter = SimpleNamespace(maybe_prepare_mlp_sync_batch=lambda b: b)
        ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req=None: batch
        )
        invariant_checker = SimpleNamespace(
            expect_output=lambda _r: None,
            run=lambda _phase, _batch: None,
        )
        request_retirer = SimpleNamespace(
            retire_unadmitted=lambda _r: None,
            abort=lambda _r, **_kw: None,
        )
        tree_cache = SimpleNamespace(
            disable=False,
            page_size=1,
            linker=None,
            window_reprefill_tail_tokens=lambda _req: 0,
            extra_key_map={},
            match_prefix=lambda _p: SimpleNamespace(
                device_prefix_len=1000, host_hit_length=0
            ),
        )

        def __init__(self) -> None:
            self.waiting_queue = IndexedReqList(ListKind.WAITING)
            self.raiden_waiting_queue = self.waiting_queue
            self.running_reqs = IndexedReqList(ListKind.DECODING)
            self.running_batch = _FakeBatch([raiden_req], ForwardMode.DECODE)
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
            self._step2_locs = None

        def _set_or_validate_priority(self, _req) -> bool:
            return True

        def stash_chunked_request(self, _req, mid_prefill: bool = True) -> None:
            pass

        def _move_transferred(self, _wq):
            step_traces[step_num[0]].append("move_transferred")
            return []

        def increment_scheduler_iterations(self):
            step_num[0] += 1
            step_traces[step_num[0]] = []

        def ingest_requests(self):
            s = step_num[0]
            if s == 2:
                add_request_to_queue_hybrid_decode(
                    lambda *_a, **_kw: None, self, local_req
                )
            elif s == 4:
                add_request_to_queue_hybrid_decode(
                    lambda *_a, **_kw: None, self, chunked_local_req
                )

        def should_process_last_batch_early(self, _last_batch):
            return False

        def get_new_batch_prefill(self, running_batch):
            s = step_num[0]
            req = list(self.waiting_queue)[0]
            self.waiting_queue._leave([req])
            if s == 4:
                req.prefix_len = 1000
                req.extend_end = 2500
                self.chunked_req = req
            batch = _FakeBatch([req], ForwardMode.EXTEND)
            if s == 4:
                batch.chunked_req = req
            return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

        def _orig_get_next_disagg_decode_batch(self, running_batch):
            if step_num[0] == 5:
                return NextBatchPlan(batch_to_run=None, running_batch=running_batch)
            return NextBatchPlan(
                batch_to_run=running_batch, running_batch=running_batch
            )

        def get_next_disagg_decode_batch_to_run(self, running_batch=None):
            step_traces[step_num[0]].append("get_next_batch")
            if step_num[0] == 5:
                self.chunked_req = None
            return get_next_disagg_decode_batch_hybrid(
                lambda s, rb: s._orig_get_next_disagg_decode_batch(rb),
                self,
                running_batch,
            )

        def _flush_staging_scatters(self):
            pass

        def _apply_war_barrier(self):
            pass

        def run_batch(self, batch):
            mode = "EXTEND" if batch.forward_mode.is_extend() else "DECODE"
            step_traces[step_num[0]].append(f"run_batch:{mode}:{step_num[0]}")
            return SimpleNamespace(
                step=step_num[0],
                copy_done=SimpleNamespace(
                    query=lambda: False,
                    synchronize=lambda: None,
                ),
            )

        def _raw_preallocate(self):
            s = step_num[0]
            step_traces[s].append(f"preallocate:{s}")
            # Hybrid hook MUST have restored Raiden's waiting_queue before return.
            assert self.waiting_queue is self.raiden_waiting_queue
            if s == 2:
                # Fast-path deferred prealloc overlapping local EXTEND forward 2.
                allocator.free(held_fast_locs)
                assert allocator.held_pages.num_pages == 1
                locs = _do_prealloc(1)
                assert locs is not None
                assert not (_pages_of(locs) & _pages_of(held_fast_locs))
                assert sync_log == []
                self._step2_locs = locs
            elif s == 4:
                # High-pressure deferred prealloc overlapping chunked local EXTEND
                # forward 4 (with self.chunked_req active): launched_pending_batch()
                # syncs and releases tag-4 pages cleanly.
                assert self.chunked_req is chunked_local_req
                allocator.free(self._step2_locs)
                allocator.free(held_pressure_locs)
                assert allocator.held_pages.num_pages >= 2
                locs = _do_prealloc(num_pages)
                assert locs is not None
                assert _pages_of(held_pressure_locs) <= _pages_of(locs)
                assert sync_log == ["device_sync"]
                allocator.free(locs)

        def _preallocate_new_requests(self):
            return fence_hook(lambda s: s._raw_preallocate(), self)

        def process_decode_queue(self, defer_prealloc: bool = False) -> bool:
            return defer_hook(orig_pdq, self, defer_prealloc=defer_prealloc)

        def process_batch_result(self, batch, result):
            step_traces[step_num[0]].append(f"process_result:{result.step}")
            self.kv_free_fence.on_forward_done(result)

        def launch_batch_sample_if_needed(self, _res, _batch):
            if step_num[0] >= 5:
                self.gracefully_exit = True

        def on_idle(self):
            step_traces[step_num[0]].append("on_idle")

    sched = _OverlapHybridScheduler()
    sched.event_loop_overlap_disagg_decode = MethodType(
        SchedulerDisaggregationDecodeMixin.event_loop_overlap_disagg_decode,
        sched,
    )
    sched.event_loop_overlap_disagg_decode()

    assert step_traces[2] == [
        "move_transferred",
        "get_next_batch",
        "on_batch_formed",
        "run_batch:EXTEND:2",
        "preallocate:2",
        "on_forward_launched",
        "process_result:1",
        "on_forward_done",
    ]
    # Step 3 merged completed local_req into running_batch and retired forward 2.
    assert local_req in sched.running_batch.reqs
    assert step_traces[3] == [
        "get_next_batch",
        "on_batch_formed",
        "run_batch:DECODE:3",
        "on_forward_launched",
        "process_result:2",
        "on_forward_done",
    ]
    # Step 4 overlapped high-pressure deferred prealloc with chunked local EXTEND.
    assert step_traces[4] == [
        "move_transferred",
        "get_next_batch",
        "on_batch_formed",
        "run_batch:EXTEND:4",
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
    assert allocator.held_pages.num_pages == 0
    assert len(fence._in_flight) == 0


def test_router_pure_pd_zero_spill_never_sends_direct_decode_on_shrunk_prompt():
    """With t_local_max=0 and t_cold_max=0 (Pure-PD 0-spill mode), a returning
    session whose prompt shrinks (est_delta == 0) must still route via P0->D
    with bootstrap_room and never hit Decode directly."""

    async def _run():
        p0_rooms: list[int | None] = []
        d_rooms: list[int | None] = []

        async def _p0_handler(request: web.Request):
            body = await request.json()
            p0_rooms.append(body.get("bootstrap_room"))
            return web.json_response({"backend": "p0"})

        async def _d_handler(request: web.Request):
            body = await request.json()
            d_rooms.append(body.get("bootstrap_room"))
            return web.json_response({"ok": True, "room": body.get("bootstrap_room")})

        p0_app = web.Application()
        p0_app.router.add_post("/v1/chat/completions", _p0_handler)
        d_app = web.Application()
        d_app.router.add_post("/v1/chat/completions", _d_handler)

        r_p0, url_p0 = await _start_app(p0_app)
        r_d, url_d = await _start_app(d_app)
        router = AdaptiveHybridPDRouter(
            HybridRouterConfig(
                prefills=(PrefillEndpoint(url=url_p0, bootstrap_port=8998),),
                decodes=(url_d,),
                policy=HybridPolicyConfig(t_local_max=0, t_cold_max=0),
            )
        )
        r_router, url_router = await _start_app(router.build_app())

        try:
            async with aiohttp.ClientSession() as client:
                # Turn 0: 5000 tokens -> PD.
                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "pure-pd-sess"},
                    json={"input_ids": list(range(5000))},
                ) as resp0:
                    assert resp0.status == HTTPStatus.OK

                # Turn 1: prompt shrinks to 3000 tokens (est_delta == 0) -> MUST still use PD!
                async with client.post(
                    f"{url_router}/v1/chat/completions",
                    headers={"X-Session-Id": "pure-pd-sess"},
                    json={"input_ids": list(range(3000))},
                ) as resp1:
                    assert resp1.status == HTTPStatus.OK

            assert len(p0_rooms) == 2
            assert len(d_rooms) == 2
            assert all(room is not None for room in p0_rooms)
            assert d_rooms == p0_rooms
            assert router.telemetry.d_local_ok == 0
            assert router.telemetry.d_cold_spill_ok == 0
            assert router.telemetry.d_guard_offload == 0
            assert router.telemetry.p0_direct == 2
            assert router.telemetry.router_offload_reasons == {
                REASON_OFFLOAD_MISS: 1,
                REASON_OFFLOAD_DELTA_CAP: 1,
            }
        finally:
            await r_router.cleanup()
            await r_p0.cleanup()
            await r_d.cleanup()

    asyncio.run(_run())


@pytest.mark.parametrize(
    (
        "orig_chunked",
        "orig_max_prefill",
        "tpu_compile_tokens",
        "bucketer_max_val",
        "expected_chunked",
        "expected_max_prefill",
    ),
    [
        # Profile chunked_prefill_size=4096 > max tpu_compile_tokens=2048 -> clamp to 2048.
        (4096, 16384, [64, 512, 2048], None, 2048, 2048),
        # Chunking disabled (None) -> still clamped to max tpu_compile_tokens=2048.
        (None, 16384, [128, 2048], None, 2048, 2048),
        # Live target t_bucketer.max_val tighter than tpu_compile_tokens -> tightest bound wins.
        (4096, 8192, [512, 4096], 1024, 1024, 1024),
        # Already below compiled cap -> preserved unchanged.
        (1024, 1536, [512, 2048], None, 1024, 1536),
    ],
    ids=[
        "clamp_chunked_and_max_prefill",
        "clamp_none_chunked_prefill",
        "live_bucketer_tighter_bound",
        "already_within_cap",
    ],
)
def test_get_next_disagg_decode_batch_clamps_extend_tokens_to_compiled_bucket(
    monkeypatch,
    orig_chunked: int | None,
    orig_max_prefill: int,
    tpu_compile_tokens: list[int],
    bucketer_max_val: int | None,
    expected_chunked: int,
    expected_max_prefill: int,
):
    """Local EXTEND scheduling clamps chunked_prefill_size and max_prefill_tokens
    to the compiled TokenBucketer ceiling and restores them in finally."""
    monkeypatch.setenv("SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL", "1")
    sched, _, _ = _make_fake_decode_scheduler(pool_size=16, max_running_requests=32)
    sched.chunked_prefill_size = orig_chunked
    sched.max_prefill_tokens = orig_max_prefill
    fake_sizer = SimpleNamespace(predict=lambda _h: 8192)
    sched.dynamic_chunk_sizer = fake_sizer
    sched.server_args = SimpleNamespace(tpu_compile_tokens=tpu_compile_tokens)
    if bucketer_max_val is not None:
        sched.tp_worker = SimpleNamespace(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    compile_policy=SimpleNamespace(
                        t_bucketer=SimpleNamespace(max_val=bucketer_max_val)
                    )
                )
            )
        )

    sched.tree_cache.match_prefix = lambda _p: SimpleNamespace(
        device_prefix_len=1000, host_hit_length=0
    )
    local_req = _FakeReq("local-clamp", 2500)
    add_request_to_queue_hybrid_decode(lambda *_a, **_kw: None, sched, local_req)

    observed = {}

    def _spy_get_new_batch_prefill(running_batch):
        observed["chunked_prefill_size"] = sched.chunked_prefill_size
        observed["max_prefill_tokens"] = sched.max_prefill_tokens
        observed["dynamic_chunk_sizer"] = sched.dynamic_chunk_sizer
        out_batch = _FakeBatch([local_req], ForwardMode.EXTEND)
        sched.waiting_queue._leave([local_req])
        return NextBatchPlan(batch_to_run=out_batch, running_batch=running_batch)

    sched.get_new_batch_prefill = _spy_get_new_batch_prefill
    rb = _FakeBatch([], ForwardMode.DECODE)
    plan = get_next_disagg_decode_batch_hybrid(
        lambda _s, b: NextBatchPlan(batch_to_run=b, running_batch=b), sched, rb
    )
    assert plan.batch_to_run is not None
    assert observed == {
        "chunked_prefill_size": expected_chunked,
        "max_prefill_tokens": expected_max_prefill,
        "dynamic_chunk_sizer": None,
    }
    # Always restored after get_new_batch_prefill returns.
    assert sched.chunked_prefill_size == orig_chunked
    assert sched.max_prefill_tokens == orig_max_prefill
    assert sched.dynamic_chunk_sizer is fake_sizer

    # Also restored if get_new_batch_prefill raises.
    local_req2 = _FakeReq("local-clamp-err", 2500)
    add_request_to_queue_hybrid_decode(lambda *_a, **_kw: None, sched, local_req2)

    def _raise_prefill(_rb):
        raise RuntimeError("boom")

    sched.get_new_batch_prefill = _raise_prefill
    with pytest.raises(RuntimeError, match="boom"):
        get_next_disagg_decode_batch_hybrid(
            lambda _s, b: NextBatchPlan(batch_to_run=b, running_batch=b), sched, rb
        )
    assert sched.chunked_prefill_size == orig_chunked
    assert sched.max_prefill_tokens == orig_max_prefill
    assert sched.dynamic_chunk_sizer is fake_sizer
