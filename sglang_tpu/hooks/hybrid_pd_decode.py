# SPDX-License-Identifier: Apache-2.0
"""Adaptive Hybrid PD Decode hooks (local small-prefill + pure policy gate).

Why: Under Adaptive Hybrid PD (Stateful-Helper P0 + Decode Local Small-Prefill),
     a disaggregated TPU Decode worker keeps its own native TP-sharded HBM +
     compressed Host DRAM radix cache (Full KV + path-end SWA windows) and
     serves both standard Raiden-bootstrapped PD decode requests
     (``bootstrap_room != None``) and direct local-prefill requests
     (``bootstrap_room is None``) routed by ``hybrid_pd_router.py``.
     Core disaggregated Decode currently rejects ``bootstrap_room is None`` at
     intake, only schedules prebuilt decode batches in
     ``get_next_disagg_decode_batch_to_run``, and strips custom HTTP response
     headers from ``HTTPException`` in ``OpenAIServingBase.handle_request``.
How: Registers opt-in hooks strictly when
     ``SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL=1`` (zero hooks registered when
     disabled, keeping baseline PD Decode byte-identical):
     - ``TokenizerManager._init_req_state`` (BEFORE): forwards the router's
       ``X-Sglang-P0-Inflight`` header via ``obj.bootstrap_host`` for direct
       ``bootstrap_room is None`` Decode requests without modifying core ZMQ
       IPC structs.
     - ``Scheduler._handle_generate_request`` (AROUND): supplies a temporary
       sentinel ``bootstrap_room`` for direct local Decode requests so core's
       disaggregated intake validation preserves all normal model/spec checks.
     - ``Scheduler._add_request_to_queue`` (AROUND): probes Decode's exact
       Full+SWA ``tree_cache`` prefix hit, synchronizes hits across TP/CP
       ranks, calls the shared pure ``decide_hybrid_prefill_route(inputs, cfg)``
       function, immediately retires rejected requests with HTTP 409 +
       structured offload JSON (zero TPU forward executed), and enqueues
       admitted or retracted local requests into a dedicated
       ``local_waiting_queue`` separate from Raiden's ``waiting_queue``.
     - ``Scheduler.get_next_disagg_decode_batch_to_run`` (AROUND): zero-cost
       pass-through when no local prefill is queued/in-flight; otherwise merges
       completed local ``EXTEND`` batches into ``running_batch``, schedules
       local ``EXTEND`` chunks under ``swa_window_restore()`` clamped to
       ``DecodeReqToTokenPool.size``, and preserves Raiden prebuilt admission &
       decode progress (including when ``chunked_req`` is parked).
     - ``Scheduler.abort_request`` (AROUND): also aborts matching requests
       queued in ``local_waiting_queue``.
     - ``TokenizerManager._handle_abort_finish_reason`` (AROUND): raises
       ``fastapi.HTTPException(409, headers={"X-Sglang-Offload-Prefill": "1"})``
       for structured hybrid offload aborts even when ``is_stream=True`` (safe
       because offload rejection occurs before any stream chunk is emitted).
     - ``OpenAIServingBase.handle_request`` (AROUND): preserves the
       ``X-Sglang-Offload-Prefill: 1`` header on OpenAI HTTP 409 offload
       responses.
Upstream PR or issue: none (TPU Adaptive Hybrid PD Decode prototype; candidate
                      upstream hybrid PD decode seam).
Remove when: core disaggregated ``Scheduler`` and OpenAI entrypoint expose
             native hybrid local-prefill admission and structured offload
             headers on Decode workers.
"""

from __future__ import annotations

import contextlib
import logging
import weakref
from http import HTTPStatus
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

import fastapi

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.utils import is_unadmitted_reject, prepare_abort
from sglang.srt.managers.io_struct import AbortReq, GenerateReqInput
from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.common import _req_radix_key
from sglang.srt.observability.req_time_stats import set_schedule_time_batch
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel
from sglang_tpu.hybrid_pd_decode import (
    HYBRID_LOCAL_BOOTSTRAP_ROOM_SENTINEL,
    HYBRID_OFFLOAD_HEADER,
    HybridDecodeTelemetry,
    HybridRouteInputs,
    build_offload_payload,
    decide_hybrid_prefill_route,
    decode_p0_inflight,
    encode_p0_inflight,
    extract_p0_inflight_from_headers,
    format_offload_message,
    hybrid_decode_local_prefill_enabled,
    hybrid_log_every_from_envs,
    is_hybrid_offload_message,
    parse_offload_message,
    policy_config_from_envs,
    sync_hybrid_prefix_hits,
)
from sglang_tpu.pd_decode_swa_hicache import (
    swa_window_restore,
    uses_window_host_cache,
)

logger = logging.getLogger(__name__)

_TARGET_INIT_REQ_STATE = (
    "sglang.srt.managers.tokenizer_manager.TokenizerManager._init_req_state"
)
_TARGET_HANDLE_GENERATE_REQUEST = (
    "sglang.srt.managers.scheduler.Scheduler._handle_generate_request"
)
_TARGET_ADD_REQUEST_TO_QUEUE = (
    "sglang.srt.managers.scheduler.Scheduler._add_request_to_queue"
)
_TARGET_GET_NEXT_DISAGG_DECODE_BATCH = (
    "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin."
    "get_next_disagg_decode_batch_to_run"
)
_TARGET_ABORT_REQUEST = "sglang.srt.managers.scheduler.Scheduler.abort_request"
_TARGET_HANDLE_ABORT_FINISH_REASON = (
    "sglang.srt.managers.tokenizer_manager.TokenizerManager._handle_abort_finish_reason"
)
_TARGET_OPENAI_HANDLE_REQUEST = (
    "sglang.srt.entrypoints.openai.serving_base.OpenAIServingBase.handle_request"
)


class _HybridDecodeSchedulerState:
    """Per-Scheduler runtime state for Adaptive Hybrid PD Decode."""

    def __init__(self, scheduler: Any) -> None:
        self.policy_cfg = policy_config_from_envs()
        self.log_every = hybrid_log_every_from_envs()
        self.telemetry = HybridDecodeTelemetry()
        self.local_waiting_queue = IndexedReqList(
            ListKind.WAITING,
            abort=lambda recv_req: _abort_local_waiting(scheduler, self, recv_req),
        )
        # Admitted uncached delta tokens per queued/chunked local rid.
        self.admitted_delta_tokens: Dict[str, int] = {}

    def is_idle(self, scheduler: Any) -> bool:
        """True when no local prefill is queued, chunking, or finishing."""
        if len(self.local_waiting_queue) > 0:
            return False
        if getattr(scheduler, "chunked_req", None) is not None:
            return False
        last_batch = getattr(scheduler, "last_batch", None)
        if (
            last_batch is not None
            and getattr(last_batch, "forward_mode", None) is not None
            and last_batch.forward_mode.is_extend()
        ):
            return False
        return True

    def local_prefill_queue_tokens(self, scheduler: Any) -> int:
        """Total uncached tokens currently queued or chunking locally."""
        total = 0
        for req in self.local_waiting_queue:
            total += self.admitted_delta_tokens.get(
                req.rid, len(getattr(req, "origin_input_ids", ()))
            )
        chunked = getattr(scheduler, "chunked_req", None)
        if chunked is not None and getattr(chunked, "bootstrap_room", None) is None:
            extend_end = int(getattr(chunked, "extend_end", 0) or 0)
            prompt_len = len(getattr(chunked, "origin_input_ids", ()))
            if extend_end > 0:
                total += max(0, prompt_len - extend_end)
            else:
                total += self.admitted_delta_tokens.get(chunked.rid, prompt_len)
        return total


_SCHEDULER_STATES: weakref.WeakKeyDictionary[Any, _HybridDecodeSchedulerState] = (
    weakref.WeakKeyDictionary()
)


def get_hybrid_decode_state(scheduler: Any) -> _HybridDecodeSchedulerState:
    """Return (creating lazily) the per-scheduler Adaptive Hybrid PD state."""
    state = _SCHEDULER_STATES.get(scheduler)
    if state is None:
        state = _HybridDecodeSchedulerState(scheduler)
        _SCHEDULER_STATES[scheduler] = state
    return state


def _abort_local_waiting(
    scheduler: Any, state: _HybridDecodeSchedulerState, recv_req: AbortReq
) -> None:
    """Abort matching local prefill requests waiting in ``local_waiting_queue``."""
    for req in [r for r in state.local_waiting_queue if recv_req.matches(r.rid)]:
        state.admitted_delta_tokens.pop(req.rid, None)
        holds_kv = bool(getattr(getattr(req, "kv", None), "holds_kv", False))
        scheduler.request_retirer.abort(
            req,
            finished_reason=recv_req.finished_reason,
            checkpoint=holds_kv,
        )
        logger.debug("Hybrid PD Decode: aborted queued local request %s", req.rid)


def _live_running_decode_bs(
    scheduler: Any, running_batch: Optional[ScheduleBatch] = None
) -> int:
    """Count active non-finished decode requests on ``scheduler``."""
    rb = (
        running_batch
        if running_batch is not None
        else getattr(scheduler, "running_batch", None)
    )
    active_rids = set()

    if rb is not None and not rb.is_empty():
        for req in rb.reqs:
            if not req.finished():
                active_rids.add(req.rid)

    # Under overlap scheduling, a just-completed non-chunked local EXTEND batch
    # in last_batch is entering decode on the next tick.
    last_batch = getattr(scheduler, "last_batch", None)
    chunked = getattr(scheduler, "chunked_req", None)
    if (
        last_batch is not None
        and last_batch is not rb
        and getattr(last_batch, "forward_mode", None) is not None
        and last_batch.forward_mode.is_extend()
    ):
        for req in last_batch.reqs:
            if req is not chunked and not req.finished():
                active_rids.add(req.rid)

    return len(active_rids)


@contextlib.contextmanager
def _maybe_swa_window_restore(tree_cache: Any) -> Iterator[None]:
    """Enter ``swa_window_restore()`` only when ``tree_cache`` keeps path-end
    SWA windows in host DRAM, enabling strict Full+SWA matching and H2D load."""
    if tree_cache is not None and uses_window_host_cache(tree_cache):
        with swa_window_restore():
            yield
    else:
        yield


def _probe_local_prefix_hit(scheduler: Any, req: Any) -> Tuple[int, int]:
    """Read-only probe of Decode's local L1 HBM + L2 Host DRAM prefix hit.

    Does not lock radix nodes or mutate ``req.last_node``; ``get_new_batch_prefill``
    performs the authoritative match and lock acquisition at schedule time.

    Args:
        scheduler: Disaggregated Decode ``Scheduler``.
        req: Candidate local-prefill ``Req``.

    Returns:
        ``(device_prefix_len, host_hit_length)`` in tokens.
    """
    tree_cache = getattr(scheduler, "tree_cache", None)
    if tree_cache is None or getattr(tree_cache, "disable", False):
        return 0, 0
    token_ids = req.origin_input_ids + req.output_ids
    if not token_ids:
        return 0, 0
    try:
        key = _req_radix_key(tree_cache, req, token_ids)
        with _maybe_swa_window_restore(tree_cache):
            result = tree_cache.match_prefix(
                MatchPrefixParams(
                    key=key,
                    cow_mamba=False,
                    defer_cow_slot=True,
                    req=req,
                    ignore_swa_kv_miss=False,
                )
            )
    except Exception:
        logger.debug(
            "Hybrid PD Decode: prefix probe failed for %s; treating as miss",
            getattr(req, "rid", "<unknown>"),
            exc_info=True,
        )
        return 0, 0
    return int(result.device_prefix_len), int(result.host_hit_length)


def _is_tp0_rank() -> bool:
    try:
        parallel = get_parallel()
        return parallel.attn_tp_rank == 0 and parallel.attn_cp_rank == 0
    except Exception:
        return True


def _maybe_log_telemetry(state: _HybridDecodeSchedulerState) -> None:
    cadence = state.log_every
    if cadence <= 0 or state.telemetry.evaluated % cadence != 0:
        return
    if not _is_tp0_rank():
        return
    logger.info(
        "Hybrid PD Decode telemetry: %s",
        state.telemetry.snapshot(),
    )


def inject_hybrid_router_hints(
    self: Any,
    obj: Any,
    request: Any = None,
) -> None:
    """BEFORE hook on ``TokenizerManager._init_req_state``: forward the
    router's ``X-Sglang-P0-Inflight`` header via ``obj.bootstrap_host`` for
    direct ``bootstrap_room is None`` Decode requests.
    """
    if request is None or not isinstance(obj, GenerateReqInput):
        return
    if not hybrid_decode_local_prefill_enabled():
        return
    try:
        if get_disagg().disaggregation_mode != "decode":
            return
    except Exception:
        return

    req_path = getattr(getattr(request, "url", None), "path", "")
    if req_path == "/generate" and getattr(obj, "stream", False):
        setattr(obj, "_sglang_hybrid_raw_generate_stream", True)

    p0_inflight = extract_p0_inflight_from_headers(getattr(request, "headers", None))
    if p0_inflight <= 0:
        return
    encoded = encode_p0_inflight(p0_inflight)
    if getattr(obj, "is_single", True):
        if obj.bootstrap_room is None and obj.bootstrap_host is None:
            obj.bootstrap_host = encoded
    elif isinstance(obj.bootstrap_host, list) and isinstance(obj.bootstrap_room, list):
        for idx in range(min(len(obj.bootstrap_host), len(obj.bootstrap_room))):
            if obj.bootstrap_room[idx] is None and obj.bootstrap_host[idx] is None:
                obj.bootstrap_host[idx] = encoded


def allow_hybrid_local_generate_request(
    original_fn: Callable,
    self: Any,
    recv_req: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """AROUND hook on ``Scheduler._handle_generate_request``: permit direct
    ``bootstrap_room is None`` requests on disaggregated Decode when Adaptive
    Hybrid PD local prefill is enabled, preserving all upstream validations.
    """
    if (
        self.disaggregation_mode == DisaggregationMode.DECODE
        and hybrid_decode_local_prefill_enabled()
        and getattr(recv_req, "bootstrap_room", None) is None
        and not is_health_check_generate_req(recv_req)
    ):
        recv_req.bootstrap_room = HYBRID_LOCAL_BOOTSTRAP_ROOM_SENTINEL
        try:
            return original_fn(self, recv_req, *args, **kwargs)
        finally:
            recv_req.bootstrap_room = None
    return original_fn(self, recv_req, *args, **kwargs)


def add_request_to_queue_hybrid_decode(
    original_fn: Callable,
    self: Any,
    req: Any,
    is_retracted: bool = False,
) -> Any:
    """AROUND hook on ``Scheduler._add_request_to_queue``: run TP-synchronized
    ``decide_hybrid_prefill_route`` admission for direct local Decode requests
    while leaving standard Raiden PD requests untouched.
    """
    if (
        self.disaggregation_mode != DisaggregationMode.DECODE
        or not hybrid_decode_local_prefill_enabled()
        or is_health_check_generate_req(req)
    ):
        return original_fn(self, req, is_retracted=is_retracted)

    is_local = (
        req.bootstrap_room is None
        or req.bootstrap_room == HYBRID_LOCAL_BOOTSTRAP_ROOM_SENTINEL
    )
    if not is_local:
        return original_fn(self, req, is_retracted=is_retracted)

    # Normalize the temporary intake sentinel and extract router P0 inflight hint.
    if req.bootstrap_room == HYBRID_LOCAL_BOOTSTRAP_ROOM_SENTINEL:
        req.bootstrap_room = None
    p0_inflight_reqs, matched_carrier = decode_p0_inflight(
        getattr(req, "bootstrap_host", None)
    )
    if matched_carrier:
        req.bootstrap_host = None

    self.invariant_checker.expect_output(req)
    if not self._set_or_validate_priority(req):
        return
    if not is_retracted and is_unadmitted_reject(req):
        self.request_retirer.retire_unadmitted(req)
        return

    state = get_hybrid_decode_state(self)
    if is_retracted:
        req.storage_prefetch_retry_attempts = 0
        req.storage_prefetch_last_match_len = None
        req.staged_prefetch_plan = None
        state.admitted_delta_tokens.setdefault(
            req.rid, len(getattr(req, "origin_input_ids", ()))
        )
        move([req], state.local_waiting_queue)
        req.time_stats.set_wait_queue_entry_time()
        return

    raw_device_hit, raw_host_hit = _probe_local_prefix_hit(self, req)
    device_hit, host_hit = sync_hybrid_prefix_hits(
        self,
        device_prefix_len=raw_device_hit,
        host_hit_length=raw_host_hit,
    )
    input_len = len(req.origin_input_ids)
    prefix_hit_len = min(input_len, max(0, device_hit) + max(0, host_hit))
    delta_tokens = max(0, input_len - prefix_hit_len)

    inputs = HybridRouteInputs(
        input_len=input_len,
        prefix_hit_len=prefix_hit_len,
        delta_tokens=delta_tokens,
        running_decode_bs=_live_running_decode_bs(self),
        local_prefill_queue_tokens=state.local_prefill_queue_tokens(self),
        p0_inflight_reqs=p0_inflight_reqs,
    )
    decision = decide_hybrid_prefill_route(inputs, state.policy_cfg)
    state.telemetry.record(inputs, decision)
    _maybe_log_telemetry(state)

    if not decision.run_local:
        payload = build_offload_payload(
            inputs,
            decision,
            device_prefix_len=device_hit,
            host_hit_length=host_hit,
        )
        prepare_abort(
            req,
            format_offload_message(payload),
            status_code=int(HTTPStatus.CONFLICT),
        )
        self.request_retirer.retire_unadmitted(req)
        return

    state.admitted_delta_tokens[req.rid] = delta_tokens
    move([req], state.local_waiting_queue)
    req.time_stats.set_wait_queue_entry_time()
    req.arrival_processed_tokens = getattr(self, "processed_tokens_counter", 0)
    return


def _merge_completed_local_extend_batch(
    scheduler: Any,
    state: _HybridDecodeSchedulerState,
    running_batch: ScheduleBatch,
) -> ScheduleBatch:
    """Merge a completed local ``EXTEND`` ``last_batch`` into ``running_batch``
    and stash any continuing ``chunked_req`` (mirrors ``get_next_batch_to_run``).
    """
    reqs_to_exclude = set()
    chunked = getattr(scheduler, "chunked_req", None)
    if chunked is not None:
        reqs_to_exclude.add(chunked)
        if chunked.extend_end > chunked.prefix_len:
            scheduler.stash_chunked_request(chunked, mid_prefill=True)

    last_batch = getattr(scheduler, "last_batch", None)
    if (
        last_batch is not None
        and getattr(last_batch, "forward_mode", None) is not None
        and last_batch.forward_mode.is_extend()
    ):
        if getattr(last_batch, "chunked_req", None) is not None:
            reqs_to_exclude.add(last_batch.chunked_req)

        last_bs = last_batch.batch_size()
        last_batch.filter_batch(reqs_to_exclude=list(reqs_to_exclude))
        if last_batch.batch_size() < last_bs:
            running_batch.batch_is_full = False

        if not last_batch.is_empty() and last_batch is not running_batch:
            newly_running = [
                r for r in last_batch.reqs if r not in scheduler.running_reqs
            ]
            if newly_running:
                move(newly_running, scheduler.running_reqs)
            for r in last_batch.reqs:
                state.admitted_delta_tokens.pop(r.rid, None)
            if running_batch.is_empty():
                running_batch = last_batch
            else:
                running_batch.merge_batch(last_batch)

    running_bs = running_batch.batch_size()
    running_batch.filter_batch()
    if running_batch.batch_size() < running_bs:
        running_batch.batch_is_full = False
    return running_batch


def _max_compiled_extend_tokens(scheduler: Any) -> Optional[int]:
    """Return the tightest compiled EXTEND token ceiling on Decode, or ``None``.

    Inspects both any live ``compile_policy.t_bucketer.max_val`` on the target
    model runner and ``server_args.tpu_compile_tokens`` (falling back to
    ``get_exec().graph.tpu_compile_tokens``) so local ``EXTEND`` batches can
    never overflow ``TokenBucketer`` even when ``chunked_prefill_size`` or
    ``max_prefill_tokens`` in the serving profile is larger.
    """
    candidates: list[int] = []

    tp_worker = getattr(scheduler, "tp_worker", None)
    for worker in (tp_worker, getattr(tp_worker, "target_worker", None)):
        model_runner = getattr(worker, "model_runner", None)
        compile_policy = getattr(model_runner, "compile_policy", None)
        t_bucketer = getattr(compile_policy, "t_bucketer", None)
        max_val = getattr(t_bucketer, "max_val", None)
        if isinstance(max_val, int) and max_val > 0:
            candidates.append(max_val)

    server_args = getattr(scheduler, "server_args", None)
    tokens = getattr(server_args, "tpu_compile_tokens", None)
    if not tokens:
        try:
            tokens = get_exec().graph.tpu_compile_tokens
        except Exception:
            tokens = None
    if tokens:
        positive = [int(t) for t in tokens if int(t) > 0]
        if positive:
            candidates.append(max(positive))

    return min(candidates) if candidates else None


def get_next_disagg_decode_batch_hybrid(
    original_fn: Callable,
    self: Any,
    running_batch: ScheduleBatch,
) -> NextBatchPlan:
    """AROUND hook on ``get_next_disagg_decode_batch_to_run``: zero-cost
    pass-through when idle; otherwise interleave admitted local ``EXTEND``
    batches with Raiden prebuilt ``DECODE`` batches.
    """
    if not hybrid_decode_local_prefill_enabled():
        return original_fn(self, running_batch)

    state = _SCHEDULER_STATES.get(self)
    if state is None or state.is_idle(self):
        return original_fn(self, running_batch)

    # Step 1: Merge completed local EXTEND last_batch into running_batch and
    # stash any continuing chunked_req before making the next decision.
    running_batch = _merge_completed_local_extend_batch(self, state, running_batch)

    # Step 2: Schedule a local EXTEND chunk if queued or continuing chunked_req.
    has_local_work = (
        len(state.local_waiting_queue) > 0
        or getattr(self, "chunked_req", None) is not None
    )
    new_batch = None
    if has_local_work:
        # DecodeReqToTokenPool adds pre_alloc_size rows beyond pool.size; clamp
        # local admission to min(pool.size, max_running_requests) so local
        # prefills never spill into reserved prealloc slots.
        pool_size = getattr(self.req_to_token_pool, "size", self.max_running_requests)
        decode_cap = min(pool_size, self.max_running_requests)
        can_try_prefill = (
            getattr(self, "chunked_req", None) is not None
            or running_batch.batch_size() < decode_cap
        )
        if can_try_prefill:
            saved_waiting_queue = self.waiting_queue
            saved_max_running = self.max_running_requests
            saved_is_mixed_chunk = getattr(self, "is_mixed_chunk", False)
            has_chunked_prefill = hasattr(self, "chunked_prefill_size")
            saved_chunked_prefill = getattr(self, "chunked_prefill_size", None)
            has_max_prefill = hasattr(self, "max_prefill_tokens")
            saved_max_prefill = getattr(self, "max_prefill_tokens", None)
            has_dynamic_chunk_sizer = hasattr(self, "dynamic_chunk_sizer")
            saved_dynamic_chunk_sizer = getattr(self, "dynamic_chunk_sizer", None)
            max_compiled_tokens = _max_compiled_extend_tokens(self)
            self.waiting_queue = state.local_waiting_queue
            self.max_running_requests = decode_cap
            if hasattr(self, "is_mixed_chunk"):
                self.is_mixed_chunk = False
            if max_compiled_tokens is not None:
                if has_chunked_prefill:
                    self.chunked_prefill_size = (
                        max_compiled_tokens
                        if saved_chunked_prefill is None or saved_chunked_prefill <= 0
                        else min(saved_chunked_prefill, max_compiled_tokens)
                    )
                if has_max_prefill and saved_max_prefill is not None:
                    self.max_prefill_tokens = min(
                        saved_max_prefill, max_compiled_tokens
                    )
                if has_dynamic_chunk_sizer:
                    self.dynamic_chunk_sizer = None
            try:
                with _maybe_swa_window_restore(getattr(self, "tree_cache", None)):
                    prefill_plan = self.get_new_batch_prefill(running_batch)
            finally:
                self.waiting_queue = saved_waiting_queue
                self.max_running_requests = saved_max_running
                if hasattr(self, "is_mixed_chunk"):
                    self.is_mixed_chunk = saved_is_mixed_chunk
                if has_chunked_prefill:
                    self.chunked_prefill_size = saved_chunked_prefill
                if has_max_prefill:
                    self.max_prefill_tokens = saved_max_prefill
                if has_dynamic_chunk_sizer:
                    self.dynamic_chunk_sizer = saved_dynamic_chunk_sizer
            new_batch = prefill_plan.batch_to_run
            running_batch = prefill_plan.running_batch

    if new_batch is not None:
        chunked = getattr(self, "chunked_req", None)
        for r in new_batch.reqs:
            if r is not chunked:
                state.admitted_delta_tokens.pop(r.rid, None)
        ret = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(new_batch)
        if ret:
            set_schedule_time_batch(ret)
        return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)

    # Step 3: No local EXTEND ran this step.
    if getattr(self, "chunked_req", None) is None:
        # Safe to admit Raiden prebuilt batches and advance decode normally.
        return original_fn(self, running_batch)

    # A local chunked_req is parked temporarily (e.g. awaiting HBM budget).
    # Skip _process_decode_prebuilt_batch (which asserts chunked_req is None)
    # and advance running_batch decode steps directly to free memory.
    if not running_batch.is_empty():
        running_batch = self.update_running_batch(running_batch)
    ret = running_batch if not running_batch.is_empty() else None
    ret = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(ret)
    if ret:
        set_schedule_time_batch(ret)
    return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)


def abort_request_hybrid_decode(
    original_fn: Callable,
    self: Any,
    recv_req: AbortReq,
) -> Any:
    """AROUND hook on ``Scheduler.abort_request``: also abort queued local
    prefill requests in ``local_waiting_queue``.
    """
    result = original_fn(self, recv_req)
    state = _SCHEDULER_STATES.get(self)
    if state is not None and len(state.local_waiting_queue) > 0:
        state.local_waiting_queue.abort(recv_req)
    return result


async def handle_abort_finish_reason_hybrid_decode(
    original_fn: Callable,
    self: Any,
    out: dict,
    state: Any,
    is_stream: bool,
) -> Optional[dict]:
    """AROUND hook on ``TokenizerManager._handle_abort_finish_reason``: raise
    HTTP 409 + ``X-Sglang-Offload-Prefill: 1`` for structured hybrid offload
    rejections even on streaming requests (safe because offload happens at
    intake before any token is generated or HTTP 200 headers are flushed).
    """
    finish_reason = out.get("meta_info", {}).get("finish_reason", {})
    if (
        finish_reason.get("type") == "abort"
        and finish_reason.get("status_code") == HTTPStatus.CONFLICT
        and is_hybrid_offload_message(finish_reason.get("message"))
    ):
        if self.rid_to_state.get(state.obj.rid) is state:
            del self.rid_to_state[state.obj.rid]
        release_task = self._release_lora_once(state)
        if release_task is not None:
            await release_task
        if is_stream and getattr(
            state.obj, "_sglang_hybrid_raw_generate_stream", False
        ):
            # /generate with stream=True already committed HTTP 200 before
            # iterating generate_request; yield out so the first SSE frame
            # carries SGLANG_HYBRID_OFFLOAD_PREFILL for router fallback.
            return out
        raise fastapi.HTTPException(
            status_code=HTTPStatus.CONFLICT,
            detail=finish_reason["message"],
            headers={HYBRID_OFFLOAD_HEADER: "1"},
        )
    return await original_fn(self, out, state, is_stream)


async def handle_openai_request_hybrid_decode(
    original_fn: Callable,
    self: Any,
    request: Any,
    raw_request: Any,
) -> Any:
    """AROUND hook on ``OpenAIServingBase.handle_request``: attach
    ``X-Sglang-Offload-Prefill: 1`` to HTTP 409 responses whose error message
    carries a structured hybrid offload marker.
    """
    response = await original_fn(self, request, raw_request)
    if getattr(response, "status_code", None) == HTTPStatus.CONFLICT:
        body = getattr(response, "body", None)
        body_text = (
            body.decode("utf-8", errors="ignore")
            if isinstance(body, (bytes, bytearray))
            else body
        )
        if parse_offload_message(body_text) is not None:
            response.headers[HYBRID_OFFLOAD_HEADER] = "1"
    return response


def hook_specs() -> list[tuple[str, object, HookType]]:
    """Return hook specs when ``SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL=1``."""
    if not hybrid_decode_local_prefill_enabled():
        return []
    return [
        (_TARGET_INIT_REQ_STATE, inject_hybrid_router_hints, HookType.BEFORE),
        (
            _TARGET_HANDLE_GENERATE_REQUEST,
            allow_hybrid_local_generate_request,
            HookType.AROUND,
        ),
        (
            _TARGET_ADD_REQUEST_TO_QUEUE,
            add_request_to_queue_hybrid_decode,
            HookType.AROUND,
        ),
        (
            _TARGET_GET_NEXT_DISAGG_DECODE_BATCH,
            get_next_disagg_decode_batch_hybrid,
            HookType.AROUND,
        ),
        (_TARGET_ABORT_REQUEST, abort_request_hybrid_decode, HookType.AROUND),
        (
            _TARGET_HANDLE_ABORT_FINISH_REASON,
            handle_abort_finish_reason_hybrid_decode,
            HookType.AROUND,
        ),
        (
            _TARGET_OPENAI_HANDLE_REQUEST,
            handle_openai_request_hybrid_decode,
            HookType.AROUND,
        ),
    ]
