# SPDX-License-Identifier: Apache-2.0
"""Decode-side runtime adapter for Adaptive Hybrid PD.

Wires ``sglang_tpu.hybrid_pd_policy.decide_hybrid_prefill_route`` into a
disaggregated TPU Decode worker:

- Reads the Phase-1 ``HybridPolicyConfig`` thresholds from ``sglang_tpu.envs``.
- Carries the router's ``X-Sglang-P0-Inflight`` header across core ZMQ IPC via
  ``bootstrap_host`` (only for direct ``bootstrap_room is None`` Decode
  requests, avoiding any edit to core IPC structs under ``python/sglang/srt/``).
- Formats and parses the structured HTTP 409 + ``X-Sglang-Offload-Prefill: 1``
  offload payload for transparent router fallback to ``P0 -> Raiden -> D_i``.
- Synchronizes ``(device_prefix_len, host_hit_length)`` across TP/CP ranks via
  a ``MIN`` all-reduce so every rank runs the exact same
  ``decide_hybrid_prefill_route`` decision.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.distributed as dist

from sglang_tpu.envs import envs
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

__all__ = [
    "HYBRID_LOCAL_BOOTSTRAP_HOST_PREFIX",
    "HYBRID_LOCAL_BOOTSTRAP_ROOM_SENTINEL",
    "HYBRID_OFFLOAD_HEADER",
    "HYBRID_OFFLOAD_MARKER",
    "HYBRID_P0_INFLIGHT_HEADER",
    "HybridDecodeTelemetry",
    "HybridPolicyConfig",
    "HybridRouteDecision",
    "HybridRouteInputs",
    "REASON_COLD_IDLE_SPILL",
    "REASON_LOCAL_WARM",
    "REASON_OFFLOAD_BACKLOG",
    "REASON_OFFLOAD_BUSY_P90",
    "REASON_OFFLOAD_DELTA_CAP",
    "REASON_OFFLOAD_MISS",
    "build_offload_payload",
    "decide_hybrid_prefill_route",
    "decode_p0_inflight",
    "encode_p0_inflight",
    "extract_p0_inflight_from_headers",
    "format_offload_message",
    "hybrid_decode_local_prefill_enabled",
    "hybrid_log_every_from_envs",
    "is_hybrid_offload_message",
    "parse_offload_message",
    "policy_config_from_envs",
    "sync_hybrid_prefix_hits",
]

# HTTP response header & structured abort-message prefix for router fallback.
HYBRID_OFFLOAD_HEADER = "X-Sglang-Offload-Prefill"
HYBRID_OFFLOAD_MARKER = "SGLANG_HYBRID_OFFLOAD_PREFILL:"

# HTTP request header forwarded by hybrid_pd_router.py -> Decode so Decode sees
# live P0 in-flight concurrency during cold-start idle-Decode spill decisions.
HYBRID_P0_INFLIGHT_HEADER = "X-Sglang-P0-Inflight"

# Internal IPC carrier on GenerateReqInput/TokenizedGenerateReqInput/Req so
# direct local-prefill requests traverse core ZMQ IPC without modifying core
# struct definitions under python/sglang/srt/.
HYBRID_LOCAL_BOOTSTRAP_HOST_PREFIX = "__sglang_hybrid_local__:"
HYBRID_LOCAL_BOOTSTRAP_ROOM_SENTINEL = -1


def hybrid_decode_local_prefill_enabled() -> bool:
    """Whether Adaptive Hybrid PD local small-prefill is enabled on Decode."""
    return bool(envs.SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL.get())


def policy_config_from_envs() -> HybridPolicyConfig:
    """Build ``HybridPolicyConfig`` from ``sglang_tpu.envs``."""
    return HybridPolicyConfig(
        t_local_max=max(0, int(envs.SGLANG_TPU_HYBRID_DECODE_T_LOCAL_MAX.get())),
        b_busy_guard=max(0, int(envs.SGLANG_TPU_HYBRID_DECODE_B_BUSY_GUARD.get())),
        t_busy_max=max(0, int(envs.SGLANG_TPU_HYBRID_DECODE_T_BUSY_MAX.get())),
        q_local_max=max(0, int(envs.SGLANG_TPU_HYBRID_DECODE_Q_LOCAL_MAX.get())),
        p0_spill_inflight=max(
            0, int(envs.SGLANG_TPU_HYBRID_DECODE_P0_SPILL_INFLIGHT.get())
        ),
        t_cold_max=max(0, int(envs.SGLANG_TPU_HYBRID_DECODE_T_COLD_MAX.get())),
    )


def hybrid_log_every_from_envs() -> int:
    """Return TP0 periodic telemetry log cadence (0 disables)."""
    return max(0, int(envs.SGLANG_TPU_HYBRID_DECODE_LOG_EVERY.get()))


def _parse_nonneg_int(raw: Any) -> int:
    if raw is None:
        return 0
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return 0
    return val if val > 0 else 0


def extract_p0_inflight_from_headers(headers: Optional[Mapping[str, Any]]) -> int:
    """Parse ``X-Sglang-P0-Inflight`` from incoming HTTP headers."""
    if not headers:
        return 0
    target = HYBRID_P0_INFLIGHT_HEADER.lower()
    for key, val in headers.items():
        if str(key).lower() == target:
            return _parse_nonneg_int(val)
    return 0


def encode_p0_inflight(p0_inflight_reqs: int) -> str:
    """Encode ``p0_inflight_reqs`` into the ``bootstrap_host`` IPC carrier."""
    return f"{HYBRID_LOCAL_BOOTSTRAP_HOST_PREFIX}{max(0, int(p0_inflight_reqs))}"


def decode_p0_inflight(bootstrap_host: Any) -> Tuple[int, bool]:
    """Decode ``p0_inflight_reqs`` from ``bootstrap_host``.

    Returns:
        ``(p0_inflight_reqs, matched_prefix)`` where ``matched_prefix`` is True
        iff ``bootstrap_host`` carried the internal hybrid-local prefix.
    """
    if not isinstance(bootstrap_host, str) or not bootstrap_host.startswith(
        HYBRID_LOCAL_BOOTSTRAP_HOST_PREFIX
    ):
        return 0, False
    raw = bootstrap_host[len(HYBRID_LOCAL_BOOTSTRAP_HOST_PREFIX) :]
    return _parse_nonneg_int(raw), True


def build_offload_payload(
    inputs: HybridRouteInputs,
    decision: HybridRouteDecision,
    *,
    device_prefix_len: int,
    host_hit_length: int,
) -> Dict[str, Any]:
    """Build structured JSON telemetry for HTTP 409 offload responses."""
    return {
        "offload_to_prefill": not decision.run_local,
        "reason": decision.reason,
        "input_len": int(inputs.input_len),
        "prefix_hit_len": int(inputs.prefix_hit_len),
        "device_prefix_len": max(0, int(device_prefix_len)),
        "host_hit_length": max(0, int(host_hit_length)),
        "delta_tokens": int(inputs.delta_tokens),
        "running_decode_bs": int(inputs.running_decode_bs),
        "local_prefill_queue_tokens": int(inputs.local_prefill_queue_tokens),
        "p0_inflight_reqs": int(inputs.p0_inflight_reqs),
    }


def format_offload_message(payload: Mapping[str, Any]) -> str:
    """Format a structured offload abort message parsed by router & hooks."""
    return HYBRID_OFFLOAD_MARKER + json.dumps(
        dict(payload), separators=(",", ":"), sort_keys=True
    )


def is_hybrid_offload_message(message: Any) -> bool:
    """Return True if ``message`` carries a structured hybrid offload payload."""
    return isinstance(message, str) and message.startswith(HYBRID_OFFLOAD_MARKER)


def parse_offload_message(message: Any) -> Optional[Dict[str, Any]]:
    """Extract the structured offload telemetry dict from an error string/JSON."""
    if isinstance(message, dict):
        if message.get("offload_to_prefill") is True:
            return dict(message)
        for key in ("detail", "message", "error", "meta_info", "finish_reason"):
            nested = message.get(key)
            if nested is not None:
                parsed = parse_offload_message(nested)
                if parsed is not None:
                    return parsed
        return None
    if not isinstance(message, str):
        return None
    text = message.strip()
    if text.startswith(HYBRID_OFFLOAD_MARKER):
        try:
            obj = json.loads(text[len(HYBRID_OFFLOAD_MARKER) :])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            return parse_offload_message(obj)
        except json.JSONDecodeError:
            return None
    return None


@dataclass
class HybridDecodeTelemetry:
    """Cumulative Decode-side counters for Adaptive Hybrid PD admission."""

    evaluated: int = 0
    admitted: int = 0
    offloaded: int = 0
    total_admitted_delta: int = 0
    admitted_by_reason: Dict[str, int] = field(default_factory=dict)
    offloaded_by_reason: Dict[str, int] = field(default_factory=dict)

    def record(self, inputs: HybridRouteInputs, decision: HybridRouteDecision) -> None:
        self.evaluated += 1
        if decision.run_local:
            self.admitted += 1
            self.total_admitted_delta += max(0, int(inputs.delta_tokens))
            self.admitted_by_reason[decision.reason] = (
                self.admitted_by_reason.get(decision.reason, 0) + 1
            )
        else:
            self.offloaded += 1
            self.offloaded_by_reason[decision.reason] = (
                self.offloaded_by_reason.get(decision.reason, 0) + 1
            )

    def snapshot(self) -> Dict[str, Any]:
        return {
            "evaluated": self.evaluated,
            "admitted": self.admitted,
            "offloaded": self.offloaded,
            "total_admitted_delta": self.total_admitted_delta,
            "admitted_by_reason": dict(self.admitted_by_reason),
            "offloaded_by_reason": dict(self.offloaded_by_reason),
        }


def sync_hybrid_prefix_hits(
    scheduler: Any,
    *,
    device_prefix_len: int,
    host_hit_length: int,
) -> Tuple[int, int]:
    """Synchronize ``(device_prefix_len, host_hit_length)`` across TP/CP ranks.

    Uses ``MIN`` on ``attn_tp_cpu_group`` and ``attn_cp_cpu_group`` so every
    rank evaluates ``decide_hybrid_prefill_route`` with identical inputs and
    never diverges into a collective hang.
    """
    groups = []
    if getattr(scheduler, "attn_tp_size", 1) > 1:
        tp_group = getattr(scheduler, "attn_tp_cpu_group", None)
        if tp_group is not None:
            groups.append(tp_group)
    if getattr(scheduler, "attn_cp_size", 1) > 1:
        cp_group = getattr(scheduler, "attn_cp_cpu_group", None)
        if cp_group is not None:
            groups.append(cp_group)
    if not groups or not dist.is_available() or not dist.is_initialized():
        return int(device_prefix_len), int(host_hit_length)

    hit_tensor = torch.tensor(
        [int(device_prefix_len), int(host_hit_length)], dtype=torch.int64
    )
    for group in groups:
        dist.all_reduce(hit_tensor, op=dist.ReduceOp.MIN, group=group)
    return int(hit_tensor[0].item()), int(hit_tensor[1].item())
