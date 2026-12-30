# SPDX-License-Identifier: Apache-2.0
"""Pure, side-effect-free routing policy for Adaptive Hybrid PD Decode.

Stdlib-only so both the TPU Decode scheduler hook and the standalone
``hybrid_pd_router.py`` import and call the exact same
``decide_hybrid_prefill_route`` function with zero duplicated logic.
"""

from __future__ import annotations

from dataclasses import dataclass

# Canonical decision reasons emitted by decide_hybrid_prefill_route.
REASON_LOCAL_WARM = "local_warm"
REASON_COLD_IDLE_SPILL = "cold_idle_spill"
REASON_OFFLOAD_BACKLOG = "offload_backlog"
REASON_OFFLOAD_MISS = "offload_miss"
REASON_OFFLOAD_DELTA_CAP = "offload_delta_cap"
REASON_OFFLOAD_BUSY_P90 = "offload_busy_p90"


@dataclass(frozen=True)
class HybridPolicyConfig:
    """Explicit Phase-1 admission thresholds for Adaptive Hybrid PD.

    Attributes:
        t_local_max: Max uncached suffix tokens for a warm local prefill on
            Decode when ``running_decode_bs < b_busy_guard`` (tokens).
        b_busy_guard: Active decode batch size at or above which local prefill
            delta tightens to ``t_busy_max`` to protect p90 interactivity
            (requests; 0 disables tightening).
        t_busy_max: Max uncached suffix tokens for a warm local prefill while
            ``running_decode_bs >= b_busy_guard`` (tokens).
        q_local_max: Max already-queued local prefill tokens on Decode before
            new arrivals offload to Prefill P0 (tokens).
        p0_spill_inflight: Minimum in-flight requests on Prefill P0 required
            before an idle Decode (``running_decode_bs == 0``) absorbs a cold
            Turn-0 prompt locally (requests).
        t_cold_max: Max prompt length an idle Decode may absorb during a cold
            Turn-0 spill (tokens).
    """

    t_local_max: int = 4096
    b_busy_guard: int = 4
    t_busy_max: int = 2048
    q_local_max: int = 4096
    p0_spill_inflight: int = 4
    t_cold_max: int = 32768


@dataclass(frozen=True)
class HybridRouteInputs:
    """Live per-request inputs to ``decide_hybrid_prefill_route``.

    Attributes:
        input_len: Full prompt length (tokens).
        prefix_hit_len: Cached prefix length resident on Decode (tokens).
        delta_tokens: Uncached tokens to prefill (tokens).
        running_decode_bs: Currently active decode requests on Decode.
        local_prefill_queue_tokens: Uncached tokens already queued/in-flight
            for local prefill on Decode (tokens).
        p0_inflight_reqs: Current in-flight requests on Prefill P0.
    """

    input_len: int
    prefix_hit_len: int
    delta_tokens: int
    running_decode_bs: int
    local_prefill_queue_tokens: int
    p0_inflight_reqs: int = 0


@dataclass(frozen=True)
class HybridRouteDecision:
    """Output of ``decide_hybrid_prefill_route``."""

    run_local: bool
    reason: str


def decide_hybrid_prefill_route(
    inputs: HybridRouteInputs,
    cfg: HybridPolicyConfig,
) -> HybridRouteDecision:
    """Decide whether a request runs prefill locally on Decode or offloads to P0.

    Args:
        inputs: Live prompt, prefix-hit, Decode load, and P0 load snapshot.
        cfg: Explicit Phase-1 admission thresholds.

    Returns:
        ``HybridRouteDecision(run_local, reason)`` where ``run_local=True``
        means run local ``EXTEND`` on Decode and ``run_local=False`` means
        offload to ``P0 -> Raiden -> D_i``.
    """
    prefix_hit = max(0, int(inputs.prefix_hit_len))
    delta = max(0, int(inputs.delta_tokens))
    running_bs = max(0, int(inputs.running_decode_bs))
    queue_tokens = max(0, int(inputs.local_prefill_queue_tokens))
    p0_inflight = max(0, int(inputs.p0_inflight_reqs))

    if queue_tokens > cfg.q_local_max or (
        queue_tokens > 0 and queue_tokens + delta > cfg.q_local_max
    ):
        return HybridRouteDecision(run_local=False, reason=REASON_OFFLOAD_BACKLOG)

    if prefix_hit <= 0:
        if (
            running_bs == 0
            and p0_inflight >= cfg.p0_spill_inflight
            and cfg.t_cold_max > 0
            and delta <= cfg.t_cold_max
        ):
            return HybridRouteDecision(run_local=True, reason=REASON_COLD_IDLE_SPILL)
        return HybridRouteDecision(run_local=False, reason=REASON_OFFLOAD_MISS)

    if cfg.t_local_max <= 0 or delta > cfg.t_local_max:
        return HybridRouteDecision(run_local=False, reason=REASON_OFFLOAD_DELTA_CAP)

    if (
        cfg.b_busy_guard > 0
        and running_bs >= cfg.b_busy_guard
        and (cfg.t_busy_max <= 0 or delta > cfg.t_busy_max)
    ):
        return HybridRouteDecision(run_local=False, reason=REASON_OFFLOAD_BUSY_P90)

    return HybridRouteDecision(run_local=True, reason=REASON_LOCAL_WARM)
