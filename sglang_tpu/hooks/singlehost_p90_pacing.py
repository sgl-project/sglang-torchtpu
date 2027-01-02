# SPDX-License-Identifier: Apache-2.0
"""Deterministic single-host TPU7x P90-P50 interactivity gap Band-Pass controller.

Why: On single-host TPU7x AgentX serving (e.g. Muse Spark Open 816B TP8/EP8
     with DFlash2 MK + SPTP Wave 1c + Host KV compression at c=32/c=48), naive
     prefill/decode interleaving exhibits a 27.5%-32.2% relative interactivity
     gap ``(Intv_p50 - Intv_p90) / Intv_p50`` driven by four coupled causes:
     (1) decode batch-size collapse into the steep ``bs=1..4`` region inflating
     ``Intv_p50``, (2) high ``sigma_ctx`` KV-bandwidth dispersion inflating
     ``TPOT_90``, (3) bursty prefill chunk pauses, and (4) async HiCache H2D
     DMA contention during active decode steps. Controlling all four via a
     Band-Pass step-time filter (lower batch floor ``B_lo``, upper predicted
     decode step-time ceiling ``T_hi`` with context-complementary admission and
     anti-cliff aging, fixed-duty Strategy Z prefill pacing, and decode-time
     H2D gating) targets ``< 20%`` relative interactivity gap without new TPU
     kernels.
How: Registers opt-in ``HookType.AROUND`` wrappers when any
     ``SGLANG_TPU_SINGLEHOST_*`` flag is enabled (zero hooks registered by
     default or when ``SGLANG_TPU_SINGLEHOST_KILL_SWITCH=1``):
     - ``Scheduler._arm_prefill_decode_interval``: advances a strictly
       TP-lockstep deterministic decode/extend step counter and waiting-queue
       arrival-step table (zero wall-clock calls), arms deterministic
       analytical Strategy Z decode debt ``T_hat_pre * (1 - u) / u`` on extend
       batches, updates decode-active H2D deferral state, and emits periodic
       TP0-only Stage 0 shadow telemetry.
     - ``Scheduler._get_new_batch_prefill_raw``: enforces Stage 1 Iso-Step-Time
       Band-Pass admission (queue-adaptive ``T_eff``, continuous slack +
       context-complementary candidate scoring, anti-cliff aged admission
       bounded by ``T_hard`` and ``AGED_CADENCE_STEPS``, hard safety
       pass-through when ``chunked_req is not None`` or ``running_batch`` is
       empty) and optionally fences in-flight overlap decode forwards before
       ``ready_to_load_host_cache`` submits H2D DMAs.
     - ``Scheduler._should_defer_prefill``: enforces Stage 2 Strategy Z
       deterministic analytical duty cycle with Band-Pass ``B_lo`` refill floor
       and ``REFILL_MIN_MS`` guard.
     - ``Scheduler._process_hicache_events`` and ``UnifiedRadixCache.load_back``
       (only when ``SGLANG_TPU_SINGLEHOST_DEFER_H2D_DURING_DECODE=1``): defers
       L3 storage prefetch retries and speculative ``load_back(req=None)`` H2D
       lookahead while decode is actively stepping, without skipping lockstep
       ``check_hicache_events()`` collectives or blocking admitted batch loads.
Upstream PR or issue: none (TPU single-host interactivity Band-Pass pacing
                      hook; candidate upstream scheduler pacing seam).
Remove when: core ``Scheduler`` exposes native deterministic iso-step-time
             admission, fixed-duty prefill pacing, and decode-aware H2D gating.
"""

from __future__ import annotations

import logging
import math
import zlib
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, NamedTuple, Sequence

from sglang.srt.plugins.hook_registry import HookType
from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

# Hook targets (strictly core Scheduler / UnifiedRadixCache seams).
_TARGET_PREFILL_RAW = (
    "sglang.srt.managers.scheduler.Scheduler._get_new_batch_prefill_raw"
)
_TARGET_ARM_PDI = "sglang.srt.managers.scheduler.Scheduler._arm_prefill_decode_interval"
_TARGET_DEFER_PREFILL = "sglang.srt.managers.scheduler.Scheduler._should_defer_prefill"
_TARGET_HICACHE_EVENTS = (
    "sglang.srt.managers.scheduler.Scheduler._process_hicache_events"
)
_TARGET_LOAD_BACK = (
    "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.load_back"
)

# Calibrated TPU7x 1.58 GHz v12.14 Decode MK (62L, Muse Spark Open TP8/EP8)
# zero-KV base durations in milliseconds indexed by running decode batch size,
# before DFlash2 draft/host overhead and resident full-KV HBM bandwidth slope.
_V12_14_DECODE_BS_BASE_MS: dict[int, float] = {
    1: 3.70,
    2: 4.55,
    3: 5.80,
    4: 6.90,
    5: 8.00,
    6: 9.00,
    7: 9.75,
    8: 10.23,
    9: 10.97,
    10: 11.36,
    11: 11.89,
    12: 12.22,
    13: 12.89,
    14: 13.18,
    15: 13.53,
    16: 13.79,
    17: 14.18,
    18: 14.57,
    19: 14.96,
    20: 15.35,
    21: 15.63,
    22: 15.90,
    24: 16.48,
    26: 17.06,
    28: 17.64,
    30: 18.21,
    32: 18.53,
}
_V12_14_DECODE_SORTED_BS: tuple[int, ...] = tuple(sorted(_V12_14_DECODE_BS_BASE_MS))
_V12_14_DECODE_FALLBACK_INTERCEPT_MS = 10.38
_V12_14_DECODE_FALLBACK_SLOPE_MS_PER_REQ = 0.255
_V12_14_DECODE_DRAFT_AND_HOST_MS = 1.25
_V12_14_DECODE_DRAFT_SLOPE_MS_PER_REQ = 0.03
_V12_14_DECODE_KV_MS_PER_MTOK = 1.65

# Calibrated TPU7x 1.58 GHz SPTP Wave 1c + FP8 MoE prefill bucket model (ms).
_WAVE1C_PREFILL_BUCKETS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
_WAVE1C_PREFILL_LINEAR_MS: dict[int, float] = {
    512: 35.1,
    1024: 44.2,
    2048: 62.5,
    4096: 98.9,
    8192: 171.8,
}
# Linear extrapolation slope above the 8192-token bucket (ms per extend token).
_WAVE1C_PREFILL_EXTRAP_SLOPE_MS_PER_TOK = (171.8 - 98.9) / 4096.0
# Full-attention quadratic KV-read slope in ms per (prefix * extend) token-pair.
_WAVE1C_PREFILL_ATTN_MS_PER_PAIR = 0.85e-7
# Per-extend-chunk fixed completion/dispatch overhead in ms.
_WAVE1C_PREFILL_OVERHEAD_MS = 4.0

# Default offsets for T_mid and T_hard when unset (ms relative to T_hi).
_DEFAULT_T_MID_OFFSET_MS = 0.8
_DEFAULT_T_HARD_OFFSET_MS = 1.5
# Safe bounds on Strategy Z prefill duty ratio u so (1 - u) / u stays finite
# and decode always retains >= 15% of device time.
_STRATZ_DUTY_MIN = 0.01
_STRATZ_DUTY_MAX = 0.85
# Batch-size threshold marking the steep bs=1..4 p50-runaway region for shadow
# telemetry monitoring.
_SMALL_BS_ALERT_THRESHOLD = 4

# Scheduler / cache attribute names for deterministic state storage.
_STATE_ATTR = "_tpu_singlehost_p90_state"
_CACHE_DEFER_LOOKAHEAD_ATTR = "_tpu_singlehost_defer_speculative_h2d"


def parse_linear_decode_coeffs(raw: str) -> tuple[float, float, float] | None:
    """Parse optional CSV ``"a,b,c"`` linear decode step-time coefficients.

    Args:
        raw: Empty string (use calibrated ``v12.14`` piecewise-linear table) or
            three comma-separated finite floats ``a,b,c`` representing
            ``T_hat_dec(bs, sigma_ctx) = a + b * bs + c * (sigma_ctx / 1e6)``
            with ``a`` in ms, ``b`` in ms/request, and ``c`` in ms per 1M
            resident tokens.

    Returns:
        ``(a, b, c)`` tuple or ``None`` if ``raw`` is empty/whitespace.

    Raises:
        ValueError: If ``raw`` is non-empty and cannot be parsed into three
            finite floats.
    """
    text = (raw or "").strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise ValueError(
            "SGLANG_TPU_SINGLEHOST_DEC_LINEAR_COEFFS must be 'a,b,c' "
            f"(3 comma-separated floats), got {raw!r}"
        )
    vals = tuple(float(p) for p in parts)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(
            "SGLANG_TPU_SINGLEHOST_DEC_LINEAR_COEFFS values must be finite, "
            f"got {raw!r}"
        )
    return vals[0], vals[1], vals[2]


@dataclass(frozen=True)
class SingleHostP90Config:
    """Immutable configuration snapshot for the single-host P90 Band-Pass hook.

    All fields are pure Python scalars so every TP rank evaluates identical
    scheduling decisions without wall-clock or device reads.
    """

    shadow: bool = False
    shadow_log_every_steps: int = 200
    iso_t_hi_ms: float = 0.0
    iso_t_mid_ms: float = 0.0
    iso_t_hard_ms: float = 0.0
    iso_max_wait_steps: int = 2800
    iso_aged_cadence_steps: int = 12
    iso_queue_slope_ms: float = 0.025
    iso_slack_alpha: float = 0.15
    iso_srpt_weight: float = 0.0
    iso_srpt_ref_tokens: int = 8192
    iso_hbm_bonus: float = 0.0
    iso_cache_ratio_bonus: float = 0.0
    iso_copack_filter: bool = False
    scope_chunk_sharer: bool = False
    lookahead_iso_exact: bool = True
    defer_whole_batch: bool = True
    stratz_duty_u: float = 0.0
    stratz_min_bs: int = 6
    stratz_refill_min_ms: float = 180.0
    stratz_fast_duty_u: float = 0.0
    stratz_fast_ceil_ms: float = 0.0
    stratz_park_credit_frac: float = 0.0
    defer_h2d_during_decode: bool = False
    kill_switch: bool = False
    dec_kv_ms_per_mtok: float = 0.0
    dec_scale: float = 1.0
    dec_linear_coeffs: tuple[float, float, float] | None = None
    pre_scale: float = 1.0
    pre_attn_ms_per_pair: float = 0.0

    @classmethod
    def from_envs(cls) -> SingleHostP90Config:
        return cls(
            shadow=bool(envs.SGLANG_TPU_SINGLEHOST_P90_SHADOW.get()),
            shadow_log_every_steps=max(
                1, int(envs.SGLANG_TPU_SINGLEHOST_SHADOW_LOG_EVERY_STEPS.get())
            ),
            iso_t_hi_ms=max(0.0, float(envs.SGLANG_TPU_SINGLEHOST_ISO_T_HI_MS.get())),
            iso_t_mid_ms=max(0.0, float(envs.SGLANG_TPU_SINGLEHOST_ISO_T_MID_MS.get())),
            iso_t_hard_ms=max(
                0.0, float(envs.SGLANG_TPU_SINGLEHOST_ISO_T_HARD_MS.get())
            ),
            iso_max_wait_steps=max(
                0, int(envs.SGLANG_TPU_SINGLEHOST_ISO_MAX_WAIT_STEPS.get())
            ),
            iso_aged_cadence_steps=max(
                1, int(envs.SGLANG_TPU_SINGLEHOST_ISO_AGED_CADENCE_STEPS.get())
            ),
            iso_queue_slope_ms=max(
                0.0, float(envs.SGLANG_TPU_SINGLEHOST_ISO_QUEUE_SLOPE_MS.get())
            ),
            iso_slack_alpha=max(
                0.0, float(envs.SGLANG_TPU_SINGLEHOST_ISO_SLACK_ALPHA.get())
            ),
            iso_srpt_weight=max(
                0.0, float(envs.SGLANG_TPU_SINGLEHOST_ISO_SRPT_WEIGHT.get())
            ),
            iso_srpt_ref_tokens=max(
                1, int(envs.SGLANG_TPU_SINGLEHOST_ISO_SRPT_REF_TOKENS.get())
            ),
            iso_hbm_bonus=max(
                0.0, float(envs.SGLANG_TPU_SINGLEHOST_ISO_HBM_BONUS.get())
            ),
            iso_cache_ratio_bonus=max(
                0.0, float(envs.SGLANG_TPU_SINGLEHOST_ISO_CACHE_RATIO_BONUS.get())
            ),
            iso_copack_filter=bool(envs.SGLANG_TPU_SINGLEHOST_ISO_COPACK_FILTER.get()),
            scope_chunk_sharer=bool(
                envs.SGLANG_TPU_SINGLEHOST_SCOPE_CHUNK_SHARER.get()
            ),
            lookahead_iso_exact=bool(envs.SGLANG_TPU_HICACHE_LOOKAHEAD_ISO_EXACT.get()),
            defer_whole_batch=bool(envs.SGLANG_TPU_HICACHE_DEFER_WHOLE_BATCH.get()),
            stratz_duty_u=max(
                0.0, float(envs.SGLANG_TPU_SINGLEHOST_STRATZ_DUTY_U.get())
            ),
            stratz_min_bs=max(0, int(envs.SGLANG_TPU_SINGLEHOST_STRATZ_MIN_BS.get())),
            stratz_refill_min_ms=max(
                0.0, float(envs.SGLANG_TPU_SINGLEHOST_STRATZ_REFILL_MIN_MS.get())
            ),
            stratz_fast_duty_u=_sanitize_fast_duty_u(
                float(envs.SGLANG_TPU_SINGLEHOST_STRATZ_FAST_DUTY_U.get())
            ),
            stratz_fast_ceil_ms=_sanitize_positive_finite(
                float(envs.SGLANG_TPU_SINGLEHOST_STRATZ_FAST_CEIL_MS.get())
            ),
            stratz_park_credit_frac=_sanitize_unit_frac(
                float(envs.SGLANG_TPU_SINGLEHOST_STRATZ_PARK_CREDIT_FRAC.get())
            ),
            defer_h2d_during_decode=bool(
                envs.SGLANG_TPU_SINGLEHOST_DEFER_H2D_DURING_DECODE.get()
            ),
            kill_switch=bool(envs.SGLANG_TPU_SINGLEHOST_KILL_SWITCH.get()),
            dec_kv_ms_per_mtok=max(
                0.0, float(envs.SGLANG_TPU_SINGLEHOST_DEC_KV_MS_PER_MTOK.get())
            ),
            dec_scale=max(0.0, float(envs.SGLANG_TPU_SINGLEHOST_DEC_SCALE.get())),
            dec_linear_coeffs=parse_linear_decode_coeffs(
                envs.SGLANG_TPU_SINGLEHOST_DEC_LINEAR_COEFFS.get()
            ),
            pre_scale=max(0.0, float(envs.SGLANG_TPU_SINGLEHOST_PRE_SCALE.get())),
            pre_attn_ms_per_pair=max(
                0.0, float(envs.SGLANG_TPU_SINGLEHOST_PRE_ATTN_MS_PER_PAIR.get())
            ),
        )

    def is_active(self) -> bool:
        if self.kill_switch:
            return False
        return (
            self.shadow
            or self.iso_t_hi_ms > 0.0
            or self.stratz_duty_u > 0.0
            or self.defer_h2d_during_decode
        )

    def resolve_t_mid_ms(self) -> float:
        if self.iso_t_mid_ms > 0.0:
            return self.iso_t_mid_ms
        return max(1.0, self.iso_t_hi_ms - _DEFAULT_T_MID_OFFSET_MS)

    def resolve_t_hard_ms(self) -> float:
        if self.iso_t_hard_ms > 0.0:
            return max(self.iso_t_hi_ms, self.iso_t_hard_ms)
        return self.iso_t_hi_ms + _DEFAULT_T_HARD_OFFSET_MS

    def uses_cache_aware_scoring(self) -> bool:
        return (
            self.iso_srpt_weight > 0.0
            or self.iso_hbm_bonus > 0.0
            or self.iso_cache_ratio_bonus > 0.0
        )


def _is_kill_switched(cfg: SingleHostP90Config) -> bool:
    return cfg.kill_switch or bool(envs.SGLANG_TPU_SINGLEHOST_KILL_SWITCH.get())


def _base_decode_ms_for_bs(batch_size: int) -> float:
    if batch_size in _V12_14_DECODE_BS_BASE_MS:
        return _V12_14_DECODE_BS_BASE_MS[batch_size]
    if batch_size < _V12_14_DECODE_SORTED_BS[-1]:
        lo = max(k for k in _V12_14_DECODE_SORTED_BS if k <= batch_size)
        hi = min(k for k in _V12_14_DECODE_SORTED_BS if k >= batch_size)
        frac = (batch_size - lo) / max(1, hi - lo)
        return (
            _V12_14_DECODE_BS_BASE_MS[lo] * (1.0 - frac)
            + _V12_14_DECODE_BS_BASE_MS[hi] * frac
        )
    return (
        _V12_14_DECODE_FALLBACK_INTERCEPT_MS
        + _V12_14_DECODE_FALLBACK_SLOPE_MS_PER_REQ * batch_size
    )


def predict_decode_step_ms(
    batch_size: int,
    sigma_ctx_tokens: int,
    *,
    cfg: SingleHostP90Config | None = None,
) -> float:
    """Predict one TPU7x decode + DFlash2 verify step duration in milliseconds.

    Args:
        batch_size: Number of active decode sequences (requests).
        sigma_ctx_tokens: Summed resident sequence length across the decode
            batch, in tokens (``sum(len(origin_input_ids) + len(output_ids))``).
        cfg: Optional config carrying linear calibration overrides or scale
            factors. Defaults to the calibrated TPU7x ``v12.14`` curve.

    Returns:
        Predicted decode step duration in milliseconds (``0.0`` when
        ``batch_size <= 0``). Purely deterministic across all TP ranks.
    """
    if batch_size <= 0:
        return 0.0
    ctx_tok = max(0, int(sigma_ctx_tokens))
    dec_scale = cfg.dec_scale if cfg is not None else 1.0
    linear_coeffs = cfg.dec_linear_coeffs if cfg is not None else None
    if linear_coeffs is not None:
        a, b, c = linear_coeffs
        raw_ms = a + b * batch_size + c * (ctx_tok / 1_000_000.0)
        return max(0.0, raw_ms * dec_scale)

    kv_slope = (
        cfg.dec_kv_ms_per_mtok
        if cfg is not None and cfg.dec_kv_ms_per_mtok > 0.0
        else _V12_14_DECODE_KV_MS_PER_MTOK
    )
    base_ms = _base_decode_ms_for_bs(batch_size)
    draft_ms = (
        _V12_14_DECODE_DRAFT_AND_HOST_MS
        + max(0, batch_size - 1) * _V12_14_DECODE_DRAFT_SLOPE_MS_PER_REQ
    )
    kv_ms = kv_slope * (ctx_tok / 1_000_000.0)
    return max(0.0, (base_ms + draft_ms + kv_ms) * dec_scale)


def predict_prefill_step_ms(
    extend_tokens: int,
    sigma_pre_ctx_tokens: int = 0,
    *,
    prefix_lens: Sequence[int] | None = None,
    extend_lens: Sequence[int] | None = None,
    cfg: SingleHostP90Config | None = None,
) -> float:
    """Predict one TPU7x SPTP Wave 1c extend/prefill chunk duration in ms.

    Args:
        extend_tokens: Total new tokens extended in the chunk (tokens).
        sigma_pre_ctx_tokens: Fallback summed full context length (prefix +
            extend, in tokens) when per-request ``prefix_lens`` and
            ``extend_lens`` are not provided.
        prefix_lens: Optional per-request cached prefix lengths (tokens).
        extend_lens: Optional per-request extend chunk lengths (tokens).
        cfg: Optional config carrying scale or attention-slope overrides.

    Returns:
        Predicted extend chunk duration in milliseconds (``0.0`` when
        ``extend_tokens <= 0``). Purely deterministic across all TP ranks.
    """
    if prefix_lens is not None and extend_lens is not None and len(extend_lens) > 0:
        total_ext = sum(max(0, int(q)) for q in extend_lens)
        attn_pairs = sum(
            max(0, int(p)) * max(0, int(q)) + 0.5 * max(0, int(q)) * max(0, int(q))
            for p, q in zip(prefix_lens, extend_lens)
        )
    else:
        total_ext = max(0, int(extend_tokens))
        prefix_est = max(0, int(sigma_pre_ctx_tokens) - total_ext)
        attn_pairs = prefix_est * total_ext + 0.5 * total_ext * total_ext

    if total_ext <= 0:
        return 0.0

    lin_ms: float | None = None
    for bucket in _WAVE1C_PREFILL_BUCKETS:
        if bucket >= total_ext:
            lin_ms = _WAVE1C_PREFILL_LINEAR_MS[bucket]
            break
    if lin_ms is None:
        max_bucket = _WAVE1C_PREFILL_BUCKETS[-1]
        lin_ms = (
            _WAVE1C_PREFILL_LINEAR_MS[max_bucket]
            + (total_ext - max_bucket) * _WAVE1C_PREFILL_EXTRAP_SLOPE_MS_PER_TOK
        )

    attn_slope = (
        cfg.pre_attn_ms_per_pair
        if cfg is not None and cfg.pre_attn_ms_per_pair > 0.0
        else _WAVE1C_PREFILL_ATTN_MS_PER_PAIR
    )
    pre_scale = cfg.pre_scale if cfg is not None else 1.0
    attn_ms = attn_slope * attn_pairs
    return max(0.0, (lin_ms + attn_ms + _WAVE1C_PREFILL_OVERHEAD_MS) * pre_scale)


def _req_seq_len(req: Any) -> int:
    """Return deterministic sequence length ``len(origin_input_ids) + len(output_ids)``."""
    origin = getattr(req, "origin_input_ids", None)
    output = getattr(req, "output_ids", None)
    return (len(origin) if origin is not None else 0) + (
        len(output) if output is not None else 0
    )


def _req_key(req: Any) -> Any:
    rid = getattr(req, "rid", None)
    return rid if rid is not None else id(req)


def _is_health_check(req: Any) -> bool:
    rid = getattr(req, "rid", None)
    if not isinstance(rid, str):
        return False
    from sglang.srt.constants import is_health_check_request

    return is_health_check_request(rid)


def _batch_reqs(batch: Any) -> Sequence[Any]:
    if batch is None:
        return ()
    reqs = getattr(batch, "reqs", None)
    return reqs if reqs is not None else ()


def _batch_is_empty(batch: Any) -> bool:
    if batch is None:
        return True
    is_empty_fn = getattr(batch, "is_empty", None)
    if callable(is_empty_fn):
        return bool(is_empty_fn())
    return len(_batch_reqs(batch)) == 0


def _batch_size(batch: Any) -> int:
    if batch is None:
        return 0
    bs_fn = getattr(batch, "batch_size", None)
    if callable(bs_fn):
        return int(bs_fn())
    return len(_batch_reqs(batch))


def _is_extend_batch(scheduler: Any, batch: Any) -> bool:
    if batch is None:
        return False
    if getattr(scheduler, "require_mlp_sync", False):
        return bool(getattr(batch, "is_extend_in_batch", False))
    fm = getattr(batch, "forward_mode", None)
    is_extend_fn = getattr(fm, "is_extend", None)
    if callable(is_extend_fn):
        return bool(is_extend_fn())
    return False


def _batch_decode_stats(batch: Any) -> tuple[int, int]:
    """Return ``(user_bs, user_sigma_ctx_tokens)`` for a decode batch."""
    if batch is None:
        return 0, 0
    reqs = getattr(batch, "reqs", None)
    if reqs is None:
        return _batch_size(batch), 0
    bs = 0
    sigma = 0
    for req in reqs:
        if _is_health_check(req):
            continue
        bs += 1
        sigma += _req_seq_len(req)
    return bs, sigma


def predict_prefill_batch_ms(
    batch: Any,
    *,
    cfg: SingleHostP90Config | None = None,
) -> float:
    """Predict extend chunk duration (ms) from pure-CPU ``ScheduleBatch`` metadata.

    Never touches device tensors (reads only Python lists/ints on ``batch`` and
    its ``reqs``), so every TP rank computes the exact same duration.
    """
    if batch is None:
        return 0.0
    prefix_lens = getattr(batch, "prefix_lens", None)
    extend_lens = getattr(batch, "extend_lens", None)
    if (
        isinstance(prefix_lens, (list, tuple))
        and isinstance(extend_lens, (list, tuple))
        and len(prefix_lens) == len(extend_lens)
        and len(extend_lens) > 0
    ):
        return predict_prefill_step_ms(
            sum(int(q) for q in extend_lens),
            prefix_lens=prefix_lens,
            extend_lens=extend_lens,
            cfg=cfg,
        )

    reqs = _batch_reqs(batch)
    req_prefixes: list[int] = []
    req_extends: list[int] = []
    for req in reqs:
        q = int(
            getattr(req, "extend_input_len", 0) or getattr(req, "extend_len", 0) or 0
        )
        p = int(getattr(req, "prefix_len", 0) or 0)
        if q > 0:
            req_prefixes.append(p)
            req_extends.append(q)
    if req_extends:
        return predict_prefill_step_ms(
            sum(req_extends),
            prefix_lens=req_prefixes,
            extend_lens=req_extends,
            cfg=cfg,
        )

    extend_num_tokens = int(getattr(batch, "extend_num_tokens", 0) or 0)
    sigma_pre_ctx = sum(_req_seq_len(r) for r in reqs)
    if extend_num_tokens <= 0 and sigma_pre_ctx > 0:
        extend_num_tokens = sigma_pre_ctx
    return predict_prefill_step_ms(extend_num_tokens, sigma_pre_ctx, cfg=cfg)


class _CandidateCacheStats(NamedTuple):
    """Deterministic per-request radix prefix stats for cache-aware Iso scoring."""

    uncached_tokens: int
    is_hbm_ready: bool
    needs_host_load: bool
    hit_ratio: float


def _chunked_req_remaining_tokens(chunked_req: Any) -> int:
    """Return remaining uncached prefill tokens for ``chunked_req``."""
    full_ids = getattr(chunked_req, "full_untruncated_fill_ids", None)
    total_len = len(full_ids) if full_ids is not None else _req_seq_len(chunked_req)
    prefix_len = int(getattr(chunked_req, "prefix_len", 0) or 0)
    return max(0, total_len - prefix_len)


def _match_candidate_cache_stats(
    scheduler: Any,
    candidates: Sequence[Any],
) -> dict[int, _CandidateCacheStats]:
    """Collect TP-lockstep prefix hit stats for waiting candidates.

    Walks ``reversed(candidates)`` when querying ``tree_cache.match_prefix``
    so LRU touch order matches ``SchedulePolicy._touch_waiting_prefixes`` and
    ``PrefillChunkSharer`` identically on every TP rank.
    """
    if not candidates:
        return {}
    tree_cache = getattr(scheduler, "tree_cache", None)
    can_match = (
        tree_cache is not None
        and not getattr(tree_cache, "disable", False)
        and callable(getattr(tree_cache, "match_prefix", None))
        and callable(getattr(tree_cache, "window_reprefill_tail_tokens", None))
    )
    if can_match:
        try:
            from sglang.srt.environ import envs as core_envs

            if core_envs.SGLANG_RADIX_FORCE_MISS.get():
                can_match = False
        except Exception:
            pass

    match_params_cls = None
    req_radix_key_fn = None
    if can_match:
        from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
        from sglang.srt.mem_cache.common import _req_radix_key

        match_params_cls = MatchPrefixParams
        req_radix_key_fn = _req_radix_key

    stats: dict[int, _CandidateCacheStats] = {}
    for req in reversed(candidates):
        origin_ids = getattr(req, "origin_input_ids", None)
        output_ids = getattr(req, "output_ids", None)
        if origin_ids is not None:
            token_ids = origin_ids + output_ids if output_ids else origin_ids
            seq_len = len(token_ids)
        else:
            token_ids = None
            seq_len = _req_seq_len(req)

        if seq_len <= 0:
            stats[id(req)] = _CandidateCacheStats(0, False, False, 0.0)
            continue

        if can_match and token_ids is not None:
            compute_max = getattr(req, "_compute_max_prefix_len", None)
            max_prefix_len = compute_max(seq_len) if callable(compute_max) else None
            if max_prefix_len is not None and max_prefix_len <= 0:
                device_hit = 0
                host_hit = 0
                swa_host_hit = 0
            else:
                key = req_radix_key_fn(
                    tree_cache, req, token_ids, max_prefix_len=max_prefix_len
                )
                match = tree_cache.match_prefix(match_params_cls(key=key))
                raw_dev = getattr(match, "device_prefix_len", None)
                if raw_dev is not None:
                    device_hit = int(raw_dev or 0)
                else:
                    device_hit = len(getattr(match, "device_indices", ()) or ())
                host_hit = int(getattr(match, "host_hit_length", 0) or 0)
                window_hits = getattr(match, "window_host_hit_lengths", None) or {}
                swa_host_hit = sum(int(v) for v in window_hits.values())
        else:
            device_hit = int(getattr(req, "prefix_len", 0) or 0)
            host_hit = int(getattr(req, "host_hit_length", 0) or 0)
            swa_host_hit = 0

        total_hit = min(seq_len, max(0, device_hit) + max(0, host_hit))
        uncached = max(0, seq_len - total_hit)
        needs_host = host_hit > 0 or swa_host_hit > 0
        is_hbm_ready = device_hit > 0 and not needs_host
        hit_ratio = total_hit / seq_len
        stats[id(req)] = _CandidateCacheStats(
            uncached_tokens=uncached,
            is_hbm_ready=is_hbm_ready,
            needs_host_load=needs_host,
            hit_ratio=hit_ratio,
        )
    return stats


def score_iso_candidate(
    *,
    age_steps: int,
    max_wait_steps: int,
    t_after_ms: float,
    t_mid_ms: float,
    alpha: float,
    uncached_tokens: int = 0,
    srpt_weight: float = 0.0,
    srpt_ref_tokens: int = 8192,
    is_hbm_ready: bool = False,
    hbm_bonus: float = 0.0,
    hit_ratio: float = 0.0,
    cache_ratio_bonus: float = 0.0,
) -> float:
    """Compute continuous slack + context-complementary + cache-aware score.

    Args:
        age_steps: Deterministic decode steps this request has waited.
        max_wait_steps: Aging horizon in decode steps (``<= 0`` disables age term).
        t_after_ms: Predicted decode step time (ms) after admitting this candidate.
        t_mid_ms: Band-Pass target step time (ms).
        alpha: Penalty weight per millisecond of Band-Pass deviation.
        uncached_tokens: Remaining uncached prefill tokens (for SRPT term).
        srpt_weight: Optional weight on ``1 / (1 + uncached_tokens / srpt_ref_tokens)``.
        srpt_ref_tokens: Chunk reference width (tokens) normalizing ``uncached_tokens``.
        is_hbm_ready: True iff candidate has ``device_hit > 0`` and zero Host L2 load.
        hbm_bonus: Optional additive bonus when ``is_hbm_ready`` holds.
        hit_ratio: Matched prefix hit ratio in ``[0, 1]``.
        cache_ratio_bonus: Optional additive weight multiplied by ``hit_ratio``.

    Returns:
        Scalar priority score (higher is preferred). Uses a continuous
        asymmetric Band-Pass deviation around ``t_mid_ms`` (slope 1.0 below
        ``t_mid_ms`` to pair longer contexts with light batches; slope 2.0
        above ``t_mid_ms`` so heavy batches strongly prefer short-context
        complements) plus optional SRPT / HBM-residency / cache-ratio bonuses,
        with no cliff discontinuities as ``age_steps`` grows.
    """
    age_term = (age_steps / max_wait_steps) if max_wait_steps > 0 else 0.0
    # Continuous at t_after_ms == t_mid_ms:
    # - t_after_ms <= t_mid_ms: deviation = (t_mid_ms - t_after_ms)
    # - t_after_ms >  t_mid_ms: deviation = 2 * (t_after_ms - t_mid_ms)
    # When t_curr >= t_mid, this equals const + 2 * delta_T_hat(cand), strictly
    # matching ``age_steps / max_wait_steps - 2 * alpha * delta_T_hat(cand)``.
    band_dev_ms = abs(t_after_ms - t_mid_ms) + max(0.0, t_after_ms - t_mid_ms)
    score = age_term - alpha * band_dev_ms
    if srpt_weight > 0.0:
        ref = max(1, int(srpt_ref_tokens))
        score += srpt_weight / (1.0 + max(0, int(uncached_tokens)) / ref)
    if hbm_bonus > 0.0 and is_hbm_ready:
        score += hbm_bonus
    if cache_ratio_bonus > 0.0 and hit_ratio > 0.0:
        score += cache_ratio_bonus * min(1.0, max(0.0, hit_ratio))
    return score


class _SingleHostP90State:
    """Deterministic per-scheduler state kept identical across all TP ranks."""

    def __init__(self) -> None:
        self.decode_steps: int = 0
        self.extend_steps: int = 0
        self.total_steps: int = 0
        self.last_step_was_decode: bool = False
        self.req_first_seen_step: dict[Any, int] = {}
        self.last_aged_admit_step: int | None = None
        self.stratz_debt_ms: float = 0.0
        self.stratz_accum_ms: float = 0.0
        self.stratz_park_credit_ms: float = 0.0
        self.parked_prefill_this_step: bool = False
        self.stratz_parked_decode_ms: float = 0.0
        # Telemetry counters (monotonically incremented deterministically).
        self.iso_admit_count: int = 0
        self.iso_defer_count: int = 0
        self.iso_aged_admit_count: int = 0
        self.stratz_defer_count: int = 0
        self.stratz_refill_count: int = 0
        self.stratz_fast_clear_count: int = 0
        self.stratz_arm_count: int = 0
        self.stratz_t_pre_sum_ms: float = 0.0
        self.stratz_t_pre_le87_count: int = 0
        self.la_chunk_proj_flip_count: int = 0
        self.whole_batch_park_count: int = 0
        self.whole_batch_park_fastpath_count: int = 0
        self.stratz_park_credit_count: int = 0
        self.stratz_park_credit_sum_ms: float = 0.0
        self.h2d_storage_retry_defer_count: int = 0
        self.h2d_lookahead_defer_count: int = 0
        self.h2d_fence_sync_count: int = 0
        self.decode_small_bs_steps: int = 0
        # Rolling CRC32 over scheduling decisions (cross-rank parity check).
        self.decision_hash: int = 0

    def observe_waiting_queue(self, waiting_queue: Any) -> None:
        if waiting_queue is None:
            return
        live_keys: set[Any] = set()
        for req in waiting_queue:
            key = _req_key(req)
            live_keys.add(key)
            if key not in self.req_first_seen_step:
                self.req_first_seen_step[key] = self.decode_steps
        if len(self.req_first_seen_step) > len(live_keys):
            for stale in set(self.req_first_seen_step) - live_keys:
                self.req_first_seen_step.pop(stale, None)

    def req_age_steps(self, req: Any) -> int:
        first_seen = self.req_first_seen_step.get(_req_key(req), self.decode_steps)
        return max(0, self.decode_steps - first_seen)

    def record_decision(
        self,
        tag: str,
        *,
        defer: bool,
        rids: Sequence[str] = (),
        debt_ms: float = 0.0,
    ) -> None:
        payload = (
            f"{tag}|{self.total_steps}|{self.decode_steps}|{int(defer)}|"
            f"{','.join(rids)}|{int(round(debt_ms * 10.0))}"
        ).encode("utf-8")
        self.decision_hash = zlib.crc32(payload, self.decision_hash) & 0xFFFFFFFF

    def sync_scheduler_mirrors(self, scheduler: Any) -> None:
        scheduler._tpu_stratz_debt_ms = self.stratz_debt_ms
        scheduler._tpu_stratz_accum_ms = self.stratz_accum_ms

    def maybe_log_shadow(
        self,
        scheduler: Any,
        cfg: SingleHostP90Config,
        *,
        bs: int,
        sigma_ctx: int,
        t_hat_dec_ms: float,
    ) -> None:
        if not cfg.shadow:
            return
        if (
            self.total_steps <= 0
            or (self.total_steps % cfg.shadow_log_every_steps) != 0
        ):
            return
        if (
            getattr(scheduler, "tp_rank", 0) != 0
            or getattr(scheduler, "pp_rank", 0) != 0
        ):
            return

        waiting_q = getattr(scheduler, "waiting_queue", None)
        ages: list[int] = []
        if waiting_q is not None:
            for req in waiting_q:
                if not _is_health_check(req):
                    ages.append(self.req_age_steps(req))
        ages.sort()
        q_len = len(ages)
        if q_len > 0:
            age_p50 = ages[(q_len - 1) // 2]
            age_p90 = ages[int(0.9 * (q_len - 1))]
            age_max = ages[-1]
        else:
            age_p50 = 0
            age_p90 = 0
            age_max = 0

        bs_le4_frac = (
            self.decode_small_bs_steps / self.decode_steps
            if self.decode_steps > 0
            else 0.0
        )
        mode = "shadow"
        if cfg.iso_t_hi_ms > 0.0 and cfg.stratz_duty_u > 0.0:
            mode = "stage2_iso_stratz"
        elif cfg.iso_t_hi_ms > 0.0:
            mode = "stage1_iso"
        elif cfg.stratz_duty_u > 0.0:
            mode = "stratz"

        t_pre_mean_ms = (
            self.stratz_t_pre_sum_ms / self.stratz_arm_count
            if self.stratz_arm_count > 0
            else 0.0
        )
        logger.info(
            "singlehost_p90_pacing[%s]: step=%d dec_steps=%d ext_steps=%d "
            "bs=%d bs_le4_frac=%.3f sigma_ctx=%d t_hat_dec_ms=%.2f "
            "q_len=%d age_steps_p50=%d age_steps_p90=%d age_steps_max=%d "
            "iso_admit=%d iso_defer=%d iso_aged=%d "
            "stratz_defer=%d stratz_refill=%d stratz_debt_ms=%.1f "
            "h2d_retry_defer=%d h2d_lookahead_defer=%d h2d_fence_sync=%d "
            "decision_hash=%08x "
            "stratz_fast_clear=%d stratz_t_pre_mean=%.1f "
            "stratz_t_pre_le87=%d/%d la_chunk_flip=%d "
            "wb_park=%d(fp=%d) park_credit=%d(%.1fms)",
            mode,
            self.total_steps,
            self.decode_steps,
            self.extend_steps,
            bs,
            bs_le4_frac,
            sigma_ctx,
            t_hat_dec_ms,
            q_len,
            age_p50,
            age_p90,
            age_max,
            self.iso_admit_count,
            self.iso_defer_count,
            self.iso_aged_admit_count,
            self.stratz_defer_count,
            self.stratz_refill_count,
            self.stratz_debt_ms,
            self.h2d_storage_retry_defer_count,
            self.h2d_lookahead_defer_count,
            self.h2d_fence_sync_count,
            self.decision_hash,
            self.stratz_fast_clear_count,
            t_pre_mean_ms,
            self.stratz_t_pre_le87_count,
            self.stratz_arm_count,
            self.la_chunk_proj_flip_count,
            self.whole_batch_park_count,
            self.whole_batch_park_fastpath_count,
            self.stratz_park_credit_count,
            self.stratz_park_credit_sum_ms,
        )


def _get_state(scheduler: Any) -> _SingleHostP90State:
    state = getattr(scheduler, _STATE_ATTR, None)
    if state is None:
        state = _SingleHostP90State()
        setattr(scheduler, _STATE_ATTR, state)
        state.sync_scheduler_mirrors(scheduler)
    return state


def _set_cache_defer_speculative_h2d(
    scheduler: Any, active: bool, state: _SingleHostP90State | None = None
) -> None:
    tree_cache = getattr(scheduler, "tree_cache", None)
    if tree_cache is not None:
        try:
            setattr(tree_cache, _CACHE_DEFER_LOOKAHEAD_ATTR, bool(active))
            if state is not None:
                setattr(tree_cache, _STATE_ATTR, state)
        except Exception:
            pass


def _has_active_decode_batch(batch: Any) -> bool:
    if _batch_is_empty(batch):
        return False
    return not bool(getattr(batch, "is_prefill_only", False))


def _is_decode_h2d_defer_window(
    scheduler: Any,
    state: _SingleHostP90State,
    cfg: SingleHostP90Config,
) -> bool:
    """Return True when decode is actively stepping and this step will defer
    prefill, so L3 storage prefetch retries wait for the next prefill turn
    instead of starving when Strategy Z immediately re-arms on extend."""
    running_batch = getattr(scheduler, "running_batch", None)
    if not _has_active_decode_batch(running_batch):
        return False
    if cfg.stratz_duty_u > 0.0:
        if state.stratz_debt_ms <= 0.0:
            return False
        if state.stratz_accum_ms >= state.stratz_debt_ms:
            return False
        if cfg.stratz_min_bs > 0:
            dec_bs, _ = _batch_decode_stats(running_batch)
            if (
                dec_bs < cfg.stratz_min_bs
                and state.stratz_accum_ms >= cfg.stratz_refill_min_ms
            ):
                return False
        return True
    pdi_rem = int(getattr(scheduler, "_prefill_decode_interval_remaining", 0) or 0)
    return pdi_rem > 0


@contextmanager
def _temp_attr(obj: Any, name: str, value: Any) -> Iterator[None]:
    """Temporarily set ``obj.<name> = value`` and restore exact prior state."""
    obj_dict = getattr(obj, "__dict__", None)
    had_in_dict = isinstance(obj_dict, dict) and name in obj_dict
    prev = obj_dict[name] if had_in_dict else None
    setattr(obj, name, value)
    try:
        yield
    finally:
        if had_in_dict:
            setattr(obj, name, prev)
        else:
            try:
                delattr(obj, name)
            except AttributeError:
                pass


def _reorder_waiting_queue(waiting_q: Any, ordered: list[Any]) -> None:
    reorder_fn = getattr(waiting_q, "reorder", None)
    if callable(reorder_fn):
        reorder_fn(ordered)
    else:
        waiting_q[:] = ordered


def _call_prefill_raw(
    original_fn: Callable[..., Any],
    scheduler: Any,
    prefill_delayer_single_pass: Any,
    running_batch: Any,
    extra_args: tuple[Any, ...],
    extra_kwargs: dict[str, Any],
) -> Any:
    if extra_args:
        return original_fn(
            scheduler,
            prefill_delayer_single_pass,
            running_batch,
            *extra_args,
            **extra_kwargs,
        )
    return original_fn(
        scheduler,
        prefill_delayer_single_pass=prefill_delayer_single_pass,
        running_batch=running_batch,
        **extra_kwargs,
    )


def _select_iso_candidates(
    *,
    candidates: list[Any],
    running_bs: int,
    running_sigma_ctx: int,
    waiting_queue_len: int,
    slot_cap: int,
    state: _SingleHostP90State,
    cfg: SingleHostP90Config,
    cache_stats: dict[int, _CandidateCacheStats] | None = None,
) -> tuple[list[Any], bool]:
    """Deterministically select waiting requests to admit under Iso-Step-Time Band-Pass.

    Args:
        candidates: Candidate user waiting requests (excluding health checks).
        running_bs: Active non-health-check decode batch size (> 0).
        running_sigma_ctx: Summed resident context length of ``running_batch`` (tokens).
        waiting_queue_len: Total length of ``waiting_queue`` for queue-adaptive ``T_eff``.
        slot_cap: Maximum new requests allowed by ``max_running_requests - running_bs``.
        state: Deterministic per-scheduler state holding decode-step ages.
        cfg: Single-host P90 Band-Pass config.

    Returns:
        ``(chosen, used_aged_override)`` where ``chosen`` is the ordered list of
        selected user requests (empty means defer admission) and
        ``used_aged_override`` is True iff a single aged request bypassed
        ``T_eff`` (still bounded by ``T_hard``).
    """
    if slot_cap <= 0 or not candidates:
        return [], False

    t_hi = cfg.iso_t_hi_ms
    t_mid = cfg.resolve_t_mid_ms()
    t_hard = cfg.resolve_t_hard_ms()
    t_eff = min(t_hard, t_hi + cfg.iso_queue_slope_ms * waiting_queue_len)
    t_curr = predict_decode_step_ms(running_bs, running_sigma_ctx, cfg=cfg)

    max_wait = cfg.iso_max_wait_steps
    aged_cadence_ok = (
        state.last_aged_admit_step is None
        or (state.decode_steps - state.last_aged_admit_step)
        >= cfg.iso_aged_cadence_steps
    )

    aged_entries: list[tuple[int, int, Any, float]] = []
    if max_wait > 0:
        for idx, req in enumerate(candidates):
            age = state.req_age_steps(req)
            if age >= max_wait:
                t_after = predict_decode_step_ms(
                    running_bs + 1,
                    running_sigma_ctx + _req_seq_len(req),
                    cfg=cfg,
                )
                aged_entries.append((idx, age, req, t_after))

    # Anti-cliff aged handling:
    # Check the oldest aged request first (oldest age desc, lowest T_after asc,
    # earliest queue index asc) so smaller aged requests cannot indefinitely
    # starve an older long-context request:
    # - If the oldest aged request fits within T_eff, let normal scoring admit
    #   it without burning an over-T_eff aged override (its age_ratio >= 1.0
    #   naturally prioritizes it).
    # - Else if the oldest aged request fits within T_hard, admit strictly ONE
    #   aged request (the oldest) with used_aged_override=True.
    # - Else (oldest aged request exceeds T_hard), defer ALL admissions so
    #   running_batch drains until it fits T_hard.
    if aged_entries and aged_cadence_ok:
        aged_entries.sort(key=lambda e: (-e[1], e[3], e[0]))
        _, _, oldest_req, oldest_t_after = aged_entries[0]
        if oldest_t_after > t_eff:
            if oldest_t_after <= t_hard:
                return [oldest_req], True
            return [], False

    if t_curr >= t_eff:
        return [], False

    # Context-complementary continuous slack greedy selection within T_eff.
    remaining = list(enumerate(candidates))
    chosen: list[Any] = []
    curr_bs = running_bs
    curr_sigma = running_sigma_ctx
    while len(chosen) < slot_cap and remaining:
        best_pos = -1
        best_key: tuple[float, int] | None = None
        best_req: Any = None
        best_req_len = 0
        for pos, (orig_idx, req) in enumerate(remaining):
            req_len = _req_seq_len(req)
            t_after = predict_decode_step_ms(curr_bs + 1, curr_sigma + req_len, cfg=cfg)
            if t_after > t_eff:
                continue
            c_stat = cache_stats.get(id(req)) if cache_stats is not None else None
            score = score_iso_candidate(
                age_steps=state.req_age_steps(req),
                max_wait_steps=max_wait,
                t_after_ms=t_after,
                t_mid_ms=t_mid,
                alpha=cfg.iso_slack_alpha,
                uncached_tokens=c_stat.uncached_tokens
                if c_stat is not None
                else req_len,
                srpt_weight=cfg.iso_srpt_weight,
                srpt_ref_tokens=cfg.iso_srpt_ref_tokens,
                is_hbm_ready=c_stat.is_hbm_ready if c_stat is not None else False,
                hbm_bonus=cfg.iso_hbm_bonus,
                hit_ratio=c_stat.hit_ratio if c_stat is not None else 0.0,
                cache_ratio_bonus=cfg.iso_cache_ratio_bonus,
            )
            # Maximize score; deterministic tie-break on earlier original index.
            key = (score, -orig_idx)
            if best_key is None or key > best_key:
                best_key = key
                best_pos = pos
                best_req = req
                best_req_len = req_len
        if best_pos < 0:
            break
        chosen.append(best_req)
        curr_bs += 1
        curr_sigma += best_req_len
        remaining.pop(best_pos)

    return chosen, False


def rank_lookahead_candidates(
    scheduler: Any,
    running_batch: Any = None,
    *,
    config: SingleHostP90Config | None = None,
) -> list[Any] | None:
    """Return ``waiting_queue`` ordered by Iso's deterministic next-admission
    priority for HiCache lookahead, or ``None`` when Iso pacing is inactive.

    Uses strictly TP-lockstep scheduler state (no wall-clock calls) so every TP
    and PP rank prefetches the exact requests Iso is poised to admit next:
    current-state winners, any aged requests waiting for drain, projected
    post-drain winners after one decode completion, and remaining queue tail.
    """
    cfg = SingleHostP90Config.from_envs() if config is None else config
    if _is_kill_switched(cfg) or cfg.iso_t_hi_ms <= 0.0:
        return None
    waiting_q = getattr(scheduler, "waiting_queue", None)
    if not waiting_q:
        return None
    if running_batch is None:
        running_batch = getattr(scheduler, "running_batch", None)
    running_bs, running_sigma_ctx = _batch_decode_stats(running_batch)
    if running_bs <= 0:
        return None

    items = list(waiting_q)
    probes = [r for r in items if _is_health_check(r)]
    users = [r for r in items if not _is_health_check(r)]
    if not users:
        return None

    state = _get_state(scheduler)
    chunked_req = getattr(scheduler, "chunked_req", None)
    eff_bs = running_bs + (1 if chunked_req is not None else 0)
    eff_sigma = running_sigma_ctx + (
        _req_seq_len(chunked_req) if chunked_req is not None else 0
    )

    cache_stats = (
        _match_candidate_cache_stats(scheduler, users)
        if cfg.uses_cache_aware_scoring()
        else None
    )

    if cfg.lookahead_iso_exact:
        orig_max = getattr(scheduler, "max_running_requests", None)
        curr_total_bs = _batch_size(running_batch)
        cur_candidates = users
        if chunked_req is not None:
            if isinstance(orig_max, int) and orig_max > 0:
                cur_slot_cap = max(0, orig_max - curr_total_bs - 1)
            else:
                cur_slot_cap = len(users)
            if cache_stats:
                chunked_rem = _chunked_req_remaining_tokens(chunked_req)
                if chunked_rem > 0:
                    cur_candidates = [
                        r
                        for r in users
                        if (
                            cache_stats[id(r)].uncached_tokens < chunked_rem
                            if id(r) in cache_stats
                            else True
                        )
                    ]
        else:
            if isinstance(orig_max, int) and orig_max > 0:
                cur_slot_cap = max(0, orig_max - curr_total_bs)
            else:
                cur_slot_cap = len(users)

        if cur_slot_cap > 0 and cur_candidates:
            current_winners, _ = _select_iso_candidates(
                candidates=cur_candidates,
                running_bs=eff_bs,
                running_sigma_ctx=eff_sigma,
                waiting_queue_len=len(items),
                slot_cap=min(len(cur_candidates), cur_slot_cap, 8),
                state=state,
                cfg=cfg,
                cache_stats=cache_stats,
            )
        else:
            current_winners = []

        ordered: list[Any] = list(current_winners)
        seen_ids = {id(r) for r in ordered}

        # Rank projected post-drain winners BEFORE leftover aged requests:
        # _select_iso_candidates already handles the single-request anti-cliff
        # aged override inside both current_winners and next_winners, so
        # dumping all rejected aged requests ahead of next_winners starved
        # actual L2-hit next winners under token_budget.
        remaining = [r for r in users if id(r) not in seen_ids]
        if remaining:
            chunk_size = int(getattr(scheduler, "chunked_prefill_size", 0) or 0)
            chunked_rem = (
                _chunked_req_remaining_tokens(chunked_req)
                if chunked_req is not None
                else 0
            )
            chunked_persists = (
                chunked_req is not None and chunk_size > 0 and chunked_rem > chunk_size
            )
            if chunked_persists:
                proj_bs = max(1, eff_bs - 1)
                proj_sigma = (eff_sigma * proj_bs) // max(1, eff_bs)
                next_candidates = remaining
                if cache_stats:
                    next_rem = max(0, chunked_rem - chunk_size)
                    if next_rem > 0:
                        next_candidates = [
                            r
                            for r in remaining
                            if (
                                cache_stats[id(r)].uncached_tokens < next_rem
                                if id(r) in cache_stats
                                else True
                            )
                        ]
            else:
                proj_bs = max(1, running_bs - 1)
                proj_sigma = (running_sigma_ctx * proj_bs) // max(1, running_bs)
                next_candidates = remaining

            if isinstance(orig_max, int) and orig_max > 0:
                proj_total_bs = max(0, curr_total_bs - 1)
                proj_slot_cap = max(
                    0, orig_max - proj_total_bs - (1 if chunked_persists else 0)
                )
            else:
                proj_slot_cap = len(next_candidates)

            if proj_slot_cap > 0 and next_candidates:
                next_winners, _ = _select_iso_candidates(
                    candidates=next_candidates,
                    running_bs=proj_bs,
                    running_sigma_ctx=proj_sigma,
                    waiting_queue_len=len(items),
                    slot_cap=min(len(next_candidates), proj_slot_cap),
                    state=state,
                    cfg=cfg,
                    cache_stats=cache_stats,
                )
            else:
                next_winners = []
            for req in next_winners:
                if id(req) not in seen_ids:
                    ordered.append(req)
                    seen_ids.add(id(req))

        max_wait = cfg.iso_max_wait_steps
        if max_wait > 0:
            aged_rest = [
                (idx, state.req_age_steps(r), _req_seq_len(r), r)
                for idx, r in enumerate(users)
                if id(r) not in seen_ids and state.req_age_steps(r) >= max_wait
            ]
            if aged_rest:
                aged_rest.sort(key=lambda e: (-e[1], e[2], e[0]))
                for _, _, _, req in aged_rest:
                    ordered.append(req)
                    seen_ids.add(id(req))

        for req in users:
            if id(req) not in seen_ids:
                ordered.append(req)
                seen_ids.add(id(req))
        ordered.extend(probes)
        return ordered

    current_winners, _ = _select_iso_candidates(
        candidates=users,
        running_bs=eff_bs,
        running_sigma_ctx=eff_sigma,
        waiting_queue_len=len(items),
        slot_cap=min(len(users), 8),
        state=state,
        cfg=cfg,
        cache_stats=cache_stats,
    )
    ordered: list[Any] = list(current_winners)
    seen_ids = {id(r) for r in ordered}

    max_wait = cfg.iso_max_wait_steps
    if max_wait > 0:
        aged_rest = [
            (idx, state.req_age_steps(r), _req_seq_len(r), r)
            for idx, r in enumerate(users)
            if id(r) not in seen_ids and state.req_age_steps(r) >= max_wait
        ]
        if aged_rest:
            aged_rest.sort(key=lambda e: (-e[1], e[2], e[0]))
            for _, _, _, req in aged_rest:
                ordered.append(req)
                seen_ids.add(id(req))

    remaining = [r for r in users if id(r) not in seen_ids]
    if remaining:
        proj_bs = max(1, running_bs - 1)
        proj_sigma = (running_sigma_ctx * proj_bs) // max(1, running_bs)
        next_winners, _ = _select_iso_candidates(
            candidates=remaining,
            running_bs=proj_bs,
            running_sigma_ctx=proj_sigma,
            waiting_queue_len=len(items),
            slot_cap=min(len(remaining), 4),
            state=state,
            cfg=cfg,
            cache_stats=cache_stats,
        )
        # Passive shadow check (no ordering change, isolated from default-off
        # baseline): count how often dropping chunked_req from post-drain
        # projection flips the top lookahead pick.
        if (
            cfg.stratz_fast_duty_u > 0.0
            and chunked_req is not None
            and not current_winners
        ):
            cp_bs = max(1, eff_bs - 1)
            cp_sigma = (eff_sigma * cp_bs) // max(1, eff_bs)
            cp_winners, _ = _select_iso_candidates(
                candidates=remaining,
                running_bs=cp_bs,
                running_sigma_ctx=cp_sigma,
                waiting_queue_len=len(items),
                slot_cap=1,
                state=state,
                cfg=cfg,
                cache_stats=cache_stats,
            )
            if cp_winners[:1] != next_winners[:1]:
                state.la_chunk_proj_flip_count += 1
        for req in next_winners:
            if id(req) not in seen_ids:
                ordered.append(req)
                seen_ids.add(id(req))

    for req in users:
        if id(req) not in seen_ids:
            ordered.append(req)
            seen_ids.add(id(req))
    ordered.extend(probes)
    return ordered


def _enter_h2d_decode_fence(
    stack: ExitStack,
    scheduler: Any,
    state: _SingleHostP90State,
    *,
    running_bs: int,
    cfg: SingleHostP90Config,
) -> None:
    """When transitioning from an overlap decode step into a warm L2-host
    prefill batch, drain any in-flight decode forward before submitting H2D
    DMAs so Host->HBM copies never contend with active decode HBM bandwidth."""
    if (
        not cfg.defer_h2d_during_decode
        or running_bs <= 0
        or not state.last_step_was_decode
    ):
        return
    tree_cache = getattr(scheduler, "tree_cache", None)
    if tree_cache is None or not hasattr(tree_cache, "ready_to_load_host_cache"):
        return
    orig_ready = tree_cache.ready_to_load_host_cache

    def _fenced_ready_to_load_host_cache(*args: Any, **kwargs: Any) -> Any:
        controller = getattr(tree_cache, "cache_controller", None)
        load_queue = getattr(controller, "load_queue", None)
        if load_queue:
            fence = getattr(scheduler, "kv_free_fence", None)
            if fence is None:
                fence = getattr(controller, "kv_free_fence", None)
            wait_fn = getattr(fence, "wait_for_in_flight", None)
            if callable(wait_fn):
                wait_fn()
                state.h2d_fence_sync_count += 1
        return orig_ready(*args, **kwargs)

    stack.enter_context(
        _temp_attr(
            tree_cache, "ready_to_load_host_cache", _fenced_ready_to_load_host_cache
        )
    )


def make_iso_prefill_pacer(
    config: SingleHostP90Config | None = None,
) -> Callable[..., Any]:
    """Build an AROUND hook on ``Scheduler._get_new_batch_prefill_raw`` for
    Stage 1 Iso-Step-Time Band-Pass admission, Stage 0 shadow observation, and
    overlap decode H2D fencing."""
    cfg = SingleHostP90Config.from_envs() if config is None else config

    def _pace_prefill_raw(
        original_fn: Callable[..., Any],
        self: Any,
        prefill_delayer_single_pass: Any = None,
        running_batch: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if _is_kill_switched(cfg):
            _set_cache_defer_speculative_h2d(self, False)
            return _call_prefill_raw(
                original_fn,
                self,
                prefill_delayer_single_pass,
                running_batch,
                args,
                kwargs,
            )

        self._tpu_singlehost_p90_cfg = cfg
        state = _get_state(self)
        state.parked_prefill_this_step = False
        waiting_q = getattr(self, "waiting_queue", None)
        state.observe_waiting_queue(waiting_q)

        active_decode = _has_active_decode_batch(running_batch)
        if cfg.defer_h2d_during_decode:
            _set_cache_defer_speculative_h2d(self, active_decode, state=state)

        running_bs, running_sigma_ctx = _batch_decode_stats(running_batch)

        # Stage 0 pure shadow or Iso disabled: zero scheduling modification.
        if cfg.iso_t_hi_ms <= 0.0:
            with ExitStack() as stack:
                _enter_h2d_decode_fence(
                    stack, self, state, running_bs=running_bs, cfg=cfg
                )
                return _call_prefill_raw(
                    original_fn,
                    self,
                    prefill_delayer_single_pass,
                    running_batch,
                    args,
                    kwargs,
                )

        # Hard safety pass-through invariants:
        # 1. Never gate an empty running batch (prevent idle/oversize deadlock).
        # 2. Never defer or block an in-flight chunked request (it already owns
        #    its req_to_token row across chunks); when waiting requests exist,
        #    continue chunked_req unconditionally while bounding extra
        #    PrefillChunkSharer co-packing against the post-chunk Iso ceiling.
        # 3. Pass through when waiting_queue is empty or holds only health probes.
        if running_bs <= 0:
            if hasattr(self, "_tpu_whole_batch_park_state"):
                self._tpu_whole_batch_park_state = None
            if hasattr(self, "_tpu_whole_batch_first_park_step"):
                self._tpu_whole_batch_first_park_step = None
            with ExitStack() as stack:
                _enter_h2d_decode_fence(
                    stack, self, state, running_bs=running_bs, cfg=cfg
                )
                return _call_prefill_raw(
                    original_fn,
                    self,
                    prefill_delayer_single_pass,
                    running_batch,
                    args,
                    kwargs,
                )

        stratz_min_bs = cfg.stratz_min_bs if cfg.stratz_duty_u > 0.0 else 0
        if cfg.defer_whole_batch and not cfg.iso_copack_filter:
            from sglang_tpu.hooks.hicache_lookahead_load_back import (
                check_whole_batch_park_fastpath,
            )

            if check_whole_batch_park_fastpath(
                self,
                running_batch,
                running_bs=running_bs,
                min_bs_floor=stratz_min_bs,
            ):
                state.parked_prefill_this_step = True
                state.whole_batch_park_fastpath_count += 1
                state.record_decision(
                    "whole_batch_park_fp",
                    defer=True,
                    debt_ms=state.stratz_debt_ms,
                )
                return None, running_batch

        chunked_req = getattr(self, "chunked_req", None)
        if chunked_req is not None:
            if waiting_q is None or len(waiting_q) == 0:
                with ExitStack() as stack:
                    _enter_h2d_decode_fence(
                        stack, self, state, running_bs=running_bs, cfg=cfg
                    )
                    return _call_prefill_raw(
                        original_fn,
                        self,
                        prefill_delayer_single_pass,
                        running_batch,
                        args,
                        kwargs,
                    )

            items = list(waiting_q)
            probes = [r for r in items if _is_health_check(r)]
            users = [r for r in items if not _is_health_check(r)]
            if not users:
                with ExitStack() as stack:
                    _enter_h2d_decode_fence(
                        stack, self, state, running_bs=running_bs, cfg=cfg
                    )
                    return _call_prefill_raw(
                        original_fn,
                        self,
                        prefill_delayer_single_pass,
                        running_batch,
                        args,
                        kwargs,
                    )

            policy = getattr(self, "policy", None)
            if policy is not None and getattr(policy, "_bounded_active", False):
                cand_source = list(policy.admission_candidates(waiting_q))
                candidates = [r for r in cand_source if not _is_health_check(r)]
            else:
                candidates = users

            orig_max = getattr(self, "max_running_requests", None)
            curr_total_bs = _batch_size(running_batch)
            if isinstance(orig_max, int) and orig_max > 0:
                # Reserve 1 slot for chunked_req itself so extra co-packing
                # counts only additional waiting requests.
                co_slot_cap = max(0, orig_max - curr_total_bs - 1)
            else:
                co_slot_cap = len(candidates)

            eff_running_bs = running_bs + 1
            eff_running_sigma = running_sigma_ctx + _req_seq_len(chunked_req)
            cache_stats = (
                _match_candidate_cache_stats(self, candidates)
                if cfg.uses_cache_aware_scoring()
                else None
            )
            copack_candidates = candidates
            if cache_stats:
                chunked_rem = _chunked_req_remaining_tokens(chunked_req)
                if chunked_rem > 0:
                    copack_candidates = [
                        r
                        for r in candidates
                        if (
                            cache_stats[id(r)].uncached_tokens < chunked_rem
                            if id(r) in cache_stats
                            else True
                        )
                    ]
            if co_slot_cap > 0 and copack_candidates:
                chosen, used_aged_override = _select_iso_candidates(
                    candidates=copack_candidates,
                    running_bs=eff_running_bs,
                    running_sigma_ctx=eff_running_sigma,
                    waiting_queue_len=len(items),
                    slot_cap=co_slot_cap,
                    state=state,
                    cfg=cfg,
                    cache_stats=cache_stats,
                )
            else:
                chosen, used_aged_override = [], False

            # Zero-reordering whole-batch park-and-decode: if any Iso-selected
            # co-packer needs an L2 host load or overlaps an in-flight H2D ack,
            # launch merged async load_back(req=None) and park the entire pass
            # (leaving chunked_req and waiting_queue order untouched) so TPU
            # decode continues overlapping H2D instead of stalling synchronously.
            if (
                cfg.defer_whole_batch
                and not cfg.iso_copack_filter
                and chosen
                and not probes
            ):
                from sglang_tpu.hooks.hicache_lookahead_load_back import (
                    maybe_park_batch_for_host_load,
                )

                if maybe_park_batch_for_host_load(
                    self,
                    chosen,
                    running_batch=running_batch,
                    running_bs=running_bs,
                    chunked_req=chunked_req,
                    cache_stats=cache_stats,
                    min_bs_floor=stratz_min_bs,
                ):
                    state.parked_prefill_this_step = True
                    state.whole_batch_park_count += 1
                    state.record_decision(
                        "whole_batch_park_chunk",
                        defer=True,
                        rids=[str(getattr(r, "rid", "")) for r in chosen],
                        debt_ms=state.stratz_debt_ms,
                    )
                    return None, running_batch

            # Optional opt-in co-pack filter: split unready L2-host co-packers
            # out before PrefillChunkSharer computes continuing_chunk_limit.
            # Off by default to preserve v4 co-packing unchanged.
            ready_chosen = chosen
            deferred_l2: list[Any] = []
            if cfg.iso_copack_filter and chosen:
                from sglang_tpu.hooks.hicache_lookahead_load_back import (
                    filter_ready_copack_candidates,
                )

                ready_chosen, deferred_l2 = filter_ready_copack_candidates(
                    self, chosen, running_bs=running_bs
                )
                # Backfill any slots freed by L2-host splits with ready short
                # candidates so warm HBM-resident continuations still co-pack
                # alongside chunked_req without blocking on H2D.
                if (
                    deferred_l2
                    and not used_aged_override
                    and len(ready_chosen) < co_slot_cap
                ):
                    picked_ids = {id(r) for r in chosen}
                    backfill_pool = [
                        r
                        for r in copack_candidates
                        if id(r) not in picked_ids
                        and not (
                            cache_stats is not None
                            and id(r) in cache_stats
                            and cache_stats[id(r)].needs_host_load
                        )
                    ]
                    if backfill_pool:
                        bf_bs = eff_running_bs + len(ready_chosen)
                        bf_sigma = eff_running_sigma + sum(
                            _req_seq_len(r) for r in ready_chosen
                        )
                        extra_chosen, _ = _select_iso_candidates(
                            candidates=backfill_pool,
                            running_bs=bf_bs,
                            running_sigma_ctx=bf_sigma,
                            waiting_queue_len=len(items),
                            slot_cap=co_slot_cap - len(ready_chosen),
                            state=state,
                            cfg=cfg,
                            cache_stats=cache_stats,
                        )
                        if extra_chosen:
                            extra_ready, extra_def = filter_ready_copack_candidates(
                                self, extra_chosen, running_bs=running_bs
                            )
                            ready_chosen = ready_chosen + extra_ready
                            if extra_def:
                                deferred_l2 = deferred_l2 + extra_def
            self._tpu_lookahead_priority_reqs = tuple(deferred_l2)

            # Cap PrefillAdder.prefill_max_requests (1 for chunked_req itself +
            # approved ready probes/co-packed users) without lowering
            # max_running_requests so add_chunked_req always succeeds.
            co_pack_cap = 1 + len(probes) + len(ready_chosen)
            ready_ids = {id(r) for r in ready_chosen}
            deferred_ids = {id(r) for r in deferred_l2}
            probe_ids = {id(r) for r in probes}
            if probes or ready_chosen or deferred_l2:
                reordered = (
                    probes
                    + ready_chosen
                    + deferred_l2
                    + [
                        r
                        for r in users
                        if id(r) not in ready_ids
                        and id(r) not in deferred_ids
                        and id(r) not in probe_ids
                    ]
                )
                _reorder_waiting_queue(waiting_q, reordered)

            with ExitStack() as stack:
                if (
                    (probes or ready_chosen)
                    and policy is not None
                    and hasattr(policy, "calc_priority")
                ):
                    orig_calc_priority = policy.calc_priority

                    def _pinned_chunk_calc_priority(
                        waiting: Any, *p_args: Any, **p_kwargs: Any
                    ) -> list[Any]:
                        base_ordered = orig_calc_priority(waiting, *p_args, **p_kwargs)
                        live_ids = {id(r) for r in base_ordered}
                        head_probes = [r for r in probes if id(r) in live_ids]
                        head_chosen = [r for r in ready_chosen if id(r) in live_ids]
                        tail = [
                            r
                            for r in base_ordered
                            if id(r) not in ready_ids and id(r) not in probe_ids
                        ]
                        return head_probes + head_chosen + tail

                    stack.enter_context(
                        _temp_attr(policy, "calc_priority", _pinned_chunk_calc_priority)
                    )

                # Scope PrefillChunkSharer to the Iso-approved ready co-packers
                # so it neither shrinks chunked_req for unready/tail requests
                # nor drops reverse-queue-order LRU touches on skipped waiting
                # requests (deferred_l2 + tail), which would otherwise evict
                # warm HBM lookahead and Host-KV prefixes.
                if (
                    (cfg.iso_copack_filter or cfg.scope_chunk_sharer)
                    and policy is not None
                    and hasattr(policy, "continuing_chunk_limit")
                ):
                    from sglang.srt.mem_cache import common as _mem_cache_common

                    orig_chunk_limit = policy.continuing_chunk_limit
                    allowed_copack = probes + ready_chosen
                    allowed_ids = {id(r) for r in allowed_copack}
                    tree_cache = getattr(self, "tree_cache", None)

                    def _scoped_continuing_chunk_limit(
                        c_req: Any,
                        _waiting: Any,
                        budget: int,
                        page_size: int,
                        *c_args: Any,
                        **c_kwargs: Any,
                    ) -> Any:
                        if (
                            tree_cache is not None
                            and not getattr(tree_cache, "disable", False)
                            and hasattr(tree_cache, "touch_prefix")
                        ):
                            waiting_list = list(_waiting)
                            prefix_matched_fn = getattr(
                                policy, "waiting_queue_prefix_matched", None
                            )
                            already_matched = (
                                bool(prefix_matched_fn(waiting_list))
                                if callable(prefix_matched_fn)
                                else False
                            )
                            if not already_matched:
                                sharer = getattr(policy, "_chunk_sharer", None)
                                scan_limit = getattr(sharer, "_scan_limit", None)
                                scan_cands = (
                                    waiting_list[:scan_limit]
                                    if scan_limit is not None
                                    else waiting_list
                                )
                                for r in reversed(scan_cands):
                                    if id(r) in allowed_ids:
                                        continue
                                    _mem_cache_common.touch_waiting_prefix(
                                        r, tree_cache
                                    )
                        if not allowed_copack:
                            return None
                        return orig_chunk_limit(
                            c_req,
                            allowed_copack,
                            budget,
                            page_size,
                            *c_args,
                            **c_kwargs,
                        )

                    stack.enter_context(
                        _temp_attr(
                            policy,
                            "continuing_chunk_limit",
                            _scoped_continuing_chunk_limit,
                        )
                    )

                sched_ext = getattr(self, "scheduler_extension", None)
                if sched_ext is not None and hasattr(
                    sched_ext, "prefill_adder_options"
                ):
                    orig_adder_options = sched_ext.prefill_adder_options

                    def _capped_chunk_adder_options(
                        *o_args: Any, **o_kwargs: Any
                    ) -> Any:
                        base_cls, adder_kwargs = orig_adder_options(*o_args, **o_kwargs)

                        def _capped_chunk_adder_factory(
                            *a_args: Any,
                            prefill_max_requests: int | None = None,
                            **a_kwargs: Any,
                        ) -> Any:
                            eff_cap = (
                                co_pack_cap
                                if prefill_max_requests is None
                                else min(int(prefill_max_requests), co_pack_cap)
                            )
                            return base_cls(
                                *a_args, prefill_max_requests=eff_cap, **a_kwargs
                            )

                        return _capped_chunk_adder_factory, adder_kwargs

                    stack.enter_context(
                        _temp_attr(
                            sched_ext,
                            "prefill_adder_options",
                            _capped_chunk_adder_options,
                        )
                    )

                _enter_h2d_decode_fence(
                    stack, self, state, running_bs=running_bs, cfg=cfg
                )
                ret, out_running = _call_prefill_raw(
                    original_fn,
                    self,
                    prefill_delayer_single_pass,
                    running_batch,
                    args,
                    kwargs,
                )

            if ret is not None:
                self._tpu_whole_batch_first_park_step = None
            extra_admitted = [r for r in _batch_reqs(ret) if r is not chunked_req]
            if extra_admitted:
                state.iso_admit_count += len(extra_admitted)
                if used_aged_override and ready_chosen:
                    aged_req = ready_chosen[0]
                    still_waiting = waiting_q is not None and any(
                        r is aged_req for r in waiting_q
                    )
                    if any(r is aged_req for r in extra_admitted) or not still_waiting:
                        state.last_aged_admit_step = state.decode_steps
                        state.iso_aged_admit_count += 1
                state.record_decision(
                    "iso_chunk_copack",
                    defer=False,
                    rids=[str(getattr(r, "rid", "")) for r in extra_admitted],
                    debt_ms=state.stratz_debt_ms,
                )
            elif not ready_chosen and not probes:
                state.iso_defer_count += 1
                state.record_decision(
                    "iso_chunk_cap",
                    defer=True,
                    debt_ms=state.stratz_debt_ms,
                )
            return ret, out_running

        self._tpu_lookahead_priority_reqs = ()

        if waiting_q is None or len(waiting_q) == 0:
            return _call_prefill_raw(
                original_fn,
                self,
                prefill_delayer_single_pass,
                running_batch,
                args,
                kwargs,
            )

        if (
            getattr(running_batch, "batch_is_full", False)
            and not getattr(self, "enable_priority_preemption", False)
            and not getattr(self, "is_hybrid_swa", False)
        ):
            return _call_prefill_raw(
                original_fn,
                self,
                prefill_delayer_single_pass,
                running_batch,
                args,
                kwargs,
            )

        items = list(waiting_q)
        probes = [r for r in items if _is_health_check(r)]
        users = [r for r in items if not _is_health_check(r)]
        if not users:
            return _call_prefill_raw(
                original_fn,
                self,
                prefill_delayer_single_pass,
                running_batch,
                args,
                kwargs,
            )

        policy = getattr(self, "policy", None)
        if policy is not None and getattr(policy, "_bounded_active", False):
            cand_source = list(policy.admission_candidates(waiting_q))
            candidates = [r for r in cand_source if not _is_health_check(r)]
        else:
            candidates = users

        orig_max = getattr(self, "max_running_requests", None)
        if isinstance(orig_max, int) and orig_max > 0:
            slot_cap = max(0, orig_max - _batch_size(running_batch))
        else:
            slot_cap = len(candidates)

        if slot_cap <= 0:
            if getattr(self, "enable_priority_preemption", False):
                return _call_prefill_raw(
                    original_fn,
                    self,
                    prefill_delayer_single_pass,
                    running_batch,
                    args,
                    kwargs,
                )
            state.iso_defer_count += 1
            state.record_decision("iso", defer=True, debt_ms=state.stratz_debt_ms)
            return None, running_batch

        cache_stats = (
            _match_candidate_cache_stats(self, candidates)
            if cfg.uses_cache_aware_scoring()
            else None
        )
        chosen, used_aged_override = _select_iso_candidates(
            candidates=candidates,
            running_bs=running_bs,
            running_sigma_ctx=running_sigma_ctx,
            waiting_queue_len=len(items),
            slot_cap=slot_cap,
            state=state,
            cfg=cfg,
            cache_stats=cache_stats,
        )

        if not chosen and not probes:
            state.iso_defer_count += 1
            state.record_decision("iso", defer=True, debt_ms=state.stratz_debt_ms)
            return None, running_batch

        if (
            cfg.defer_whole_batch
            and not cfg.iso_copack_filter
            and chosen
            and not probes
        ):
            from sglang_tpu.hooks.hicache_lookahead_load_back import (
                maybe_park_batch_for_host_load,
            )

            if maybe_park_batch_for_host_load(
                self,
                chosen,
                running_batch=running_batch,
                running_bs=running_bs,
                chunked_req=None,
                cache_stats=cache_stats,
                min_bs_floor=stratz_min_bs,
            ):
                state.parked_prefill_this_step = True
                state.whole_batch_park_count += 1
                state.record_decision(
                    "whole_batch_park",
                    defer=True,
                    rids=[str(getattr(r, "rid", "")) for r in chosen],
                    debt_ms=state.stratz_debt_ms,
                )
                return None, running_batch

        chosen_ids = {id(r) for r in chosen}
        probe_ids = {id(r) for r in probes}
        reordered = (
            probes
            + chosen
            + [r for r in users if id(r) not in chosen_ids and id(r) not in probe_ids]
        )
        _reorder_waiting_queue(waiting_q, reordered)

        admit_cap = len(probes) + len(chosen)
        curr_total_bs = _batch_size(running_batch)

        with ExitStack() as stack:
            if isinstance(orig_max, int) and orig_max > 0:
                stack.enter_context(
                    _temp_attr(
                        self,
                        "max_running_requests",
                        min(orig_max, curr_total_bs + admit_cap),
                    )
                )

            # Pin chosen order past SchedulePolicy.calc_priority (e.g. LPM /
            # shortest-prefill-first) while letting calc_priority run its own
            # prefix-matching side effects first.
            if policy is not None and hasattr(policy, "calc_priority"):
                orig_calc_priority = policy.calc_priority

                def _pinned_calc_priority(
                    waiting: Any, *p_args: Any, **p_kwargs: Any
                ) -> list[Any]:
                    base_ordered = orig_calc_priority(waiting, *p_args, **p_kwargs)
                    live_ids = {id(r) for r in base_ordered}
                    head_probes = [r for r in probes if id(r) in live_ids]
                    head_chosen = [r for r in chosen if id(r) in live_ids]
                    tail = [
                        r
                        for r in base_ordered
                        if id(r) not in chosen_ids and id(r) not in probe_ids
                    ]
                    return head_probes + head_chosen + tail

                stack.enter_context(
                    _temp_attr(policy, "calc_priority", _pinned_calc_priority)
                )

            # Cap PrefillAdder.prefill_max_requests cleanly without poisoning
            # running_batch.batch_is_full (PrefillAdder returns OTHER, not NO_TOKEN).
            sched_ext = getattr(self, "scheduler_extension", None)
            if sched_ext is not None and hasattr(sched_ext, "prefill_adder_options"):
                orig_adder_options = sched_ext.prefill_adder_options

                def _capped_adder_options(*o_args: Any, **o_kwargs: Any) -> Any:
                    base_cls, adder_kwargs = orig_adder_options(*o_args, **o_kwargs)

                    def _capped_adder_factory(
                        *a_args: Any,
                        prefill_max_requests: int | None = None,
                        **a_kwargs: Any,
                    ) -> Any:
                        eff_cap = (
                            admit_cap
                            if prefill_max_requests is None
                            else min(int(prefill_max_requests), admit_cap)
                        )
                        return base_cls(
                            *a_args, prefill_max_requests=eff_cap, **a_kwargs
                        )

                    return _capped_adder_factory, adder_kwargs

                stack.enter_context(
                    _temp_attr(
                        sched_ext, "prefill_adder_options", _capped_adder_options
                    )
                )

            _enter_h2d_decode_fence(stack, self, state, running_bs=running_bs, cfg=cfg)

            ret, out_running = _call_prefill_raw(
                original_fn,
                self,
                prefill_delayer_single_pass,
                running_batch,
                args,
                kwargs,
            )

        # Record admission outcome deterministically.
        admitted_reqs = _batch_reqs(ret)
        admitted_rids = [str(getattr(r, "rid", "")) for r in admitted_reqs]
        if ret is not None and len(admitted_reqs) > 0:
            self._tpu_whole_batch_first_park_step = None
            state.iso_admit_count += len(admitted_reqs)
            if used_aged_override:
                aged_req = chosen[0]
                still_waiting = waiting_q is not None and any(
                    r is aged_req for r in waiting_q
                )
                if any(r is aged_req for r in admitted_reqs) or not still_waiting:
                    state.last_aged_admit_step = state.decode_steps
                    state.iso_aged_admit_count += 1
            state.record_decision(
                "iso",
                defer=False,
                rids=admitted_rids,
                debt_ms=state.stratz_debt_ms,
            )
        else:
            state.iso_defer_count += 1
            state.record_decision("iso", defer=True, debt_ms=state.stratz_debt_ms)

        return ret, out_running

    _pace_prefill_raw.__name__ = "singlehost_p90_pace_prefill_raw"
    return _pace_prefill_raw


def make_stratz_arm_hook(
    config: SingleHostP90Config | None = None,
) -> Callable[..., Any]:
    """Build an AROUND hook on ``Scheduler._arm_prefill_decode_interval`` that
    maintains deterministic step/age counters, arms Strategy Z prefill debt,
    updates H2D decode-active state, and emits Stage 0 shadow telemetry."""
    cfg = SingleHostP90Config.from_envs() if config is None else config

    def _arm_pdi(
        original_fn: Callable[..., Any],
        self: Any,
        batch: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if _is_kill_switched(cfg):
            _set_cache_defer_speculative_h2d(self, False)
            return original_fn(self, batch, *args, **kwargs)

        self._tpu_singlehost_p90_cfg = cfg
        state = _get_state(self)
        was_parked = state.parked_prefill_this_step
        state.parked_prefill_this_step = False
        # Observe waiting_queue BEFORE advancing decode_steps so newly arrived
        # requests stamp their arrival at the current deterministic step.
        state.observe_waiting_queue(getattr(self, "waiting_queue", None))

        is_extend = _is_extend_batch(self, batch)
        if batch is not None:
            state.total_steps += 1
            if is_extend:
                self._tpu_whole_batch_first_park_step = None
                state.extend_steps += 1
                state.last_step_was_decode = False
                if cfg.stratz_duty_u > 0.0:
                    u = max(_STRATZ_DUTY_MIN, min(_STRATZ_DUTY_MAX, cfg.stratz_duty_u))
                    t_pre_ms = predict_prefill_batch_ms(batch, cfg=cfg)
                    if t_pre_ms > 0.0:
                        state.stratz_arm_count += 1
                        state.stratz_t_pre_sum_ms += t_pre_ms
                        if t_pre_ms <= 87.5:
                            state.stratz_t_pre_le87_count += 1
                        state.stratz_debt_ms = t_pre_ms * (1.0 - u) / u
                        park_credit_ms = 0.0
                        if (
                            cfg.stratz_park_credit_frac > 0.0
                            and state.stratz_parked_decode_ms > 0.0
                        ):
                            max_credit = max(
                                0.0, state.stratz_debt_ms - cfg.stratz_refill_min_ms
                            )
                            park_credit_ms = min(
                                state.stratz_parked_decode_ms
                                * cfg.stratz_park_credit_frac,
                                max_credit,
                            )
                            if park_credit_ms > 0.0:
                                state.stratz_park_credit_count += 1
                                state.stratz_park_credit_sum_ms += park_credit_ms
                        state.stratz_park_credit_ms = park_credit_ms
                        state.stratz_accum_ms = 0.0
                        state.stratz_parked_decode_ms = 0.0
                        state.sync_scheduler_mirrors(self)
                        state.record_decision(
                            "arm",
                            defer=False,
                            rids=[
                                str(getattr(r, "rid", "")) for r in _batch_reqs(batch)
                            ],
                            debt_ms=state.stratz_debt_ms,
                        )
                    else:
                        state.stratz_park_credit_ms = 0.0
                        state.stratz_parked_decode_ms = 0.0
                else:
                    state.stratz_park_credit_ms = 0.0
                    state.stratz_parked_decode_ms = 0.0
            else:
                state.decode_steps += 1
                state.last_step_was_decode = True
                dec_bs, dec_sigma = _batch_decode_stats(batch)
                if 0 < dec_bs <= _SMALL_BS_ALERT_THRESHOLD:
                    state.decode_small_bs_steps += 1
                t_hat_dec_ms = predict_decode_step_ms(dec_bs, dec_sigma, cfg=cfg)
                # Only bank parked decode time when previous debt is already
                # cleared (fast-clear steps already credited stratz_accum_ms).
                if (
                    was_parked
                    and state.stratz_debt_ms <= 0.0
                    and cfg.stratz_park_credit_frac > 0.0
                    and t_hat_dec_ms > 0.0
                ):
                    state.stratz_parked_decode_ms += t_hat_dec_ms
                state.maybe_log_shadow(
                    self,
                    cfg,
                    bs=dec_bs,
                    sigma_ctx=dec_sigma,
                    t_hat_dec_ms=t_hat_dec_ms,
                )
        else:
            state.last_step_was_decode = False
            state.stratz_parked_decode_ms = 0.0

        if cfg.defer_h2d_during_decode:
            decode_active = (
                batch is not None and not is_extend
            ) or _has_active_decode_batch(getattr(self, "running_batch", None))
            _set_cache_defer_speculative_h2d(self, decode_active, state=state)

        return original_fn(self, batch, *args, **kwargs)

    _arm_pdi.__name__ = "singlehost_p90_arm_pdi"
    return _arm_pdi


def _sanitize_fast_duty_u(raw: float) -> float:
    """Return finite fast duty ratio strictly inside (0, 1), or 0.0 when off/invalid."""
    if not math.isfinite(raw) or raw <= 0.0 or raw >= 1.0:
        return 0.0
    return raw


def _sanitize_positive_finite(raw: float) -> float:
    """Return positive finite float in ms, or 0.0 when off/invalid."""
    if not math.isfinite(raw) or raw <= 0.0:
        return 0.0
    return raw


def _sanitize_unit_frac(raw: float) -> float:
    """Return finite fraction clamped to [0.0, 1.0], or 0.0 when invalid."""
    if not math.isfinite(raw) or raw <= 0.0:
        return 0.0
    return min(1.0, raw)


def _effective_threshold_with_park_credit(
    threshold_ms: float, park_credit_ms: float, refill_min_ms: float
) -> float:
    """Apply optional parked-decode credit to any Strategy Z threshold while
    preserving ``min(threshold_ms, refill_min_ms)`` of post-arm decode time."""
    if park_credit_ms <= 0.0 or threshold_ms <= 0.0:
        return threshold_ms
    floor_ms = min(threshold_ms, max(0.0, refill_min_ms))
    return max(floor_ms, threshold_ms - park_credit_ms)


def _resolve_cached_config(
    scheduler: Any, config: SingleHostP90Config | None
) -> SingleHostP90Config:
    if config is not None:
        return config
    cached = getattr(scheduler, "_tpu_singlehost_p90_cfg", None)
    if isinstance(cached, SingleHostP90Config):
        return cached
    return SingleHostP90Config.from_envs()


def is_stratz_in_late_debt_window(
    scheduler: Any,
    running_batch: Any,
    late_debt_ms: float,
    *,
    config: SingleHostP90Config | None = None,
) -> bool | None:
    """Return whether Strategy Z remaining decode debt is within ``late_debt_ms``.

    Args:
        scheduler: Active scheduler holding deterministic Strategy Z state.
        running_batch: Current decode batch used to compute analytical step time.
        late_debt_ms: Lookahead lead window before the next Strategy Z prefill
            clear event, in milliseconds.
        config: Optional config override (defaults to cached scheduler config
            or ``from_envs()``).

    Returns:
        ``None`` when Strategy Z is inactive or unarmed (caller falls back to
        non-Strategy-Z timing), ``True`` when the nearest deterministic clear
        threshold (full debt, ``B_lo`` early refill, or fast-duty clear) is
        within ``late_debt_ms``, or ``False`` when still too early in the debt
        window. Purely TP-lockstep with zero wall-clock calls.
    """
    if not math.isfinite(late_debt_ms) or late_debt_ms <= 0.0:
        return None
    cfg = _resolve_cached_config(scheduler, config)
    if _is_kill_switched(cfg) or cfg.stratz_duty_u <= 0.0:
        return None
    state = getattr(scheduler, _STATE_ATTR, None)
    if state is None or state.stratz_debt_ms <= 0.0:
        return None

    nothing_decodes = _batch_is_empty(running_batch) or bool(
        getattr(running_batch, "is_prefill_only", False)
    )
    require_mlp_sync = bool(getattr(scheduler, "require_mlp_sync", False))
    if nothing_decodes and not require_mlp_sync:
        return True

    dec_bs, dec_sigma = _batch_decode_stats(running_batch)
    step_ms = (
        predict_decode_step_ms(dec_bs, dec_sigma, cfg=cfg)
        if dec_bs > 0
        else predict_decode_step_ms(1, 0, cfg=cfg)
    )
    credit_ms = state.stratz_park_credit_ms
    eff_debt_ms = _effective_threshold_with_park_credit(
        state.stratz_debt_ms, credit_ms, cfg.stratz_refill_min_ms
    )
    remaining_ms = eff_debt_ms - state.stratz_accum_ms
    if cfg.stratz_min_bs > 0 and dec_bs < cfg.stratz_min_bs:
        refill_thr = _effective_threshold_with_park_credit(
            _effective_stratz_refill_min_ms(state, cfg, step_ms),
            credit_ms,
            cfg.stratz_refill_min_ms,
        )
        remaining_ms = min(remaining_ms, refill_thr - state.stratz_accum_ms)

    fast_u = _sanitize_fast_duty_u(cfg.stratz_fast_duty_u)
    fast_ceil_ms = _sanitize_positive_finite(cfg.stratz_fast_ceil_ms)
    if (
        fast_u > 0.0
        and fast_ceil_ms > 0.0
        and dec_bs > 0
        and (cfg.stratz_min_bs <= 0 or dec_bs >= cfg.stratz_min_bs)
        and step_ms < fast_ceil_ms
    ):
        u = max(_STRATZ_DUTY_MIN, min(_STRATZ_DUTY_MAX, cfg.stratz_duty_u))
        u_eff = min(min(_STRATZ_DUTY_MAX, fast_u), 1.0 - step_ms / fast_ceil_ms)
        if u_eff > u:
            t_pre_ms = state.stratz_debt_ms * u / (1.0 - u)
            raw_fast_thr_ms = min(
                state.stratz_debt_ms,
                max(cfg.stratz_refill_min_ms, t_pre_ms * (1.0 - u_eff) / u_eff),
            )
            fast_thr_ms = _effective_threshold_with_park_credit(
                raw_fast_thr_ms, credit_ms, cfg.stratz_refill_min_ms
            )
            if (fast_thr_ms - state.stratz_accum_ms) <= late_debt_ms and (
                _has_admissible_prefill_for_fast_clear(
                    scheduler,
                    running_batch,
                    dec_bs=dec_bs,
                    dec_sigma=dec_sigma,
                    state=state,
                    cfg=cfg,
                )
            ):
                return True

    return remaining_ms <= late_debt_ms


def should_defer_post_build_lookahead(
    scheduler: Any,
    running_batch: Any,
    admitted_batch: Any,
    late_debt_ms: float,
    *,
    config: SingleHostP90Config | None = None,
) -> bool:
    """Return True when post-build lookahead should defer to the late-debt
    decode tick because ``admitted_batch`` will arm Strategy Z decode debt
    exceeding ``late_debt_ms``.

    Removes synchronous radix scans over ``waiting_queue`` from the pre-prefill
    critical path while preserving full H2D overlap inside the final
    ``late_debt_ms`` of the upcoming Strategy Z decode window.
    """
    if not math.isfinite(late_debt_ms) or late_debt_ms <= 0.0:
        return False
    if admitted_batch is None or not _has_active_decode_batch(running_batch):
        return False
    cfg = _resolve_cached_config(scheduler, config)
    if _is_kill_switched(cfg) or cfg.stratz_duty_u <= 0.0:
        return False
    u = max(_STRATZ_DUTY_MIN, min(_STRATZ_DUTY_MAX, cfg.stratz_duty_u))
    t_pre_ms = predict_prefill_batch_ms(admitted_batch, cfg=cfg)
    if t_pre_ms <= 0.0:
        return False
    raw_debt_ms = t_pre_ms * (1.0 - u) / u
    state = getattr(scheduler, _STATE_ATTR, None)
    credit_ms = 0.0
    if (
        state is not None
        and cfg.stratz_park_credit_frac > 0.0
        and state.stratz_parked_decode_ms > 0.0
    ):
        max_credit = max(0.0, raw_debt_ms - cfg.stratz_refill_min_ms)
        credit_ms = min(
            state.stratz_parked_decode_ms * cfg.stratz_park_credit_frac, max_credit
        )
    projected_target_ms = _effective_threshold_with_park_credit(
        raw_debt_ms, credit_ms, cfg.stratz_refill_min_ms
    )
    dec_bs, dec_sigma = _batch_decode_stats(running_batch)
    step_ms = (
        predict_decode_step_ms(dec_bs, dec_sigma, cfg=cfg)
        if dec_bs > 0
        else predict_decode_step_ms(1, 0, cfg=cfg)
    )
    if cfg.stratz_min_bs > 0 and dec_bs < cfg.stratz_min_bs:
        projected_target_ms = min(
            projected_target_ms,
            _effective_threshold_with_park_credit(
                cfg.stratz_refill_min_ms, credit_ms, cfg.stratz_refill_min_ms
            ),
        )
    fast_u = _sanitize_fast_duty_u(cfg.stratz_fast_duty_u)
    fast_ceil_ms = _sanitize_positive_finite(cfg.stratz_fast_ceil_ms)
    if (
        fast_u > 0.0
        and fast_ceil_ms > 0.0
        and dec_bs > 0
        and (cfg.stratz_min_bs <= 0 or dec_bs >= cfg.stratz_min_bs)
        and step_ms < fast_ceil_ms
    ):
        u_eff = min(min(_STRATZ_DUTY_MAX, fast_u), 1.0 - step_ms / fast_ceil_ms)
        if u_eff > u:
            raw_fast_thr_ms = min(
                raw_debt_ms,
                max(cfg.stratz_refill_min_ms, t_pre_ms * (1.0 - u_eff) / u_eff),
            )
            projected_target_ms = min(
                projected_target_ms,
                _effective_threshold_with_park_credit(
                    raw_fast_thr_ms, credit_ms, cfg.stratz_refill_min_ms
                ),
            )
    return projected_target_ms > late_debt_ms


def _has_admissible_prefill_for_fast_clear(
    scheduler: Any,
    running_batch: Any,
    *,
    dec_bs: int,
    dec_sigma: int,
    state: _SingleHostP90State,
    cfg: SingleHostP90Config,
) -> bool:
    """Return True iff Strategy Z fast-duty early clear has an admissible
    non-aged prefill candidate (or an active continuing ``chunked_req``).

    Deterministic and TP-lockstep: reads only ``chunked_req``, ``waiting_queue``,
    ``max_running_requests``, ``running_batch``, and read-only ``state`` ages.
    """
    if getattr(scheduler, "chunked_req", None) is not None:
        return True

    waiting_q = getattr(scheduler, "waiting_queue", None)
    if not waiting_q:
        return False

    users = [r for r in waiting_q if not _is_health_check(r)]
    if not users:
        return False

    orig_max = getattr(scheduler, "max_running_requests", None)
    curr_total_bs = _batch_size(running_batch)
    if isinstance(orig_max, int) and orig_max > 0:
        live_cap = max(0, orig_max - curr_total_bs)
    else:
        live_cap = len(users)
    if live_cap <= 0:
        return False

    policy = getattr(scheduler, "policy", None)
    if policy is not None and getattr(policy, "_bounded_active", False):
        allows = getattr(policy, "allows_admission", None)
        if callable(allows):
            candidates = [r for r in users if allows(r)]
        else:
            members = getattr(policy, "_bounded_members", ()) or ()
            candidates = [r for r in members if not _is_health_check(r)]
    else:
        candidates = users
    if not candidates:
        return False

    if cfg.iso_t_hi_ms <= 0.0:
        return True

    # cache_stats=None preserves first-pick existence because the Iso T_eff
    # feasibility guard precedes cache-aware candidate scoring.
    chosen, used_aged_override = _select_iso_candidates(
        candidates=candidates,
        running_bs=dec_bs,
        running_sigma_ctx=dec_sigma,
        waiting_queue_len=len(waiting_q),
        slot_cap=min(1, live_cap),
        state=state,
        cfg=cfg,
        cache_stats=None,
    )
    return bool(chosen) and not used_aged_override


def _effective_stratz_refill_min_ms(
    state: _SingleHostP90State,
    cfg: SingleHostP90Config,
    step_ms: float,
) -> float:
    """Compute the minimum accumulated decode time before an early ``B_lo``
    refill fires, preserving the Band-Pass step-time ceiling across batch sizes.

    Args:
        state: Per-scheduler deterministic pacing state carrying the armed
            Strategy Z decode debt in milliseconds.
        cfg: Immutable single-host P90 pacing config.
        step_ms: Predicted duration of one decode step for the current running
            batch ``(dec_bs, dec_sigma)`` in milliseconds.

    Returns:
        Minimum decode accumulation in milliseconds before ``B_lo`` early
        refill is allowed. When Iso is inactive (``iso_t_hi_ms <= 0``), returns
        ``cfg.stratz_refill_min_ms`` unchanged. When both Iso and Strategy Z
        are active, solves ``(T_dec + T_pre) / (T_dec / step_ms) <= T_hi / (1 - u)``
        so fast small batches (``bs=1..4``, ``step_ms=5..9 ms``) refill in
        ~14-19 steps instead of stalling for 50-67 steps, while heavy
        high-context ``bs=5..6`` batches wait longer to protect ``p90``.
    """
    if cfg.iso_t_hi_ms <= 0.0 or cfg.stratz_duty_u <= 0.0:
        return cfg.stratz_refill_min_ms
    u = max(_STRATZ_DUTY_MIN, min(_STRATZ_DUTY_MAX, cfg.stratz_duty_u))
    t_ceil_eff_ms = cfg.iso_t_hi_ms / (1.0 - u)
    if step_ms >= t_ceil_eff_ms:
        return state.stratz_debt_ms
    t_pre_ms = state.stratz_debt_ms * u / (1.0 - u)
    req_ms = t_pre_ms * step_ms / (t_ceil_eff_ms - step_ms)
    return min(state.stratz_debt_ms, max(cfg.stratz_refill_min_ms, req_ms))


def make_stratz_defer_hook(
    config: SingleHostP90Config | None = None,
) -> Callable[..., Any]:
    """Build an AROUND hook on ``Scheduler._should_defer_prefill`` implementing
    Stage 2 Strategy Z deterministic fixed-duty pacing with Band-Pass ``B_lo``
    refill floor and ``REFILL_MIN_MS`` guard."""
    cfg = SingleHostP90Config.from_envs() if config is None else config

    def _should_defer_prefill(
        original_fn: Callable[..., Any],
        self: Any,
        running_batch: Any,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        if _is_kill_switched(cfg) or cfg.stratz_duty_u <= 0.0:
            return bool(original_fn(self, running_batch, *args, **kwargs))

        self._tpu_singlehost_p90_cfg = cfg
        state = _get_state(self)
        if state.stratz_debt_ms <= 0.0:
            # Strategy Z owns deferral; ensure any armed native PDI counter
            # does not double-defer after Strategy Z clears its debt.
            if hasattr(self, "_prefill_decode_interval_remaining"):
                self._prefill_decode_interval_remaining = 0
            return False

        nothing_decodes = _batch_is_empty(running_batch) or bool(
            getattr(running_batch, "is_prefill_only", False)
        )
        require_mlp_sync = bool(getattr(self, "require_mlp_sync", False))
        if nothing_decodes and not require_mlp_sync:
            state.stratz_debt_ms = 0.0
            state.stratz_accum_ms = 0.0
            state.stratz_park_credit_ms = 0.0
            state.stratz_parked_decode_ms = 0.0
            state.sync_scheduler_mirrors(self)
            if hasattr(self, "_prefill_decode_interval_remaining"):
                self._prefill_decode_interval_remaining = 0
            state.record_decision("stratz_empty", defer=False, debt_ms=0.0)
            return False

        dec_bs, dec_sigma = _batch_decode_stats(running_batch)
        # Under DP sync with local bs==0, credit bs=1 base step so sync terminates.
        step_ms = (
            predict_decode_step_ms(dec_bs, dec_sigma, cfg=cfg)
            if dec_bs > 0
            else predict_decode_step_ms(1, 0, cfg=cfg)
        )
        credit_ms = state.stratz_park_credit_ms
        # Check completion BEFORE accumulating this step's predicted decode
        # time so a non-zero debt_ms or refill_min_ms always guarantees at
        # least one decode step (preventing pdi=0 burst storms).
        if cfg.stratz_min_bs > 0 and dec_bs < cfg.stratz_min_bs:
            refill_threshold_ms = _effective_threshold_with_park_credit(
                _effective_stratz_refill_min_ms(state, cfg, step_ms),
                credit_ms,
                cfg.stratz_refill_min_ms,
            )
            if state.stratz_accum_ms >= refill_threshold_ms:
                state.stratz_debt_ms = 0.0
                state.stratz_accum_ms = 0.0
                state.stratz_park_credit_ms = 0.0
                state.stratz_refill_count += 1
                state.sync_scheduler_mirrors(self)
                if hasattr(self, "_prefill_decode_interval_remaining"):
                    self._prefill_decode_interval_remaining = 0
                state.record_decision("stratz_refill", defer=False, debt_ms=0.0)
                return False

        eff_debt_ms = _effective_threshold_with_park_credit(
            state.stratz_debt_ms, credit_ms, cfg.stratz_refill_min_ms
        )
        if state.stratz_accum_ms >= eff_debt_ms:
            state.stratz_debt_ms = 0.0
            state.stratz_accum_ms = 0.0
            state.stratz_park_credit_ms = 0.0
            state.sync_scheduler_mirrors(self)
            if hasattr(self, "_prefill_decode_interval_remaining"):
                self._prefill_decode_interval_remaining = 0
            state.record_decision("stratz_done", defer=False, debt_ms=0.0)
            return False

        # Smooth capped high-duty fast-step threshold for steady-state batches
        # (dec_bs >= stratz_min_bs) running faster than stratz_fast_ceil_ms.
        # Compresses fast p50 steps without slowing heavy tail_p90 steps and
        # keeps stratz_debt_ms armed so a downstream KV/H2D reject cannot latch
        # the gate open onto a later heavy batch.
        fast_u = _sanitize_fast_duty_u(cfg.stratz_fast_duty_u)
        fast_ceil_ms = _sanitize_positive_finite(cfg.stratz_fast_ceil_ms)
        if (
            fast_u > 0.0
            and fast_ceil_ms > 0.0
            and dec_bs > 0
            and (cfg.stratz_min_bs <= 0 or dec_bs >= cfg.stratz_min_bs)
            and step_ms < fast_ceil_ms
        ):
            u = max(_STRATZ_DUTY_MIN, min(_STRATZ_DUTY_MAX, cfg.stratz_duty_u))
            u_fast_cap = min(_STRATZ_DUTY_MAX, fast_u)
            u_eff = min(u_fast_cap, 1.0 - step_ms / fast_ceil_ms)
            if u_eff > u:
                t_pre_ms = state.stratz_debt_ms * u / (1.0 - u)
                raw_fast_thr_ms = min(
                    state.stratz_debt_ms,
                    max(
                        cfg.stratz_refill_min_ms,
                        t_pre_ms * (1.0 - u_eff) / u_eff,
                    ),
                )
                fast_thr_ms = _effective_threshold_with_park_credit(
                    raw_fast_thr_ms, credit_ms, cfg.stratz_refill_min_ms
                )
                if (
                    state.stratz_accum_ms >= fast_thr_ms
                    and _has_admissible_prefill_for_fast_clear(
                        self,
                        running_batch,
                        dec_bs=dec_bs,
                        dec_sigma=dec_sigma,
                        state=state,
                        cfg=cfg,
                    )
                ):
                    state.stratz_accum_ms += max(step_ms, 1e-6)
                    state.stratz_fast_clear_count += 1
                    state.sync_scheduler_mirrors(self)
                    if hasattr(self, "_prefill_decode_interval_remaining"):
                        self._prefill_decode_interval_remaining = 0
                    state.record_decision(
                        "stratz_fast_clear",
                        defer=False,
                        debt_ms=state.stratz_debt_ms,
                    )
                    return False

        # Defer prefill for this step and credit one deterministic decode step.
        state.stratz_accum_ms += max(step_ms, 1e-6)
        state.stratz_defer_count += 1
        state.sync_scheduler_mirrors(self)
        state.record_decision("stratz_defer", defer=True, debt_ms=state.stratz_debt_ms)
        return True

    _should_defer_prefill.__name__ = "singlehost_p90_should_defer_prefill"
    return _should_defer_prefill


def make_hicache_events_h2d_gate(
    config: SingleHostP90Config | None = None,
) -> Callable[..., Any]:
    """Build an AROUND hook on ``Scheduler._process_hicache_events`` that defers
    L3 storage prefetch retries while decode is actively stepping, while always
    running lockstep ``tree_cache.check_hicache_events()`` collectives."""
    cfg = SingleHostP90Config.from_envs() if config is None else config

    def _gate_hicache_events(
        original_fn: Callable[..., Any],
        self: Any,
        should_retry_storage_prefetch: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if _is_kill_switched(cfg) or not cfg.defer_h2d_during_decode:
            return original_fn(
                self,
                should_retry_storage_prefetch,
                *args,
                **kwargs,
            )

        state = _get_state(self)
        if should_retry_storage_prefetch and _is_decode_h2d_defer_window(
            self, state, cfg
        ):
            state.h2d_storage_retry_defer_count += 1
            should_retry_storage_prefetch = False

        if args:
            return original_fn(self, should_retry_storage_prefetch, *args, **kwargs)
        return original_fn(
            self,
            should_retry_storage_prefetch=should_retry_storage_prefetch,
            **kwargs,
        )

    _gate_hicache_events.__name__ = "singlehost_p90_gate_hicache_events"
    return _gate_hicache_events


def make_lookahead_load_back_gate(
    config: SingleHostP90Config | None = None,
) -> Callable[..., Any]:
    """Build an AROUND hook on ``UnifiedRadixCache.load_back`` that suppresses
    speculative lookahead H2D loads (``req=None``) while decode is actively
    stepping, without ever blocking an admitted prefill batch's required load
    (``req is not None``)."""
    cfg = SingleHostP90Config.from_envs() if config is None else config

    def _gate_load_back(
        original_fn: Callable[..., Any],
        self: Any,
        node_id: Any,
        mem_quota: int | None = None,
        req: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if (
            not _is_kill_switched(cfg)
            and cfg.defer_h2d_during_decode
            and req is None
            and bool(getattr(self, _CACHE_DEFER_LOOKAHEAD_ATTR, False))
        ):
            state = getattr(self, _STATE_ATTR, None)
            if state is not None:
                state.h2d_lookahead_defer_count += 1
            return False
        if args:
            return original_fn(self, node_id, mem_quota, req, *args, **kwargs)
        return original_fn(self, node_id, mem_quota=mem_quota, req=req, **kwargs)

    _gate_load_back.__name__ = "singlehost_p90_gate_load_back"
    return _gate_load_back


def hook_specs(
    config: SingleHostP90Config | None = None,
) -> list[tuple[str, Callable[..., Any], HookType]]:
    """Return HookRegistry specs for enabled single-host P90 Band-Pass knobs."""
    cfg = SingleHostP90Config.from_envs() if config is None else config
    if not cfg.is_active():
        return []

    specs: list[tuple[str, Callable[..., Any], HookType]] = [
        (_TARGET_ARM_PDI, make_stratz_arm_hook(cfg), HookType.AROUND),
    ]
    if cfg.shadow or cfg.iso_t_hi_ms > 0.0 or cfg.defer_h2d_during_decode:
        specs.append(
            (_TARGET_PREFILL_RAW, make_iso_prefill_pacer(cfg), HookType.AROUND)
        )
    if cfg.stratz_duty_u > 0.0:
        specs.append(
            (_TARGET_DEFER_PREFILL, make_stratz_defer_hook(cfg), HookType.AROUND)
        )
    if cfg.defer_h2d_during_decode:
        specs.append(
            (
                _TARGET_HICACHE_EVENTS,
                make_hicache_events_h2d_gate(cfg),
                HookType.AROUND,
            )
        )
        specs.append(
            (
                _TARGET_LOAD_BACK,
                make_lookahead_load_back_gate(cfg),
                HookType.AROUND,
            )
        )
    return specs
